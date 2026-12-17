# Shared learner for QPLEX and CDS, with CDS-specific exploration and auxiliary losses.
# Code adapted from: https://github.com/lich14/CDS


from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Sequence, Union

import torch as th
from torch.optim import RMSprop
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.modules.explorers.cds_explorer import cdsExplorer
from pymarlzooplus.modules.mixers import build_mixer
from pymarlzooplus.utils.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.image_encoder_utils import restore_image_border
from pymarlzooplus.utils.torch_utils import preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class qplexLearner:
    """Shared QPLEX/CDS training using dueling value decomposition and optional diversity rewards.

    Args:
        mac (Union[basicController, nonSharedController, maddpgController]): Controller
            providing the policy network and recurrent-state/action-selection interface.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    supports_per = True

    def __init__(
        self,
        mac: Union[basicController, nonSharedController, maddpgController],
        scheme: Dict[str, Dict[str, Any]],
        logger: Logger,
        args: SimpleNamespace,
    ) -> None:
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.

        Args:
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        self.args = args
        self.mac = mac
        self.logger = logger
        self.algo_name = args.name

        self.params = list(mac.parameters())
        self.last_target_update_episode = 0

        self.mixer = None
        if args.mixer is not None:
            self.mixer = build_mixer(args, allowed=("qplex", "qplex_qatten"))
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        if self.algo_name == "cds":
            self.explorer = cdsExplorer(args, scheme)
            assert self.args.obs_agent_id is False
            assert self.args.obs_last_action is True

        self.optimiser = RMSprop(
            params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps
        )

        # a little wasteful to deepcopy (e.g., duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1
        self.n_actions = self.args.n_actions

        self._device = self.args.device
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=self._device)

    @staticmethod
    @th.no_grad()
    def _cds_policy_divergence(
        q_values: Tensor,
        identity_coef: float,
        available: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute detached CDS policy-diversity rewards using stable log probabilities.

        The reference policy is the arithmetic mean of the agents' unscaled softmax
        policies. Each agent's comparison policy uses identity-scaled logits. Keep
        their logarithms finite when small float32 probabilities round to zero;
        taking a probability ratio first can otherwise introduce NaN or infinity.

        Args:
            q_values: Finite floating-point action utilities with axes (batch, time,
                agents, actions), excluding the final bootstrap observation.
            identity_coef: Logit scale applied before restricting the comparison support.
            available: Matching legal actions. Omit for an unrestricted action space.

        Returns:
            Tensor: Detached per-agent divergence with axes (batch, agents, time, 1),
                on the input device and in its dtype. Inputs are unchanged. The caller
                combines this reward with other intrinsic terms; TD transition masks
                and terminal/truncation bootstrapping remain in the learner.
        """
        scaled = identity_coef * q_values
        if available is not None:
            # Apply the mask after scaling, including at a zero identity coefficient.
            # A finite floor also keeps fully padded rows and 0 log(0/0) harmless.
            floor = th.finfo(q_values.dtype).min
            q_values = q_values.masked_fill(available == 0, floor)
            scaled = scaled.masked_fill(available == 0, floor)
        log_policy = th.log_softmax(q_values, dim=-1)
        # Average probabilities across agents, not logits or log probabilities.
        log_mean_policy = th.logsumexp(log_policy, dim=2, keepdim=True) - math.log(
            q_values.shape[2]
        )
        log_comparison_policy = th.log_softmax(scaled, dim=-1)
        divergence = (
            log_comparison_policy.exp() * (log_comparison_policy - log_mean_policy)
        ).sum(dim=-1)
        return divergence.permute(0, 2, 1).unsqueeze(-1)

    def sub_train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        mac: Union[basicController, nonSharedController, maddpgController],
        mixer: Module,
        optimiser: Optimizer,
        params: Iterable[Tensor],
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Optional[ndarray]:
        """Compute QPLEX or CDS targets and apply one optimizer update.

        CDS also trains its observation predictors and regularizes agent-specific values.
        Its detached policy-diversity reward uses log-space probability calculations
        to avoid underflow introducing nonfinite TD targets from finite action utilities.
        Attention mixers contribute their regularization term. Return detached episode TD
        priorities when PER is enabled.

        Attention and local-Q penalties average over real transitions only, with episode
        importance weights applied to their numerators. Local-Q regularization retains the
        mean over agents/actions; attention retains its head sum and agent mean. The final
        pre-reset observation still supplies truncated bootstrap values, but is not another
        transition for either auxiliary loss.

        Transition losses require filled current and next observations, excluding the final
        observation-only slot. True-terminal rewards remain valid; truncations retain their
        final bootstrap value. Target utilities are unrolled once from the initial observation
        and masked using successor action availability before either double-Q selection or
        ordinary target maximization. Without a mixer, double Q uses the online-selected
        target values directly.

        Reward normalization updates moments from real transitions only and zeros invalid
        normalized entries. Genuine zero rewards and true-terminal rewards remain samples.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Number of completed episodes, used for episode-based progress or
                target-update schedules. Accepted for interface compatibility; this
                implementation does not read it directly.
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            mixer (Module): Neural-network module participating in the operation; target modules
                provide detached learning targets where used.
            optimiser (Optimizer): Optimizer that owns the parameters updated by this operation.
            params (Iterable[Tensor]): Model parameters whose gradients or target values are
                inspected or updated.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            Optional[ndarray]: One detached, unweighted replay priority per sampled episode,
                in batch order, or None when PER is disabled. The runner uses these values
                to update PER sampling mass.
        """

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        valid_mask = transition_mask(batch)
        mask = valid_mask
        avail_actions = batch["avail_actions"]
        actions_onehot = batch["actions_onehot"][:, :-1]
        if self.algo_name == "cds":
            last_actions_onehot = th.cat(
                [th.zeros_like(actions_onehot[:, 0].unsqueeze(1)), actions_onehot], dim=1
            )
        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, mask)

        # Calculate estimated Q-Values
        mac_out = []
        mac.init_hidden(batch.batch_size)
        # will use obs and last actions to output local Q
        # while non cds calculates hidden states all at once per batch
        if self.algo_name == "cds":
            initial_hidden = mac.hidden_states.clone().detach()
            initial_hidden = to_cuda(
                initial_hidden.reshape(-1, initial_hidden.shape[-1]), self.args.device
            )
            if mac.is_image:
                input_here = [
                    batch["obs"].permute(0, 2, 1, 3, 4, 5).detach(),
                    last_actions_onehot.permute(0, 2, 1, 3).detach(),
                ]
            else:
                input_here = to_cuda(
                    th.cat((batch["obs"], last_actions_onehot), dim=-1).permute(0, 2, 1, 3),
                    self.args.device,
                )
            mac_out, hidden_store, local_qs = mac.agent.forward(
                input_here, initial_hidden.clone().detach()
            )
            hidden_store = hidden_store.reshape(
                -1, self.args.n_agents, hidden_store.shape[-2], hidden_store.shape[-1]
            ).permute(0, 2, 1, 3)
        else:
            for t in range(batch.max_seq_length):
                agent_outs = mac.forward(batch, t=t)
                mac_out.append(agent_outs)
            mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim

        x_mac_out = mac_out.clone().detach()
        x_mac_out[avail_actions == 0] = -9999999
        max_action_qvals, max_action_index = x_mac_out[:, :-1].max(dim=3)

        max_action_index = max_action_index.detach().unsqueeze(3)
        is_max_action = (max_action_index == actions).int().float()

        # Calculate the Q-Values necessary for the target
        with th.no_grad():
            target_mac_out = []
            self.target_mac.init_hidden(batch.batch_size)
            if self.algo_name == "cds":
                initial_hidden_target = self.target_mac.hidden_states.clone().detach()
                initial_hidden_target = to_cuda(
                    initial_hidden_target.reshape(-1, initial_hidden_target.shape[-1]),
                    self.args.device,
                )
                target_mac_out, _, _ = self.target_mac.agent.forward(
                    input_here, initial_hidden_target.clone().detach()
                )
                target_mac_out = target_mac_out[:, 1:]
            else:
                for t in range(batch.max_seq_length):
                    target_agent_outs = self.target_mac.forward(batch, t=t)
                    target_mac_out.append(target_agent_outs)
                # We don't need the first timesteps Q-Value estimate for calculating targets
                target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Concat across time

        # Mask out unavailable actions
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999

        # Max over target Q-Values
        if self.args.double_q:
            # Get actions that maximise live Q (for double q-learning)
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
            target_chosen_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
            target_max_qvals = target_mac_out.max(dim=3)[0]
            cur_max_actions_onehot = to_cuda(
                th.zeros(cur_max_actions.squeeze(3).shape + (self.n_actions,)), self._device
            )
            cur_max_actions_onehot = cur_max_actions_onehot.scatter_(3, cur_max_actions, 1)
        else:
            # Reuse the masked successor utilities; a second forward pass would discard
            # action availability and needlessly repeat the complete recurrent unroll.
            target_max_qvals = target_mac_out.max(dim=3)[0]

        if self.algo_name == "cds":
            # Intrinsic
            with th.no_grad():
                obs = batch["obs"][:, :-1]
                obs_next = batch["obs"][:, 1:]
                if mac.is_image:
                    # Preserve the predictor's existing h/observation/action layout;
                    # the convolutional predictor reconstructs pixels, not features.
                    frames = restore_image_border(batch["obs"], batch.scheme["obs"]["vshape"][-2:])
                    obs = frames[:, :-1].flatten(start_dim=3)
                    obs_next = frames[:, 1:].flatten(start_dim=3)
                mask_clone = (
                    mask.detach().clone().unsqueeze(-2).expand(obs.shape[:-1] + mask.shape[-1:])
                )
                mask_clone = mask_clone.permute(0, 2, 1, 3)
                mask_clone = mask_clone.reshape(-1, mask_clone.shape[-2], mask_clone.shape[-1])
                mask_clone = mask_clone.reshape(-1, mask_clone.shape[-1])

                obs_intrinsic = obs.clone().permute(0, 2, 1, 3)
                obs_intrinsic = obs_intrinsic.reshape(
                    -1, obs_intrinsic.shape[-2], obs_intrinsic.shape[-1]
                )
                eval_h_intrinsic = hidden_store.clone().permute(0, 2, 1, 3)
                eval_h_intrinsic = eval_h_intrinsic.reshape(
                    -1, eval_h_intrinsic.shape[-2], eval_h_intrinsic.shape[-1]
                )
                h_cat = th.cat(
                    [
                        initial_hidden.reshape(-1, initial_hidden.shape[-1]).unsqueeze(1),
                        eval_h_intrinsic[:, :-2],
                    ],
                    dim=1,
                )
                add_id = (
                    to_cuda(th.eye(self.args.n_agents), obs.device)
                    .expand([obs.shape[0], obs.shape[1], self.args.n_agents, self.args.n_agents])
                    .permute(0, 2, 1, 3)
                )

                actions_onehot_clone = actions_onehot.clone().permute(0, 2, 1, 3)

                intrinsic_input_1 = th.cat(
                    [
                        h_cat,
                        obs_intrinsic,
                        actions_onehot_clone.reshape(
                            -1, actions_onehot_clone.shape[-2], actions_onehot_clone.shape[-1]
                        ),
                    ],
                    dim=-1,
                )

                intrinsic_input_2 = th.cat(
                    [intrinsic_input_1, add_id.reshape(-1, add_id.shape[-2], add_id.shape[-1])],
                    dim=-1,
                )

                intrinsic_input_1 = intrinsic_input_1.reshape(-1, intrinsic_input_1.shape[-1])
                intrinsic_input_2 = intrinsic_input_2.reshape(-1, intrinsic_input_2.shape[-1])

                next_obs_intrinsic = obs_next.clone().permute(0, 2, 1, 3)
                next_obs_intrinsic = next_obs_intrinsic.reshape(
                    -1, next_obs_intrinsic.shape[-2], next_obs_intrinsic.shape[-1]
                )
                next_obs_intrinsic = next_obs_intrinsic.reshape(-1, next_obs_intrinsic.shape[-1])

                log_p_o = self.explorer.target_predict_without_id.get_log_pi(
                    intrinsic_input_1, next_obs_intrinsic
                )
                log_q_o = self.explorer.target_predict_with_id.get_log_pi(
                    intrinsic_input_2, next_obs_intrinsic, add_id.reshape([-1, add_id.shape[-1]])
                )

                pi_diverge = self._cds_policy_divergence(
                    mac_out[:, :-1], self.args.cds_identity_coef, avail_actions[:, :-1]
                )

                intrinsic_rewards = self.args.cds_identity_coef * log_q_o - log_p_o
                intrinsic_rewards = intrinsic_rewards.reshape(
                    -1, obs_intrinsic.shape[1], intrinsic_rewards.shape[-1]
                )
                intrinsic_rewards = intrinsic_rewards.reshape(
                    -1, obs.shape[2], obs_intrinsic.shape[1], intrinsic_rewards.shape[-1]
                )
                intrinsic_rewards = (
                    intrinsic_rewards + self.args.cds_policy_diversity_coef * pi_diverge
                )

            # update predict network
            add_id = add_id.reshape([-1, add_id.shape[-1]])
            prediction_weights = None
            if per_weights is not None:
                prediction_weights = th.as_tensor(per_weights, device=mask.device, dtype=mask.dtype)
                prediction_weights = (
                    prediction_weights[:, None, None]
                    .expand(-1, self.args.n_agents, batch.max_seq_length - 1)
                    .reshape(-1)
                )
            for index in BatchSampler(
                SubsetRandomSampler(range(intrinsic_input_1.shape[0])), 256, False
            ):
                sample_weights = None if prediction_weights is None else prediction_weights[index]
                self.explorer.eval_predict_without_id.update(
                    intrinsic_input_1[index],
                    next_obs_intrinsic[index],
                    mask_clone[index],
                    sample_weights,
                )
                self.explorer.eval_predict_with_id.update(
                    intrinsic_input_2[index],
                    next_obs_intrinsic[index],
                    add_id[index],
                    mask_clone[index],
                    sample_weights,
                )
        # The value path and action-dependent advantage correction each return
        # (B, T, 1). Their sum is the joint value used for the TD regression.
        if mixer is not None:
            if self.args.mixer == "qplex_qatten":
                ans_chosen, q_attend_regs, head_entropies = mixer(
                    chosen_action_qvals,
                    batch["state"][:, :-1],
                    is_v=True,
                    mask=valid_mask,
                    per_weights=per_weights,
                )
                ans_adv, _, _ = mixer(
                    chosen_action_qvals,
                    batch["state"][:, :-1],
                    actions=actions_onehot,
                    max_q_i=max_action_qvals,
                    is_v=False,
                )
            else:
                ans_chosen = mixer(chosen_action_qvals, batch["state"][:, :-1], is_v=True)
                ans_adv = mixer(
                    chosen_action_qvals,
                    batch["state"][:, :-1],
                    actions=actions_onehot,
                    max_q_i=max_action_qvals,
                    is_v=False,
                )
            chosen_action_qvals = ans_chosen + ans_adv

            with th.no_grad():
                if self.args.double_q:
                    if self.args.mixer == "qplex_qatten":
                        target_chosen, _, _ = self.target_mixer(
                            target_chosen_qvals, batch["state"][:, 1:], is_v=True
                        )
                        target_adv, _, _ = self.target_mixer(
                            target_chosen_qvals,
                            batch["state"][:, 1:],
                            actions=cur_max_actions_onehot,
                            max_q_i=target_max_qvals,
                            is_v=False,
                        )
                    else:
                        target_chosen = self.target_mixer(
                            target_chosen_qvals, batch["state"][:, 1:], is_v=True
                        )
                        target_adv = self.target_mixer(
                            target_chosen_qvals,
                            batch["state"][:, 1:],
                            actions=cur_max_actions_onehot,
                            max_q_i=target_max_qvals,
                            is_v=False,
                        )
                    target_max_qvals = target_chosen + target_adv
                else:
                    target_max_qvals = self.target_mixer(
                        target_max_qvals, batch["state"][:, 1:], is_v=True
                    )
        elif self.args.double_q:
            # With no mixer, the gathered values already are the complete double-Q targets.
            # The target-network maxima are only needed by the mixed advantage branch.
            target_max_qvals = target_chosen_qvals

        # Calculate 1-step Q-Learning targets
        if self.algo_name == "cds":
            targets = (
                rewards
                + self.args.cds_intrinsic_reward_coef * intrinsic_rewards.mean(dim=1)
                + self.args.gamma * (1 - terminated) * target_max_qvals
            )
        else:
            targets = rewards + self.args.gamma * (1 - terminated) * target_max_qvals

        # Td-error
        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = chosen_action_qvals - targets.detach()

        # 0-out the targets that came from padded data
        mask = mask.expand_as(td_error)
        masked_td_error = td_error * mask

        # Normal L2 loss, take mean over actual data
        if self.args.mixer == "qplex_qatten":
            loss = (
                weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum() + q_attend_regs
            )
        else:
            loss = weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum()
        if self.algo_name == "cds":
            # Average N agents and A actions within each transition before reducing B,T.
            # Use the team mask even without a mixer, where the TD mask expands over N.
            local_penalties = local_qs[:, :-1].abs().mean(dim=(2, 3)).unsqueeze(-1)
            norm_loss = (
                weight_episodes(local_penalties * valid_mask, per_weights).sum()
                / valid_mask.sum().clamp_min(1)
            )
            loss += self.args.cds_local_q_l1_coef * norm_loss
        masked_hit_prob = th.mean(is_max_action, dim=2) * mask
        hit_prob = masked_hit_prob.sum() / mask.sum()

        # Optimise
        optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(params, self.args.grad_norm_clip)
        optimiser.step()

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("hit_prob", hit_prob.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm.item(), t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat(
                "td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
            )
            self.logger.log_stat(
                "q_taken_mean",
                (chosen_action_qvals * mask).sum().item() / mask_elems,
                t_env,
            )
            self.logger.log_stat(
                "target_mean",
                (targets * mask).sum().item() / mask_elems,
                t_env,
            )
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Priorities describe prediction error, so do not feed importance-weighted
            # losses back into the replay sampling distribution.
            return episode_priorities(td_error, mask)

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> ndarray:
        """Train the dueling value decomposition, including CDS diversity objectives when
        configured.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

        Optional per_weights correct the sampled episode losses. With prioritized replay
        enabled, return one detached TD-error priority per episode; priorities exclude padding
        and are independent of importance weights.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Number of completed episodes, used for episode-based progress or
                target-update schedules.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            ndarray: One detached, unweighted replay priority per sampled episode, in batch
                order. The runner uses these values to update PER sampling mass.
        """
        priorities = self.sub_train(
            batch,
            t_env,
            episode_num,
            self.mac,
            self.mixer,
            self.optimiser,
            self.params,
            per_weights,
        )
        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        return priorities

    def _update_targets(self) -> None:
        """Refresh the target networks from their live counterparts and log the synchronization.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_mac, self.mac))
        if self.mixer is not None:
            hard_update((self.target_mixer, self.mixer))
        if self.algo_name == "cds":
            self.explorer.update_targets()
        self.logger.console_logger.info("Updated target network")

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent, self.mixer],
            [self.optimiser],
            [self.params],
        ):
            to_cuda(self.mac)
            to_cuda(self.target_mac)
            if self.mixer is not None:
                to_cuda(self.mixer)
                to_cuda(self.target_mixer)
            if self.algo_name == "cds":
                to_cuda(self.explorer)

    def save_models(self, path: str) -> None:
        """Save models, optimizers and each enabled normalizer's complete running history.

        Args:
            path: Existing checkpoint directory created and owned by the caller.

        Returns:
            None: Saves delayed networks, refresh counters and enabled moments without
            changing live weights or statistics. Reward moments use ``reward_normalization.th``;
            disabled reward normalization does not write a statistics file.

        Raises:
            OSError: A checkpoint file cannot be created or written.
        """
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        save_states(path, {"opt.th": self.optimiser})
        if self.algo_name == "cds":
            self.explorer.save_models(path)
        if self.args.standardise_rewards:
            save_states(path, {"reward_normalization.th": self.rew_ms})
        save_delayed_state(
            path,
            {"last_target_update_episode": self.last_target_update_episode},
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )

    def load_models(self, path: str) -> None:
        """Restore models, optimizers and required running normalization state.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            New checkpoints restore delayed networks and their refresh counters.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Normalization state is malformed or has incompatible feature dimensions.
            RuntimeError: Model or optimizer state is incompatible with the learner.
        """
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        self.mac.load_models(path)
        # Initialize legacy targets before applying any saved delayed state.
        self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
            self.target_mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
        load_states(path, {"opt.th": self.optimiser})
        if self.algo_name == "cds":
            self.explorer.load_models(path)
        counters = load_delayed_state(
            path,
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )
        self.last_target_update_episode = counters.get("last_target_update_episode", 0)
