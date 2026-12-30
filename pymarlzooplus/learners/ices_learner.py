from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Sequence, Union

import numpy as np
import torch as th
import torch.nn.functional as F

from pymarlzooplus.components.action_selection.selectors import masked_action_scores
from pymarlzooplus.components.buffers.per_buffer import weight_episodes
from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_actions,
    transition_mask,
)
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.critics.ices_critic import icesCritic
from pymarlzooplus.modules.mixers.qmix_mixer import qmixMixer
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_optimizer_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.learning.rl_utils import td_lambda_returns
from pymarlzooplus.utils.runtime.config_utils import (
    validate_ices_learner_optimizer,
    validate_ices_returns,
    validate_policy_loss_weights,
    validate_target_interval_episodes,
)
from pymarlzooplus.utils.torch_utils import clip_grad_norm, preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class icesLearner:
    """ICES learning of extrinsic joint values and an intrinsic exploration policy.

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

        Raises:
            AssertionError: Invalid target settings, intrinsic rate or entropy weight.
            ValueError: The learner optimizer settings are invalid.
        """
        validate_target_interval_episodes(args.target_update_interval_episodes)
        validate_ices_learner_optimizer(args)
        validate_ices_returns(args)
        validate_policy_loss_weights(args)
        self.args = args
        self.mac = mac
        self.logger = logger
        self.explorer = None

        self.params = list(mac.parameters())

        self.last_target_update_episode = 0
        self.n_agents = args.n_agents
        self.step_penalty = args.extrinsic_step_penalty

        # Mixer
        self.mixer = qmixMixer(args)
        self.target_mixer = copy.deepcopy(self.mixer)
        self.params += list(self.mixer.parameters())
        self.int_params = list(mac.int_parameters())

        # Critic
        intrinsic_input_shape = mac._get_input_shape(scheme)
        if not mac.is_image:
            intrinsic_input_shape += int(np.prod(self.args.state_shape))
        self.int_critic = icesCritic(intrinsic_input_shape, args)

        # ICES historically uses optim_eps for world-model baselines only.
        # Its three learner optimizers have independent rates and a smaller epsilon.
        eps = args.learner_optim_eps
        self.optimiser = learner_optimizer(args, self.params, eps=eps)
        self.int_optimiser = learner_optimizer(
            args,
            self.int_params,
            lr=args.intrinsic_actor_lr,
            eps=eps,
        )
        self.int_c_optimiser = learner_optimizer(
            args,
            self.int_critic.parameters(),
            lr=args.intrinsic_critic_lr,
            eps=eps,
        )

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.train_t = 0

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> ndarray:
        """Update extrinsic TD-lambda values and the separate intrinsic policy using rewards from
        the shared explorer.

        Transition losses require filled current and next observations, excluding the final
        observation-only slot. True-terminal rewards remain valid; truncations keep their
        nonterminal flags for return construction. t_env drives logging/schedules and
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
        assert self.explorer is not None, "ICES requires an explorer."

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        mask = transition_mask(batch)
        actions = transition_actions(batch, mask)
        avail_actions = batch["avail_actions"]

        # Calculate estimated Q-Values
        self.mac.agent.train()
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim

        # Calculate the Q-Values necessary for the target
        with th.no_grad():
            self.target_mac.agent.train()
            target_mac_out = []
            self.target_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)

            # We don't need the first timesteps Q-Value estimate for calculating targets
            target_mac_out = th.stack(target_mac_out, dim=1)  # Concat across time

            # Max over target Q-Values/ Double q learning
            mac_out_detach = masked_action_scores(mac_out.detach(), avail_actions)
            cur_max_actions = mac_out_detach.max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
            # Empty rows have no selected target, even though argmax returns index zero.
            target_max_qvals = target_max_qvals.masked_fill(~avail_actions.bool().any(-1), 0.0)

            # Calculate n-step Q-Learning targets
            target_max_qvals = self.target_mixer(target_max_qvals, batch["state"])

            rewards = rewards + self.step_penalty

            if self.args.q_lambda:
                # The correction consumes only executed actions. Keep the mixer's
                # T+1 layout with a dummy last index. The endpoint bootstrap uses
                # target_max_qvals above, never this last recorded-action estimate.
                indices = F.pad(actions, (0, 0, 0, 0, 0, 1))
                qvals = th.gather(target_mac_out, 3, indices).squeeze(3)
                qvals = self.target_mixer(qvals, batch["state"])

                targets = self.build_q_lambda_targets(
                    rewards,
                    terminated,
                    mask,
                    target_max_qvals,
                    qvals,
                    self.args.gamma,
                    self.args.td_lambda,
                )
            else:
                targets = self.build_td_lambda_targets(
                    rewards,
                    terminated,
                    mask,
                    target_max_qvals,
                    self.args.n_agents,
                    self.args.gamma,
                    self.args.td_lambda,
                )

        # Mixer
        chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])

        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = chosen_action_qvals - targets.detach()
        td_error2 = 0.5 * td_error.pow(2)

        td_mask = mask.expand_as(td_error2)
        masked_td_error = td_error2 * td_mask

        loss = weight_episodes(masked_td_error, per_weights).sum() / td_mask.sum()

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        grad_norm = clip_grad_norm(
            self.params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.optimiser.step()

        # -------------------------- Intrinsic actor and critic updates -------------------------- #
        # Extrinsic TD learning above and intrinsic exploration below use
        # separate optimizers and separate supervision signals.
        # Calculate estimated Q-Values
        self.mac.int_agent.train()
        int_c_hidden = (
            self.int_critic.init_hidden().unsqueeze(0).expand(batch.batch_size, self.n_agents, -1)
        )
        int_mac_out = []
        int_v = []
        for t in range(batch.max_seq_length):
            int_agent_outs = self.mac.int_forward(batch, t=t)
            input_here = self.mac._build_int_inputs(batch, t=t)
            int_agent_v, int_c_hidden = self.int_critic(input_here, int_c_hidden)
            int_mac_out.append(int_agent_outs)
            int_v.append(int_agent_v)
        int_mac_out = th.stack(int_mac_out, dim=1)  # Concat over time
        int_v = th.stack(int_v, dim=1)
        int_v = int_v[:, :-1, :, 0]

        # Pick the Q-Values for the actions taken by each agent
        # Intrinsic logits have shape (B, T+1, N, A). Summing entropy over A
        # and gathering executed actions both produce (B, T, N) learning signals.
        # Score the same conditional distribution as the rollout selector. Finite
        # padding logits avoid NaNs in entropy for rows with no available actions.
        legal = avail_actions[:, :-1].bool()
        logits = int_mac_out[:, :-1].masked_fill(~legal, th.finfo(int_mac_out.dtype).min)
        log_pi = F.log_softmax(logits, dim=-1).masked_fill(~legal, 0.0)
        int_entropy = -(log_pi * logits.softmax(dim=-1)).sum(dim=-1)
        int_mac_out_pi = log_pi.gather(dim=3, index=actions).squeeze(3)

        with th.no_grad():
            int_rewards = self.explorer.get_intrinsic_rewards(batch)
            adv = int_rewards - int_v

        # Td-error
        mask = mask.expand_as(adv)
        masked_adv = adv * mask
        mask_entropy = int_entropy * mask
        int_loss = (
            -1.0
            * (
                weight_episodes(masked_adv * int_mac_out_pi, per_weights).sum()
                + self.args.intrinsic_entropy_coef
                * weight_episodes(mask_entropy, per_weights).sum()
            )
            / mask.sum()
        )

        # optimise

        self.int_optimiser.zero_grad()
        int_loss.backward()
        int_grad_norm = clip_grad_norm(
            self.int_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.int_optimiser.step()
        # The intrinsic critic regresses directly onto explorer rewards, rather
        # than bootstrapped returns. Its (B, T, N) residual shares the actor mask.
        int_error = (int_v - int_rewards) * mask
        loss_int_c = weight_episodes(int_error**2, per_weights).sum() / mask.sum()
        self.int_c_optimiser.zero_grad()
        loss_int_c.backward()
        int_c_grad_norm = clip_grad_norm(
            self.int_critic.parameters(),
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.int_c_optimiser.step()

        # ------------------------ End Intrinsic actor and critic updates ------------------------ #
        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if log_now:
            self.logger.log_stat("loss_td", loss.item(), t_env)
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("int_loss", int_loss.item(), t_env)
            self.logger.log_stat("loss_int_c", loss_int_c.item(), t_env)
            # Sacred needs numeric scalars here to keep the pre-clipping norms plottable.
            self.logger.log_stat("grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat("int_grad_norm", int_grad_norm.item(), t_env)
            self.logger.log_stat("int_c_grad_norm", int_c_grad_norm.item(), t_env)
            mask_elems = td_mask.sum().item()
            self.logger.log_stat(
                "td_error_abs", (td_error.detach().abs() * td_mask).sum().item() / mask_elems, t_env
            )
            self.logger.log_stat(
                "q_taken_mean",
                (chosen_action_qvals * td_mask).sum().item() / mask_elems,
                t_env,
            )
            self.logger.log_stat(
                "target_mean",
                (targets * td_mask).sum().item() / mask_elems,
                t_env,
            )
            # Use the same agent transitions as the intrinsic actor and critic.
            valid_rewards = int_rewards[mask.bool()]
            self.logger.log_stat("intrinsic_reward_mean", valid_rewards.mean().item(), t_env)
            self.logger.log_stat(
                "intrinsic_reward_std", valid_rewards.std(unbiased=False).item(), t_env
            )
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Return one TD-error priority per episode to the shared replay buffer.
            priorities = (td_error.detach().abs() * td_mask).sum(dim=(1, 2))
            priorities /= td_mask.sum(dim=(1, 2)).clamp_min(1).sqrt()
            return priorities.cpu().numpy()

    def _update_targets(self) -> None:
        """Refresh the target networks from their live counterparts and log the synchronization.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_mac, self.mac))
        if self.mixer is not None:
            hard_update((self.target_mixer, self.mixer))
        self.logger.console_logger.info("Updated target network")

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent, self.mac.int_agent, self.mixer, self.int_critic],
            [self.optimiser, self.int_optimiser, self.int_c_optimiser],
            [self.params, self.int_params],
        ):
            to_cuda(self.mac)
            to_cuda(self.target_mac)
            to_cuda(self.int_critic)
            if self.mixer is not None:
                to_cuda(self.mixer)
                to_cuda(self.target_mixer)

    def save_models(self, path: str) -> None:
        """Save model settings, weights and optimizer state in the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Saves model weights, optimizer state and the target refresh schedule.
        """
        checkpoint_metadata.save(path, self.args)
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        save_states(path, {"opt.th": self.optimiser})
        th.save(
            {
                "critic": self.int_critic.state_dict(),
                "actor_optimizer": self.int_optimiser.state_dict(),
                "critic_optimizer": self.int_c_optimiser.state_dict(),
            },
            "{}/intrinsic.th".format(path),
        )
        save_delayed_state(
            path,
            {"last_target_update_episode": self.last_target_update_episode},
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
            intrinsic=self.target_mac.int_agent,
        )

    def load_models(self, path: str) -> None:
        """Check model settings before restoring the saved network and optimizer states.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Restores the networks, optimizer moments and delayed state.
            Each of the three optimizers retains its own configured settings.

        Raises:
            FileNotFoundError: A required checkpoint component is missing.
            ValueError: Model settings, checkpoint layout or update counters are incompatible.
        """
        checkpoint_metadata.validate(path, self.args)
        self.mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load(
                    "{}/mixer.th".format(path),
                    map_location=lambda storage, loc: storage,
                )
            )
        load_states(path, {"opt.th": self.optimiser})
        intrinsic_path = Path(path) / "intrinsic.th"
        intrinsic = th.load(intrinsic_path, map_location=self.args.device)
        self.int_critic.load_state_dict(intrinsic["critic"])
        load_optimizer_state(
            self.int_optimiser,
            intrinsic["actor_optimizer"],
            "ICES intrinsic actor",
        )
        load_optimizer_state(
            self.int_c_optimiser,
            intrinsic["critic_optimizer"],
            "ICES intrinsic critic",
        )
        counters = load_delayed_state(
            path,
            counter_names=("last_target_update_episode",),
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
            intrinsic=self.target_mac.int_agent,
        )
        self.last_target_update_episode = counters["last_target_update_episode"]

    def build_td_lambda_targets(
        self,
        rewards: Tensor,
        terminated: Tensor,
        mask: Tensor,
        target_qs: Tensor,
        n_agents: int,
        gamma: float,
        td_lambda: float,
    ) -> Tensor:
        """Compute TD-lambda targets using each episode's real final observation.

        Continuing transitions mix one-step and recursive targets. At a truncated
        endpoint, both terms use that episode's final observation value. A true terminal
        retains its reward and stops both continuation terms. Padding contributes zero
        targets and cannot carry a return backward into an earlier episode segment.

        Args:
            rewards (Tensor): ``[batch, transitions, 1]`` team rewards, broadcastable to
                the value axes, with the same floating dtype/device as ``target_qs``.
            terminated (Tensor): Binary true-terminal flags aligned with rewards;
                truncation is represented by zero, independently of transition validity.
            mask (Tensor): Binary real-transition validity, excluding final observation-only
                and padded slots while retaining each true terminal transition.
            target_qs (Tensor): ``[batch, transitions + 1, values]`` target estimates,
                including final observations. ICES supplies one mixed joint value.
            n_agents (int): Number of agents represented by the joint input or environment.
                Accepted for interface compatibility; this implementation does not read it
                directly.
            gamma (float): Discount factor multiplying rewards or bootstrap values one
                transition into the future.
            td_lambda (float): Trace-decay factor controlling how much multi-step
                temporal-difference information is retained.

        Returns:
            Tensor: ``[batch, transitions, values]`` targets with the input value dtype/device.
            Inputs are not mutated or detached; ``train`` calls this under ``no_grad``.
            Invalid and terminal-successor values contribute no targets or gradients.
        """
        return td_lambda_returns(rewards, terminated, mask, target_qs, gamma, td_lambda)

    def build_q_lambda_targets(
        self,
        rewards: Tensor,
        terminated: Tensor,
        mask: Tensor,
        exp_qvals: Tensor,
        qvals: Tensor,
        gamma: float,
        td_lambda: float,
    ) -> Tensor:
        r"""Apply the existing Q-lambda reward correction with per-episode return boundaries.

        .. math::

            \tilde r_t = r_t + \bar Q_t - Q_t.

        Expected and recorded-action values correct each real transition's reward,
        including terminal rewards. The resulting rewards use the same endpoint-aware
        lambda calculation as TD-lambda: a truncation bootstraps from its final expected
        value, while true termination removes all future-value terms.

        Args:
            rewards (Tensor): ``[batch, transitions, 1]`` rewards broadcastable to the
                value axes. Floating inputs share ``exp_qvals``' dtype and device.
            terminated (Tensor): Binary true-terminal flags aligned with rewards;
                time-limit truncations retain zero flags.
            mask (Tensor): Binary real-transition validity, excluding final observation-only
                and padded slots while retaining terminal transitions.
            exp_qvals (Tensor): ``[batch, transitions + 1, values]`` expected estimates,
                including final observations. ICES supplies one mixed joint value.
            qvals (Tensor): Same-shaped recorded-action estimates. Only real transition
                positions contribute a correction; the endpoint action value is unused.
            gamma (float): Discount factor multiplying rewards or bootstrap values one
                transition into the future.
            td_lambda (float): Trace-decay factor controlling how much multi-step
                temporal-difference information is retained.

        Returns:
            Tensor: ``[batch, transitions, values]`` targets, zero at invalid positions.
            Inputs are not mutated or detached; ``train`` owns the ``no_grad`` boundary.
            Dtype/device and valid reward/value gradients are preserved.
        """
        # Select before subtracting so unused padded values cannot create inf - inf.
        valid = mask.bool()
        expected = th.where(valid, exp_qvals[:, :-1], 0.0)
        selected = th.where(valid, qvals[:, :-1], 0.0)
        # Form the correction first. On a greedy transition the two estimates
        # coincide, so the recorded reward must survive exactly. In FP32,
        # adding 0.25 to 2**24 before subtracting that estimate loses the
        # whole reward, including on a true terminal with no bootstrap term.
        corrected_rewards = rewards + (expected - selected)
        return td_lambda_returns(corrected_rewards, terminated, mask, exp_qvals, gamma, td_lambda)

    def get_parameters_num(self, param_list: Iterable[Tensor]) -> str:
        """Format the total parameter count using the implementation's approximate K-unit divisor.

        Args:
            param_list (Iterable[Tensor]): Model parameters whose gradients or target values are
                inspected or updated.

        Returns:
            str: Format the total parameter count using the implementation's approximate K-unit
                divisor.
        """
        return str(sum(p.numel() for p in param_list) / 999) + "K"
