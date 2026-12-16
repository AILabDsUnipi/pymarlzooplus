from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Sequence, Union

import numpy as np
import torch as th
from torch.optim import RMSprop

from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.learners.vdn_learner import vdnLearner
from pymarlzooplus.modules.mixers import build_mixer
from pymarlzooplus.utils.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.torch_utils import preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer

    from pymarlzooplus.components.buffers.emc_buffer import EpisodicMemoryBuffer
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class emcLearner:
    """EMC value learning combining curiosity rewards, QPLEX mixing, and episodic-memory targets.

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

        self.params = list(mac.parameters())

        self.last_target_update_episode = 0

        self.mixer = None
        self.vdn_learner = vdnLearner(mac, scheme, logger, args)
        if args.mixer is not None:
            self.mixer = build_mixer(args, allowed=("qplex", "qplex_qatten"))
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        self.optimiser = RMSprop(
            params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps
        )

        # a little wasteful to deepcopy (e.g., duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.n_actions = self.args.n_actions

        self._device = "cuda" if args.use_cuda and th.cuda.is_available() else "cpu"
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=self._device)

    def sub_train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        mac: Union[basicController, nonSharedController, maddpgController],
        mixer: Module,
        optimiser: Optimizer,
        params: Iterable[Tensor],
        intrinsic_rewards: Tensor,
        ec_buffer: EpisodicMemoryBuffer,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Optional[ndarray]:
        """Train the main EMC value model against Bellman and episodic-memory targets.

        Intrinsic rewards come from the auxiliary curiosity learner; ec_buffer supplies
        previously observed returns for projected states. Replay weights scale both supervised
        losses and the attention penalty, while returned priorities use the ordinary masked
        TD error. Attention regularization averages only real transitions, preserving its
        head sum and agent mean; importance weights do not enter the denominator.
        Only transitions with filled current and successor observations contribute to losses
        or reward moments. True termination blocks both Bellman and memory bootstrapping;
        time limits retain the final observation as a possible source of future value.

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
            intrinsic_rewards (Tensor): Rewards aligned with the sampled transitions; singleton
                trailing axes support broadcasting across agents.
            ec_buffer (EpisodicMemoryBuffer): EMC episodic return memory queried or refreshed
                alongside the ordinary replay buffer.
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
        mask = batch["filled"][:, :-1].float() * batch["filled"][:, 1:].float()
        # A terminal transition still contributes a loss. Its termination flag masks
        # the following transition; a filled successor excludes observation-only slots,
        # including a truncated row's final observation in a longer parallel batch.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]
        actions_onehot = batch["actions_onehot"][:, :-1]

        if self.args.standardise_rewards:
            self.rew_ms.update(rewards[mask.squeeze(-1).bool()])
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        # Calculate estimated Q-Values
        mac.init_hidden(batch.batch_size)
        mac_out = mac.forward(batch, batch.max_seq_length, batch_inf=True)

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
            self.target_mac.init_hidden(batch.batch_size)
            target_mac_out = self.target_mac.forward(batch, batch.max_seq_length, batch_inf=True)[
                :, 1:, ...
            ]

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
                th.zeros(cur_max_actions.squeeze(3).shape + (self.n_actions,)), self.args.device
            )
            cur_max_actions_onehot = cur_max_actions_onehot.scatter_(3, cur_max_actions, 1)
        else:
            # Calculate the Q-Values necessary for the target
            with th.no_grad():
                target_mac_out = []
                self.target_mac.init_hidden(batch.batch_size)
                for t in range(batch.max_seq_length):
                    target_agent_outs = self.target_mac.forward(batch, t=t)
                    target_mac_out.append(target_agent_outs)
                # We don't need the first timesteps Q-Value estimate for calculating targets
                target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Concat across time
                target_max_qvals = target_mac_out.max(dim=3)[0]

        # Mix
        if mixer is not None:
            if self.args.mixer == "qplex_qatten":
                ans_chosen, q_attend_regs, head_entropies = mixer(
                    chosen_action_qvals,
                    batch["state"][:, :-1],
                    is_v=True,
                    mask=mask,
                    per_weights=per_weights,
                )
                ans_adv, _, _ = mixer(
                    chosen_action_qvals,
                    batch["state"][:, :-1],
                    actions=actions_onehot,
                    max_q_i=max_action_qvals,
                    is_v=False,
                )
                chosen_action_qvals = ans_chosen + ans_adv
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
                        target_max_qvals = target_chosen + target_adv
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
            # Without a mixer the online argmax directly selects the bootstrap value.
            target_max_qvals = target_chosen_qvals

        # Build episodic-memory targets from previously observed returns.
        ec_buffer.update_counter += 1
        reward_mean, reward_std = 0.0, 1.0
        if self.args.standardise_rewards:
            reward_mean = self.rew_ms.mean.item()
            reward_std = self.rew_ms.var.sqrt().item()
        qec_input = chosen_action_qvals.clone().detach()
        qec_input_new = []
        for i in range(batch.batch_size):
            qec_tmp = qec_input[i, :]
            for j in range(1, batch.max_seq_length):
                if not mask[i, j - 1]:
                    continue
                # Project the flattened next state (S,) with a (D, S) NumPy matrix
                # into the (D,) memory key; its stored return supervises transition j-1.
                z = np.dot(
                    ec_buffer.random_projection, batch["state"][i][j].detach().flatten().cpu()
                )
                ec_buffer.lookup_count += 1
                q = ec_buffer.ec_buffer.peek(
                    z,
                    None,
                    modify=False,
                    reward_mean=reward_mean,
                    reward_std=reward_std,
                )
                if q is not None:
                    # A terminal successor may share its key with a nonterminal state
                    # that has a positive stored return. Its future is still zero here.
                    qec_tmp[j - 1] = (
                        self.args.gamma * (1 - terminated[i, j - 1]) * q + rewards[i, j - 1]
                    )
                    ec_buffer.qec_found += 1
            qec_input_new.append(qec_tmp)
        qec_input_new = th.stack(qec_input_new, dim=0)
        episodic_q_hit_pro = ec_buffer.hit_probability()
        # Calculate 1-step Q-learning targets.
        targets = (
            intrinsic_rewards + rewards + self.args.gamma * (1 - terminated) * target_max_qvals
        )

        # Td-error
        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = chosen_action_qvals - targets.detach()

        mask = mask.expand_as(td_error)
        # Memory targets have shape (B, T, 1). A cache miss keeps the detached
        # current prediction, giving zero auxiliary error; hits add a separate
        # return-regression loss without gradients through the stored target.
        emdqn_td_error = qec_input_new.detach() - chosen_action_qvals
        emdqn_masked_td_error = emdqn_td_error * mask

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask

        # Normal L2 loss, take mean over actual data
        if self.args.mixer == "qplex_qatten":
            loss = (
                weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum() + q_attend_regs
            )
            emdqn_loss = (
                weight_episodes(emdqn_masked_td_error**2, per_weights).sum()
                / mask.sum()
                * self.args.emdqn_loss_weight
            )
            loss += emdqn_loss
        else:
            loss = weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum()
            emdqn_loss = (
                weight_episodes(emdqn_masked_td_error**2, per_weights).sum()
                / mask.sum()
                * self.args.emdqn_loss_weight
            )
            loss += emdqn_loss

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
                "e_m Q mean",
                (qec_input_new * mask).sum().item() / mask_elems,
                t_env,
            )
            self.logger.log_stat("em_ Q hit probability", episodic_q_hit_pro, t_env)
            self.logger.log_stat("emdqn_loss", emdqn_loss.item(), t_env)
            self.logger.log_stat("emdqn_curr_capacity", ec_buffer.ec_buffer.curr_capacity, t_env)
            self.logger.log_stat("emdqn_weight", self.args.emdqn_loss_weight, t_env)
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
        ec_buffer: EpisodicMemoryBuffer,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> ndarray:
        """Update the curiosity learner and train the main policy with intrinsic rewards and
        episodic-memory supervision.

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
            ec_buffer (EpisodicMemoryBuffer): EMC episodic return memory queried or refreshed
                alongside the ordinary replay buffer.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            ndarray: One detached, unweighted replay priority per sampled episode, in batch
                order. The runner uses these values to update PER sampling mass.
        """

        intrinsic_rewards = self.vdn_learner.train(
            batch, t_env, episode_num, imac=self.mac, timac=self.target_mac, per_weights=per_weights
        )
        priorities = self.sub_train(
            batch,
            t_env,
            episode_num,
            self.mac,
            self.mixer,
            self.optimiser,
            self.params,
            intrinsic_rewards=intrinsic_rewards,
            ec_buffer=ec_buffer,
            per_weights=per_weights,
        )

        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets(ec_buffer)
            self.last_target_update_episode = episode_num

        return priorities

    def _update_targets(self, ec_buffer: EpisodicMemoryBuffer) -> None:
        """Refresh target networks and rebuild the episodic-memory nearest-neighbor index.

        Args:
            ec_buffer (EpisodicMemoryBuffer): EMC episodic return memory queried or refreshed
                alongside the ordinary replay buffer.

        Returns:
            None: No value is returned.
        """
        ec_buffer.update_kdtree()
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
            [self.mac.agent, self.mixer],
            [self.optimiser],
            [self.params],
        ):
            to_cuda(self.mac, self.args.device)
            to_cuda(self.target_mac, self.args.device)
            to_cuda(self.vdn_learner)
            if self.mixer is not None:
                to_cuda(self.mixer, self.args.device)
                to_cuda(self.target_mixer, self.args.device)

    def save_models(self, path: str) -> None:
        """Save models, optimizers and each enabled normalizer's complete running history.

        Args:
            path: Existing checkpoint directory created and owned by the caller.

        Returns:
            None: Saves delayed networks, refresh counters and enabled moments without
            changing live weights or statistics. Reward moments use ``reward_normalization.th``;
            disabled reward normalization does not write a statistics file.
            The curiosity learner saves its separate history under ``curiosity/``.

        Raises:
            OSError: A checkpoint file cannot be created or written.
        """
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        save_states(path, {"opt.th": self.optimiser})
        # Curiosity has its own policy, predictor and optimizers, separate from EMC's mixer.
        curiosity_path = Path(path) / "curiosity"
        curiosity_path.mkdir(parents=True, exist_ok=True)
        self.vdn_learner.save_models(str(curiosity_path))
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
            The curiosity learner and its enabled normalization state are also required.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Normalization state is malformed or has incompatible feature dimensions.
            RuntimeError: Model or optimizer state is incompatible with the learner.
        """
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        self.mac.load_models(path)
        # Legacy checkpoints start from the corresponding online weights.
        self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
            self.target_mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
        load_states(path, {"opt.th": self.optimiser})
        curiosity_path = Path(path) / "curiosity"
        self.vdn_learner.load_models(str(curiosity_path))
        counters = load_delayed_state(
            path,
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )
        self.last_target_update_episode = counters.get("last_target_update_episode", 0)
