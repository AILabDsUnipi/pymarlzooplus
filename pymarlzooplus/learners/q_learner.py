from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import torch as th

from pymarlzooplus.components.action_selection.selectors import masked_action_scores
from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_actions,
    transition_mask,
)
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.mixers import build_mixer
from pymarlzooplus.utils.environments.predator_prey import predator_prey_progress
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.learning.learner_utils import TargetUpdateSchedule
from pymarlzooplus.utils.learning.rl_utils import one_step_returns
from pymarlzooplus.utils.runtime.config_utils import (
    validate_double_q,
    validate_eoi_config,
    validate_predator_prey_progress,
    validate_running_normalization,
)
from pymarlzooplus.utils.torch_utils import (
    clip_grad_norm,
    preserve_optimizer_bindings,
    soft_update,
    to_cuda,
)

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.modules.explorers.eoi_explorer import eoiExplorer
    from pymarlzooplus.utils.logger_utils import Logger


class qLearner:
    """Shared IQL, VDN, and QMIX temporal-difference learning, selected through the mixer
    configuration.

    Args:
        mac (Union[basicController, nonSharedController, maddpgController]): Controller
            providing the policy network and recurrent-state/action-selection interface.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode. Accepted for interface compatibility; this implementation does not read
            it directly.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    supports_per = True
    explorer: eoiExplorer  # Shared with the runner when the EOI preset is active.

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
                episode. Accepted for interface compatibility; this implementation does not read
                it directly.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Invalid target update, Double Q, normalization, EOI or
                predator progress setting.
            ValueError: Unknown reward reduction for predator progress.
        """
        validate_double_q(args)
        validate_running_normalization(args)
        validate_predator_prey_progress(args)
        self.args = args
        self.target_schedule: TargetUpdateSchedule = TargetUpdateSchedule(args)
        if args.name == "eoi":
            # Direct construction must record the same mode as the Sacred launcher.
            args.eoi_mode = validate_eoi_config(args)
        self.eoi_mode: Optional[str] = args.eoi_mode if args.name == "eoi" else None
        self.n_agents = args.n_agents
        self.mac = mac
        self.logger = logger

        self.params = list(mac.parameters())

        self.mixer = None
        if args.mixer is not None:
            self.mixer = build_mixer(args, allowed=("vdn", "qmix"))
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        self.optimiser = learner_optimizer(args, self.params)

        # a little wasteful to deepcopy (e.g., duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.training_steps: int = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            # A mixer predicts one joint value; independent Q-learning retains N channels.
            value_width = 1 if self.mixer is not None else self.n_agents
            self.ret_ms = RunningMeanStd(shape=(value_width,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> ndarray:
        r"""Fit one-step TD targets using independent or mixed agent action values.

        Transition losses require filled current and next observations, excluding the final
        observation-only slot. True-terminal rewards remain valid; truncations retain their
        final bootstrap value. Synchronize both agent and mixer targets after optimization.
        PyMARL and UPDeT count episodes. EPyMARL counts optimizer steps on sampled
        batches, including repeated replay updates from a single collection.

        EOI shaping adds the mean identity bonus to the joint QMIX target before
        normalization. Exploration changes behavior during collection. Auxiliary
        gradient adds a separate agent objective. Both retain the task reward.
        Optional CooperativePredatorPrey shaping adds the discounted change in
        the team's capture potential before normalization, leaving replay intact.
        Reward and return moments include only real transitions, retaining terminal rewards
        and excluding padding/final observation slots. Normalized invalid entries are zero.

        Optional per_weights correct the sampled episode losses. With prioritized replay
        enabled, return one detached TD-error priority per episode; priorities exclude padding
        and are independent of importance weights.

        .. math::

            y_t=r_t+\gamma(1-d_t)\max_{\mathbf{v}}Q_{target}(s_{t+1},\mathbf{v}),\quad L=\frac{\sum_{b,t}w_b(m_{b,t}(Q_{b,t}-y_{b,t}))^2}{\sum_{b,t}m_{b,t}}

        d is the true-terminal indicator, m the valid-transition mask, and w the optional
        episode importance weight (one without PER). Double-Q mode selects actions with the
        online network and evaluates them with the target network. Optional return normalization
        is applied before the TD error.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Training episodes completed before collection. Used for
                hard copies when target_update_unit is episodes. Repeated learner
                updates from the same collection receive the same count.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            ndarray: One detached, unweighted replay priority per sampled episode, in batch
                order. The runner uses these values to update PER sampling mass.

        Raises:
            ValueError: Predator progress is enabled with an incompatible observation layout.
        """

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        mask = transition_mask(batch)
        actions = transition_actions(batch, mask)
        avail_actions = batch["avail_actions"]

        if self.eoi_mode == "reward_shaping":
            # PyMARLzooplus extension. QMIX fits one joint value, so average
            # per-agent bonuses into [B,T,1] to keep their scale independent
            # of team size. The paper's QMIX auxiliary gradient is a different objective.
            scores = self.explorer.get_intrinsic_rewards(batch)
            rewards = rewards + float(self.args.eoi_intrinsic_reward_coef) * scores.mean(
                dim=-1,
                keepdim=True,
            )
        if self.args.mpe_predator_prey_progress:
            bonus = predator_prey_progress(batch["obs"], mask, terminated, self.args.gamma)
            # Keep the bonus in the same units as Gymma's capture reward.
            if self.args.env_args["reward_scalarisation"] == "mean":
                bonus = bonus / self.n_agents
            rewards = rewards + bonus
        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, mask)

        # B episodes, T transitions, N agents, A actions: recurrent outputs include
        # the bootstrap observation, giving mac_out shape (B, T+1, N, A).
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Gather recorded actions (B, T, N, 1), then remove the action axis:
        # chosen_action_qvals has shape (B, T, N).
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim

        # Calculate the Q-Values necessary for the target
        with th.no_grad():
            target_mac_out = []
            self.target_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)

            # We don't need the first timesteps Q-Value estimate for calculating targets
            target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Concat across time

        if self.eoi_mode == "auxiliary_gradient":
            # Supply complete action vectors before masking for argmax. The
            # delayed inputs start at t + 1 and live inputs start at t.
            auxiliary_value, ivf_loss = self.explorer.auxiliary_gradient(
                batch,
                mac_out[:, :-1],
                target_mac_out,
                per_weights,
            )

        # Mask out unavailable actions
        target_mac_out = masked_action_scores(target_mac_out, avail_actions[:, 1:])

        # Max over target Q-Values
        if self.args.double_q:
            # Get actions that maximise live Q (for double q-learning)
            mac_out_detach = masked_action_scores(mac_out.detach(), avail_actions)
            cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]

        # A mixer reduces N utilities to one joint value (B, T, 1). Without
        # mixing, the shared reward and termination flag broadcast over N.
        if self.mixer is not None:
            chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])
            with th.no_grad():
                target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:])

        if self.args.standardise_returns:
            target_max_qvals = target_max_qvals * self.ret_ms.scale + self.ret_ms.mean

        # Calculate 1-step Q-Learning targets
        targets = one_step_returns(
            rewards,
            mask,
            target_max_qvals,
            self.args.gamma,
            terminated=terminated,
        )

        if self.args.standardise_returns:
            targets = self.ret_ms.update_and_normalize(targets, mask)

        # Td-error
        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = chosen_action_qvals - targets.detach()
        mask = mask.expand_as(td_error)

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask

        # Average squared TD error over valid entries; PER weights broadcast
        # over each sampled episode without changing the padding denominator.
        loss = weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum()
        if self.eoi_mode == "auxiliary_gradient":
            # Jiang and Lu (2021), Section 3.3. Minimize L_TD - alpha * sum_i Q_i^p.
            # Only the individual agent outputs enter the second term. The mixer
            # receives the team TD gradient and PER priorities use the same TD error.
            loss = loss - float(self.args.eoi_auxiliary_gradient_coef) * auxiliary_value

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

        self.training_steps += 1
        self.target_schedule.after_update(
            episode_num,
            self.training_steps,
            self._update_targets_hard,
            self._update_targets_soft,
        )

        if log_now:
            self.logger.log_stat("loss", loss.item(), t_env)
            if self.eoi_mode == "auxiliary_gradient":
                self.logger.log_stat("eoi_auxiliary_value", auxiliary_value.item(), t_env)
                self.logger.log_stat("eoi_ivf_loss", ivf_loss.item(), t_env)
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

    def _update_targets_hard(self) -> None:
        """Copy live network parameters into the corresponding target networks.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_mac, self.mac))
        if self.mixer is not None:
            hard_update((self.target_mixer, self.mixer))
        if self.eoi_mode == "auxiliary_gradient":
            hard_update((self.explorer.ivf_tar, self.explorer.ivf))

    def _update_targets_soft(self, tau: float) -> None:
        """Interpolate target parameters toward live parameters by tau.

        Each target becomes (1 - tau) * target + tau * live without creating a training gradient
        graph.

        Args:
            tau (float): Interpolation coefficient for target updates or sampling temperature,
                according to the containing method.

        Returns:
            None: No value is returned.
        """
        soft_update(self.target_mac.parameters(), self.mac.parameters(), tau)
        if self.mixer is not None:
            soft_update(self.target_mixer.parameters(), self.mixer.parameters(), tau)
        if self.eoi_mode == "auxiliary_gradient":
            soft_update(self.explorer.ivf_tar.parameters(), self.explorer.ivf.parameters(), tau)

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

    def save_models(self, path: str) -> None:
        """Save model settings, weights, optimizers and enabled normalization histories.

        Args:
            path: Existing checkpoint directory created and owned by the caller.

        Returns:
            None: Saves delayed networks, refresh counters and enabled moments without
            changing live weights or statistics. Reward moments use ``reward_normalization.th``;
            return moments use ``return_normalization.th`` when enabled.

        Raises:
            OSError: A checkpoint file cannot be created or written.
        """
        checkpoint_metadata.save(path, self.args)
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        save_states(path, {"opt.th": self.optimiser})
        if self.args.standardise_rewards:
            save_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            save_states(path, {"return_normalization.th": self.ret_ms})
        save_delayed_state(
            path,
            {
                "training_steps": self.training_steps,
                self.target_schedule.counter_name: self.target_schedule.last_update,
            },
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )

    def load_models(self, path: str) -> None:
        """Check model settings before restoring networks, optimizers and running moments.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            Restores delayed networks and the hard-copy counter in its saved unit.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Model settings, normalization state or target clock are incompatible.
            RuntimeError: Model or optimizer state is incompatible with the learner.
        """
        checkpoint_metadata.validate(path, self.args)
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            load_states(path, {"return_normalization.th": self.ret_ms})
        self.mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
        load_states(path, {"opt.th": self.optimiser})
        counters = load_delayed_state(
            path,
            counter_names=("training_steps",),
            target_schedule=self.target_schedule,
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )
        self.training_steps = counters["training_steps"]
