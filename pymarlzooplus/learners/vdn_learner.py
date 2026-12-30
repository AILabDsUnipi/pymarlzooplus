from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import torch as th
import torch.nn.functional as func

from pymarlzooplus.components.action_selection.selectors import masked_action_scores
from pymarlzooplus.components.buffers.per_buffer import weight_episodes
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.components.optimizers import (
    OptimizerSettings,
    build_optimizer,
    learner_optimizer,
)
from pymarlzooplus.controllers import REGISTRY as mac_REGISTRY
from pymarlzooplus.modules.mixers.vdn_mixer import vdnMixer
from pymarlzooplus.utils.learning.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.learning.rl_utils import one_step_returns
from pymarlzooplus.utils.runtime.config_utils import (
    validate_double_q,
    validate_target_interval_episodes,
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
    from pymarlzooplus.utils.logger_utils import Logger


class vdnLearner:
    """EMC auxiliary curiosity learner using predictive errors and value-decomposition updates.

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
        groups (Optional[Dict[str, int]]): Sizes of named entity groups; the agents group
            contains the number of cooperating agents. Defaults to ``None``.
    """

    def __init__(
        self,
        mac: Union[basicController, nonSharedController, maddpgController],
        scheme: Dict[str, Dict[str, Any]],
        logger: Logger,
        args: SimpleNamespace,
        groups: Optional[Dict[str, int]] = None,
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
            groups (Optional[Dict[str, int]]): Sizes of named entity groups; the agents group
                contains the number of cooperating agents. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The target copy interval or Double Q setting is invalid.
        """
        validate_target_interval_episodes(args.target_update_interval_episodes)
        validate_double_q(args)
        self.args = args
        self.mac = copy.deepcopy(mac)
        self.target_mac = copy.deepcopy(mac)
        self.soft_target_mac = copy.deepcopy(mac)
        self.logger = logger

        self.params = list(self.mac.parameters())

        self.last_target_update_episode = 0

        self.mixer = vdnMixer()
        self.target_mixer = copy.deepcopy(self.mixer)
        self.predict_mac = mac_REGISTRY[args.mac](scheme, groups, args)

        self.params += list(self.mixer.parameters())
        self.predict_params = list(self.predict_mac.parameters())

        self.decay_stats_t = 0
        self.state_shape = scheme["state"]["vshape"]

        self.optimiser = learner_optimizer(args, self.params)
        self.predict_optimiser = build_optimizer(
            args.aux_optimizer,
            self.predict_params,
            OptimizerSettings(lr=args.lr),
        )

        self.log_stats_t = -self.args.learner_log_interval - 1
        self._device = "cuda" if args.use_cuda and th.cuda.is_available() else "cpu"
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=self._device)

    def subtrain(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        mac: Union[basicController, nonSharedController, maddpgController],
        imac: Optional[Union[basicController, nonSharedController, maddpgController]] = None,
        timac: Optional[Union[basicController, nonSharedController, maddpgController]] = None,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Tensor:
        """Train the EMC curiosity predictor and auxiliary TD objective, then return intrinsic
        rewards.

        Prediction targets come from a detached slowly updated network. Rewards use prediction
        error, or masked joint TD error when configured. Optional episode weights affect
        optimization. Both losses and reward moments exclude padding and observation-only
        slots, including the final observation of a shorter truncated episode.

        This batch uses the current curiosity scale. At the end of a cycle, the
        bounded scale takes effect on the next update, even at the same t_env.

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
            imac (Optional[Union[basicController, nonSharedController, maddpgController]]): Controller
                providing the policy network and recurrent-state/action-selection interface.
                Defaults to ``None``. Accepted for interface compatibility; this implementation
                does not read it directly.
            timac (Optional[Union[basicController, nonSharedController, maddpgController]]): Controller
                providing the policy network and recurrent-state/action-selection interface.
                Defaults to ``None``. Accepted for interface compatibility; this implementation
                does not read it directly.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            Tensor: Rewards aligned with the sampled transitions; singleton trailing axes
                support broadcasting across agents.
        """

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float() * batch["filled"][:, 1:].float()
        # A terminal transition still contributes a loss. Its termination flag masks
        # the following transition; a filled successor excludes observation-only slots.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        if self.args.standardise_rewards:
            self.rew_ms.update(rewards[mask.squeeze(-1).bool()])
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        # Calculate estimated Q-Values
        mac.init_hidden(batch.batch_size)
        self.predict_mac.init_hidden(batch.batch_size)
        with th.no_grad():
            self.target_mac.init_hidden(batch.batch_size)
            self.soft_target_mac.init_hidden(batch.batch_size)
            target_mac_out = self.target_mac.forward(batch, batch.max_seq_length, batch_inf=True)[
                :, 1:, ...
            ]
            soft_target_mac_out = self.soft_target_mac.forward(
                batch, batch.max_seq_length, batch_inf=True
            )[:, 1:, ...]

        mac_out = mac.forward(batch, batch.max_seq_length, batch_inf=True)
        predict_mac_out = self.predict_mac.forward(batch, batch.max_seq_length, batch_inf=True)[
            :, 1:, ...
        ]

        soft_target_mac_out_next = soft_target_mac_out.clone().detach()
        soft_target_mac_out_next = (
            soft_target_mac_out_next.contiguous().view(-1, self.args.n_actions) * 10
        )

        predict_mac_out = predict_mac_out.contiguous().view(-1, self.args.n_actions)

        # Compare action-value vectors (B*T*N, A) using their Euclidean distance.
        # The detached, scaled slow target supervises only the predictor; reshape
        # the resulting distances to (B, T, N) before removing padded entries.
        prediction_error = func.pairwise_distance(
            predict_mac_out, soft_target_mac_out_next, p=2.0, keepdim=True
        )
        prediction_mask = mask.repeat(1, 1, self.args.n_agents)
        prediction_error = (
            prediction_error.reshape(batch.batch_size, -1, self.args.n_agents) * prediction_mask
        )

        # Curiosity is a detached reward (B, T, 1): select agent zero or average
        # over agents. Its later use by EMC must not backpropagate into this predictor.
        if self.args.mask_other_agents:
            intrinsic_rewards = self.args.curiosity_scale * (prediction_error.detach()[:, :, 0:1])
        else:
            intrinsic_rewards = self.args.curiosity_scale * (
                prediction_error.mean(dim=-1, keepdim=True).detach()
            )

        # Loss and optimization
        prediction_loss = (
            weight_episodes(prediction_error, per_weights).sum() / prediction_mask.sum()
        )
        self.predict_optimiser.zero_grad()
        prediction_loss.backward()
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        predict_grad_norm = clip_grad_norm(
            self.predict_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.predict_optimiser.step()

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim

        x_mac_out = masked_action_scores(mac_out.detach(), avail_actions)
        max_action_qvals, max_action_index = x_mac_out[:, :-1].max(dim=3)

        max_action_index = max_action_index.detach().unsqueeze(3)
        is_max_action = (max_action_index == actions).int().float()

        target_mac_out = masked_action_scores(target_mac_out, avail_actions[:, 1:])

        # Max over target Q-Values
        if self.args.double_q:
            # Get actions that maximise live Q (for double q-learning)
            cur_max_actions = x_mac_out[:, 1:].max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]

        # Mix
        if self.mixer is not None:
            chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])
            with th.no_grad():
                target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:])

        # Calculate 1-step Q-Learning targets
        targets = one_step_returns(
            rewards,
            mask,
            target_max_qvals,
            self.args.gamma,
            terminated=terminated,
        )

        # Td-error
        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = chosen_action_qvals - targets.detach()

        mask = mask.expand_as(td_error)

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask
        if self.args.use_qtotal_td:
            intrinsic_rewards = self.args.curiosity_scale * th.abs(masked_td_error.clone().detach())

        # Normal L2 loss, take mean over actual data
        loss = weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum()

        masked_hit_prob = th.mean(is_max_action, dim=2) * mask
        hit_prob = masked_hit_prob.sum() / mask.sum()

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = clip_grad_norm(
            self.params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.optimiser.step()

        if (
            self.args.curiosity_decay
            and t_env - self.decay_stats_t >= self.args.curiosity_decay_cycle
        ):
            # Bound the product immediately. Testing the old scale would let the
            # next cycle use a value below the floor or above the ceiling.
            rate = self.args.curiosity_decay_rate
            stop = self.args.curiosity_decay_stop
            next_scale = self.args.curiosity_scale * rate
            self.args.curiosity_scale = (
                max(next_scale, stop) if rate <= 1.0 else min(next_scale, stop)
            )
            self.decay_stats_t = t_env

        if log_now:
            self.logger.log_stat("vdn loss", loss.item(), t_env)
            self.logger.log_stat("curiosity_scale", self.args.curiosity_scale, t_env)
            self.logger.log_stat("curiosity_decay_rate", self.args.curiosity_decay_rate, t_env)
            self.logger.log_stat("curiosity_decay_cycle", self.args.curiosity_decay_cycle, t_env)
            self.logger.log_stat("curiosity_decay_stop", self.args.curiosity_decay_stop, t_env)
            self.logger.log_stat("vdn hit_prob", hit_prob.item(), t_env)
            self.logger.log_stat("vdn grad_norm", grad_norm.item(), t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat("vdn prediction loss", prediction_loss.item(), t_env)
            self.logger.log_stat("vdn predict grad_norm", predict_grad_norm.item(), t_env)
            self.logger.log_stat(
                "vdn intrinsic rewards", (intrinsic_rewards * mask).sum().item() / mask_elems, t_env
            )
            self.logger.log_stat(
                "vdn extrinsic rewards",
                (rewards * mask).sum().item() / mask_elems,
                t_env,
            )
            self.logger.log_stat(
                "vdn td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
            )
            self.logger.log_stat(
                "vdn q_taken_mean",
                (chosen_action_qvals * mask).sum().item() / mask_elems,
                t_env,
            )
            self.logger.log_stat(
                "vdn target_mean",
                (targets * mask).sum().item() / mask_elems,
                t_env,
            )

            self.log_stats_t = t_env

        return intrinsic_rewards

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        imac: Optional[Union[basicController, nonSharedController, maddpgController]] = None,
        timac: Optional[Union[basicController, nonSharedController, maddpgController]] = None,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Tensor:
        """Update the curiosity predictor and auxiliary value model, then refresh their target
        networks.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

        Return detached intrinsic rewards for the main EMC learner, rather than replay
        priorities.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Number of completed episodes, used for episode-based progress or
                target-update schedules.
            imac (Optional[Union[basicController, nonSharedController, maddpgController]]): Controller
                providing the policy network and recurrent-state/action-selection interface.
                Defaults to ``None``.
            timac (Optional[Union[basicController, nonSharedController, maddpgController]]): Controller
                providing the policy network and recurrent-state/action-selection interface.
                Defaults to ``None``.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            Tensor: Rewards aligned with the sampled transitions; singleton trailing axes
                support broadcasting across agents.
        """

        intrinsic_rewards = self.subtrain(
            batch, t_env, episode_num, self.mac, imac=imac, timac=timac, per_weights=per_weights
        )

        self._smooth_update_predict_targets()
        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        return intrinsic_rewards

    def _update_targets(self) -> None:
        """Refresh the target networks from their live counterparts and log the synchronization.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_mac, self.mac))
        if self.mixer is not None:
            hard_update((self.target_mixer, self.mixer))
        self.logger.console_logger.info("Updated target network")

    def _smooth_update_predict_targets(self) -> None:
        """Interpolate the slow curiosity target toward its live controller using the configured
        update rate.

        Returns:
            None: No value is returned.
        """
        soft_update(
            self.soft_target_mac.parameters(), self.mac.parameters(), self.args.soft_update_tau
        )

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent, self.mixer, self.predict_mac.agent],
            [self.optimiser, self.predict_optimiser],
            [self.params, self.predict_params],
        ):
            to_cuda(self.mac, self.args.device)
            to_cuda(self.target_mac, self.args.device)
            to_cuda(self.soft_target_mac, self.args.device)
            to_cuda(self.predict_mac, self.args.device)

            if self.mixer is not None:
                to_cuda(self.mixer, self.args.device)
                to_cuda(self.target_mixer, self.args.device)

    def save_models(self, path: str) -> None:
        """Save models, optimizers and each enabled normalizer's complete running history.

        Args:
            path: Existing checkpoint directory created and owned by the caller.

        Returns:
            None: Saves the curiosity schedule along with delayed networks, refresh
            counters and enabled reward moments. The live learner is unchanged.

        Raises:
            OSError: A checkpoint file cannot be created or written.
        """
        self.mac.save_models(path)
        (Path(path) / "predict_mac").mkdir(parents=True, exist_ok=True)
        self.predict_mac.save_models("{}/predict_mac".format(path))

        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
            th.save(self.target_mixer.state_dict(), "{}/target_mixer.th".format(path))

        save_states(path, {"opt.th": self.optimiser, "predict_opt.th": self.predict_optimiser})
        if self.args.standardise_rewards:
            save_states(path, {"reward_normalization.th": self.rew_ms})
        # The next reward uses the live multiplier before any scheduled decay.
        th.save(
            {"scale": float(self.args.curiosity_scale), "last_decay": int(self.decay_stats_t)},
            Path(path) / "curiosity_schedule.th",
        )
        save_delayed_state(
            path,
            {"last_target_update_episode": self.last_target_update_episode},
            agent=self.target_mac.agent,
            soft_agent=self.soft_target_mac.agent,
        )

    def load_models(self, path: str) -> None:
        """Restore models, optimizers and required running normalization state.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            Restores the curiosity scale, decay position and delayed networks.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: The schedule or reward moments are malformed.
            RuntimeError: Model or optimizer state is incompatible with the learner.
        """
        schedule = th.load(
            Path(path) / "curiosity_schedule.th", map_location="cpu", weights_only=True
        )
        if (
            not isinstance(schedule, dict)
            or set(schedule) != {"scale", "last_decay"}
            or type(schedule["scale"]) is not float
            or not math.isfinite(schedule["scale"])
            or schedule["scale"] < 0
            or type(schedule["last_decay"]) is not int
            or schedule["last_decay"] < 0
        ):
            raise ValueError("Invalid EMC curiosity schedule")
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        self.mac.load_models(path)
        self.predict_mac.load_models("{}/predict_mac".format(path))

        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
            self.target_mixer.load_state_dict(
                th.load(
                    "{}/target_mixer.th".format(path), map_location=lambda storage, loc: storage
                )
            )

        load_states(path, {"opt.th": self.optimiser, "predict_opt.th": self.predict_optimiser})
        counters = load_delayed_state(
            path,
            counter_names=("last_target_update_episode",),
            agent=self.target_mac.agent,
            soft_agent=self.soft_target_mac.agent,
        )
        self.last_target_update_episode = counters["last_target_update_episode"]
        self.args.curiosity_scale = schedule["scale"]
        self.decay_stats_t = schedule["last_decay"]
