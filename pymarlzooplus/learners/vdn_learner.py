from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import numpy as np
import torch as th
import torch.nn.functional as func
from torch.optim import Adam, RMSprop

from pymarlzooplus.components.buffers.per_buffer import weight_episodes
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.controllers import REGISTRY as mac_REGISTRY
from pymarlzooplus.modules.mixers.qmix_mixer import qmixMixer
from pymarlzooplus.modules.mixers.vdn_mixer import vdnMixer
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor
    from torch.nn import Module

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
        """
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
        self.decay_stats_t_2 = 0
        self.state_shape = scheme["state"]["vshape"]

        self.optimiser = RMSprop(
            params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps
        )
        self.predict_optimiser = Adam(params=self.predict_params, lr=args.lr)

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
        error, or masked joint TD error when configured; optional episode weights affect
        optimization.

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
        mask = batch["filled"][:, :-1].float()
        # A terminal transition still contributes a loss. Its termination flag masks
        # the following transition; filled separately excludes padding.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        if self.args.standardise_rewards:
            self.rew_ms.update(rewards)
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        # Calculate estimated Q-Values
        mac.init_hidden(batch.batch_size)
        self.predict_mac.init_hidden(batch.batch_size)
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

        prediction_error = func.pairwise_distance(
            predict_mac_out, soft_target_mac_out_next, p=2.0, keepdim=True
        )
        prediction_mask = mask.repeat(1, 1, self.args.n_agents)
        prediction_error = (
            prediction_error.reshape(batch.batch_size, -1, self.args.n_agents) * prediction_mask
        )

        if self.args.mask_other_agents:
            intrinsic_rewards = (
                self.args.curiosity_scale * (prediction_error.detach()[:, :, 0:1])
            )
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
        predict_grad_norm = th.nn.utils.clip_grad_norm_(
            self.predict_params, self.args.grad_norm_clip
        )
        self.predict_optimiser.step()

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

        # Max over target Q-Values
        if self.args.double_q:
            # Get actions that maximise live Q (for double q-learning)
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]

        # Mix
        if self.mixer is not None:
            chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])
            target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:])

        # Calculate 1-step Q-Learning targets
        targets = rewards + self.args.gamma * (1 - terminated) * target_max_qvals

        # Td-error
        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = chosen_action_qvals - targets.detach()

        mask = mask.expand_as(td_error)

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask
        if self.args.use_qtotal_td:
            intrinsic_rewards = self.args.curiosity_scale * th.abs(
                masked_td_error.clone().detach()
            )

        # Normal L2 loss, take mean over actual data
        loss = weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum()

        masked_hit_prob = th.mean(is_max_action, dim=2) * mask
        hit_prob = masked_hit_prob.sum() / mask.sum()

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        self.optimiser.step()

        if self.args.curiosity_decay:
            if t_env - self.decay_stats_t >= self.args.curiosity_decay_cycle:
                if self.args.curiosity_decay_rate <= 1.0:
                    if self.args.curiosity_scale > self.args.curiosity_decay_stop:
                        self.args.curiosity_scale = (
                            self.args.curiosity_scale * self.args.curiosity_decay_rate
                        )
                    else:
                        self.args.curiosity_scale = self.args.curiosity_decay_stop
                else:
                    if self.args.curiosity_scale < self.args.curiosity_decay_stop:
                        self.args.curiosity_scale = (
                            self.args.curiosity_scale * self.args.curiosity_decay_rate
                        )
                    else:
                        self.args.curiosity_scale = self.args.curiosity_decay_stop

                self.decay_stats_t = t_env

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("vdn loss", loss.item(), t_env)
            self.logger.log_stat("curiosity_scale", self.args.curiosity_scale, t_env)
            self.logger.log_stat("curiosity_decay_rate", self.args.curiosity_decay_rate, t_env)
            self.logger.log_stat(
                "curiosity_decay_cycle", self.args.curiosity_decay_cycle, t_env
            )
            self.logger.log_stat("curiosity_decay_stop", self.args.curiosity_decay_stop, t_env)
            self.logger.log_stat("vdn hit_prob", hit_prob.item(), t_env)
            self.logger.log_stat("vdn grad_norm", grad_norm.item(), t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat("vdn prediction loss", prediction_loss.item(), t_env)
            self.logger.log_stat("vdn predict grad_norm", predict_grad_norm.item(), t_env)
            self.logger.log_stat(
                "vdn intrinsic rewards", intrinsic_rewards.sum().item() / mask_elems, t_env
            )
            self.logger.log_stat(
                "vdn extrinsic rewards", rewards.sum().item() / mask_elems, t_env
            )
            self.logger.log_stat(
                "vdn td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
            )
            self.logger.log_stat(
                "vdn q_taken_mean",
                (chosen_action_qvals * mask).sum().item() / (mask_elems * self.args.n_agents),
                t_env,
            )
            self.logger.log_stat(
                "vdn target_mean",
                (targets * mask).sum().item() / (mask_elems * self.args.n_agents),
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
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def _smooth_update_predict_targets(self) -> None:
        """Interpolate the slow curiosity target toward its live controller using the configured
        update rate.

        Returns:
            None: No value is returned.
        """
        self.soft_update(self.soft_target_mac, self.mac, self.args.soft_update_tau)

    @staticmethod
    def soft_update(target: Module, source: Module, tau: float) -> None:
        """Blend source parameters into target parameters with interpolation coefficient tau.

        Args:
            target (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            source (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            tau (float): Interpolation coefficient for target updates or sampling temperature,
                according to the containing method.

        Returns:
            None: No value is returned.
        """
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: No value is returned.
        """
        to_cuda(self.mac, self.args.device)
        to_cuda(self.target_mac, self.args.device)
        to_cuda(self.soft_target_mac, self.args.device)
        to_cuda(self.predict_mac, self.args.device)

        if self.mixer is not None:
            to_cuda(self.mixer, self.args.device)
            to_cuda(self.target_mixer, self.args.device)

    def save_models(self, path: str) -> None:
        """Save the learner's model and optimizer state dictionaries in the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.save_models(path)
        (Path(path) / "predict_mac").mkdir(parents=True, exist_ok=True)
        self.predict_mac.save_models("{}/predict_mac".format(path))

        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
            th.save(self.target_mixer.state_dict(), "{}/target_mixer.th".format(path))

        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))
        th.save(self.predict_optimiser.state_dict(), "{}/predict_opt.th".format(path))

    def load_models(self, path: str) -> None:
        """Restore the learner's saved model and optimizer states from the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.load_models(path)
        # Not quite right, but I don't want to save target networks
        self.target_mac.load_models(path)
        self.soft_target_mac.load_models(path)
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

        self.optimiser.load_state_dict(
            th.load("{}/opt.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.predict_optimiser.load_state_dict(
            th.load("{}/predict_opt.th".format(path), map_location=lambda storage, loc: storage)
        )
