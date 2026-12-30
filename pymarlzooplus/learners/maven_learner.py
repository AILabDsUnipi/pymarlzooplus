# Code based on: https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/learners/noise_q_learner.py


from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import numpy as np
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
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.auxiliary import maven_models
from pymarlzooplus.modules.mixers import maven_mixer
from pymarlzooplus.utils.learning import checkpoint_metadata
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
    validate_maven_networks,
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


class mavenLearner:
    """MAVEN latent-conditioned value learning with a trajectory discriminator.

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
            AssertionError: The target interval, Double Q setting, model dimensions,
                discriminator depth or mutual-information coefficient are invalid.
        """
        validate_target_interval_episodes(args.target_update_interval_episodes)
        validate_double_q(args)
        validate_maven_networks(args)
        self.args = args
        self.mac = mac
        self.target_mac = copy.deepcopy(mac)
        self.params = list(mac.parameters())
        self.logger = logger

        self.mixer = None
        if args.mixer is not None:
            assert args.mixer == "maven", "Wrong mixer selected for MAVEN: {}".format(args.mixer)
            self.mixer = maven_mixer.mavenMixer(args)
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        state_dim = (
            args.state_shape[0] * args.cnn_features_dim
            if mac.is_image
            else int(np.prod(args.state_shape))
        )
        discrim_input = state_dim + self.args.n_agents * self.args.n_actions
        self.rnn_agg = maven_models.RNNAggregator(discrim_input, args)
        self.discrim = maven_models.Discrim(
            args.trajectory_encoder_hidden_dim, self.args.num_latent_skills, args
        )
        self.params += list(self.discrim.parameters())
        self.params += list(self.rnn_agg.parameters())

        self.discrim_loss = th.nn.CrossEntropyLoss(reduction="none")
        self.optimiser = learner_optimizer(args, self.params)

        self.log_stats_t = -self.args.learner_log_interval - 1
        self.last_target_update_episode = 0

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> ndarray:
        """Optimize latent-conditioned TD values and the trajectory discriminator's
        mutual-information objective.

        Transition losses require filled current and next observations, excluding the final
        observation-only slot. True-terminal rewards remain valid; truncations retain their
        final bootstrap value. t_env drives logging/schedules and episode_num drives
        episode-based target synchronization where used.

        The discriminator uses each episode's hidden state after its last valid
        transition, including a true-terminal transition. Its gradients flow through
        that valid state/soft-action prefix; the final observation and trailing padding
        cannot extend the trajectory or overwrite its representation.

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

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        mask = transition_mask(batch)
        actions = transition_actions(batch, mask)
        avail_actions = batch["avail_actions"]
        # The episode latent is fixed across all T transitions: (B, Z) -> (B, T, Z).
        # Both live and target mixers condition on this same sampled latent.
        noise = batch["noise"][:, 0].unsqueeze(1).repeat(1, rewards.shape[1], 1)

        # Calculate estimated Q-Values
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)

        # Calculate the Q-Values necessary for the target
        with th.no_grad():
            target_mac_out = []
            self.target_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)
            target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Skip first timestep

        # Mask out unavailable actions
        target_mac_out = masked_action_scores(target_mac_out, avail_actions[:, 1:])
        # Reuse the same legal scores for selection and the discriminator.
        # Only the latter needs gradients through the live action utilities.
        masked_q = masked_action_scores(mac_out, avail_actions)

        # Max over target Q-Values
        if self.args.double_q:
            cur_max_actions = masked_q[:, 1:].max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]

        # Mix
        if self.mixer is not None:
            chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1], noise)
            with th.no_grad():
                target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:], noise)

        # ---------------- Trajectory discriminator ---------------- #
        q_softmax_actions = th.nn.functional.softmax(masked_q[:, :-1], dim=3)
        q_softmax_agents = q_softmax_actions.reshape(
            q_softmax_actions.shape[0], q_softmax_actions.shape[1], -1
        )
        states = batch["state"][:, :-1]
        if self.mac.is_image:
            # The discriminator's CNN is optimized by its mutual-information objective
            # and saved together with the recurrent trajectory aggregator.
            states = self.rnn_agg.cnn(states).flatten(start_dim=-2)
        # Concatenate the N*A soft-action features and state features at each step.
        # The trajectory encoder consumes (B, T, N*A+S) and supplies one final
        # valid hidden vector per episode to the latent discriminator.
        state_and_softactions = th.cat([q_softmax_agents, states], dim=2)
        h_to_use = th.zeros(
            (batch.batch_size, self.args.trajectory_encoder_hidden_dim),
            device=states.device,
        )
        hs = th.ones_like(h_to_use)
        for t in range(batch.max_seq_length - 1):
            hs = self.rnn_agg(state_and_softactions[:, t], hs)
            # Broadcast (B, 1) validity across hidden features. Each row keeps its
            # last real transition, even when another episode extends the batch.
            # Unselected later states receive no discriminator gradient; the final
            # observation still serves as a bootstrap input to the TD objective.
            h_to_use = th.where(mask[:, t].bool(), hs, h_to_use)
        s_and_softa_reshaped = h_to_use
        discrim_prediction = self.discrim(s_and_softa_reshaped)

        # Cross-Entropy
        target_repeats = 1
        discrim_target = (
            batch["noise"][:, 0]
            .long()
            .detach()
            .max(dim=1)[1]
            .unsqueeze(1)
            .repeat(1, target_repeats)
            .reshape(-1)
        )
        # The discriminator learns to recover the episode latent from behavior,
        # encouraging different latents to induce distinguishable trajectories.
        discrim_loss = self.discrim_loss(discrim_prediction, discrim_target)
        averaged_discrim_loss = weight_episodes(discrim_loss, per_weights).mean()
        # -------------- End Trajectory discriminator -------------- #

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

        # Normal L2 loss, take mean over actual data
        mask_expanded = mask.expand_as(td_error)
        masked_td_error = td_error * mask_expanded
        loss = weight_episodes(masked_td_error**2, per_weights).sum() / mask_expanded.sum()
        loss = loss + self.args.mutual_information_loss_coef * averaged_discrim_loss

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

        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if log_now:
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm.item(), t_env)
            mask_elems = mask_expanded.sum().item()
            self.logger.log_stat(
                "td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
            )
            self.logger.log_stat(
                "q_taken_mean",
                (chosen_action_qvals * mask_expanded).sum().item()
                / mask_elems,
                t_env,
            )
            self.logger.log_stat(
                "target_mean",
                (targets * mask_expanded).sum().item() / mask_elems,
                t_env,
            )
            self.logger.log_stat("discrim_loss", averaged_discrim_loss.item(), t_env)
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Priorities describe prediction error, so do not feed importance-weighted
            # losses back into the replay sampling distribution.
            return episode_priorities(td_error, mask_expanded)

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
            [self.mac.agent, self.mixer, self.rnn_agg, self.discrim],
            [self.optimiser],
            [self.params],
        ):
            to_cuda(self.mac)
            to_cuda(self.target_mac)
            to_cuda(self.discrim)
            to_cuda(self.rnn_agg)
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
        save_states(path, {"target_agent.th": self.target_mac.agent})
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
            th.save(self.target_mixer.state_dict(), "{}/target_mixer.th".format(path))
        save_states(
            path, {"discrim.th": self.discrim, "rnn_agg.th": self.rnn_agg, "opt.th": self.optimiser}
        )
        save_delayed_state(path, {"last_target_update_episode": self.last_target_update_episode})

    def load_models(self, path: str) -> None:
        """Check model settings before restoring the saved network and optimizer states.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Restores the saved networks, optimizers and delayed state.

        Raises:
            FileNotFoundError: A required checkpoint component is missing.
            ValueError: Model settings, checkpoint layout or update counters are incompatible.
        """
        checkpoint_metadata.validate(path, self.args)
        self.mac.load_models(path)
        load_states(path, {"target_agent.th": self.target_mac.agent})
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
            self.target_mixer.load_state_dict(
                th.load(
                    "{}/target_mixer.th".format(path), map_location=lambda storage, loc: storage
                )
            )
        load_states(
            path, {"discrim.th": self.discrim, "rnn_agg.th": self.rnn_agg, "opt.th": self.optimiser}
        )
        counters = load_delayed_state(
            path,
            counter_names=("last_target_update_episode",),
        )
        self.last_target_update_episode = counters["last_target_update_episode"]
