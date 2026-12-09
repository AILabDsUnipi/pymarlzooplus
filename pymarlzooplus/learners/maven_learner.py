# Code based on: https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/learners/noise_q_learner.py


from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import numpy as np
import torch as th
from torch.optim import RMSprop

from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.modules.mixers.maven_mixer import mavenMixer as mavenMixer
from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder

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
        """
        self.args = args
        self.mac = mac
        self.target_mac = copy.deepcopy(mac)
        self.params = list(mac.parameters())
        self.logger = logger

        self.mixer = None
        if args.mixer is not None:
            assert args.mixer == "maven", "Wrong mixer selected for MAVEN: {}".format(args.mixer)
            self.mixer = mavenMixer(args)
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        state_dim = (
            args.state_shape[0] * args.cnn_features_dim
            if mac.is_image
            else int(np.prod(args.state_shape))
        )
        discrim_input = state_dim + self.args.n_agents * self.args.n_actions
        self.rnn_agg = RNNAggregator(discrim_input, args)
        self.discrim = Discrim(
            args.trajectory_encoder_hidden_dim, self.args.num_latent_skills, args
        )
        self.params += list(self.discrim.parameters())
        self.params += list(self.rnn_agg.parameters())

        self.discrim_loss = th.nn.CrossEntropyLoss(reduction="none")
        self.optimiser = RMSprop(
            params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps
        )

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

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float().clone()
        # A terminal transition still contributes a loss. Its termination flag masks
        # the following transition; filled separately excludes padding.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]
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
        target_mac_out = []
        self.target_mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            target_agent_outs = self.target_mac.forward(batch, t=t)
            target_mac_out.append(target_agent_outs)
        target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Skip first timestep

        # Mask out unavailable actions
        target_mac_out = target_mac_out.clone()
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999

        # Max over target Q-Values
        if self.args.double_q:
            mac_out = mac_out.clone()
            mac_out[avail_actions == 0] = -9999999
            cur_max_actions = mac_out[:, 1:].max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]

        # Mix
        if self.mixer is not None:
            chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1], noise)
            target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:], noise)

        # Discriminator
        mac_out = mac_out.clone()
        mac_out[avail_actions == 0] = -9999999
        q_softmax_actions = th.nn.functional.softmax(mac_out[:, :-1], dim=3)
        q_softmax_agents = q_softmax_actions.reshape(
            q_softmax_actions.shape[0], q_softmax_actions.shape[1], -1
        )
        states = batch["state"][:, :-1]
        if self.mac.is_image:
            # The discriminator's CNN is optimized by its mutual-information objective
            # and saved together with the recurrent trajectory aggregator.
            states = self.rnn_agg.cnn(states).flatten(start_dim=-2)
        state_and_softactions = th.cat([q_softmax_agents, states], dim=2)
        h_to_use = th.zeros(size=(batch.batch_size, self.args.trajectory_encoder_hidden_dim)).to(
            states.device
        )
        hs = th.ones_like(h_to_use)
        for t in range(batch.max_seq_length - 1):
            hs = self.rnn_agg(state_and_softactions[:, t], hs)
            for b in range(batch.batch_size):
                if t == batch.max_seq_length - 2 or (mask[b, t] == 1 and mask[b, t + 1] == 0):
                    h_to_use[b] = hs[b]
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

        # Calculate 1-step Q-Learning targets
        targets = rewards + self.args.gamma * (1 - terminated) * target_max_qvals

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
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        self.optimiser.step()

        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm.item(), t_env)
            mask_elems = mask_expanded.sum().item()
            self.logger.log_stat(
                "td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
            )
            self.logger.log_stat(
                "q_taken_mean",
                (chosen_action_qvals * mask_expanded).sum().item()
                / (mask_elems * self.args.n_agents),
                t_env,
            )
            self.logger.log_stat(
                "target_mean",
                (targets * mask_expanded).sum().item() / (mask_elems * self.args.n_agents),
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
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: No value is returned.
        """
        self.mac.cuda()
        self.target_mac.cuda()
        self.discrim.cuda()
        self.rnn_agg.cuda()
        if self.mixer is not None:
            self.mixer.cuda()
            self.target_mixer.cuda()

    def save_models(self, path: str) -> None:
        """Save the learner's model and optimizer state dictionaries in the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.save_models(path)
        th.save(self.target_mac.agent.state_dict(), "{}/target_agent.th".format(path))
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
            th.save(self.target_mixer.state_dict(), "{}/target_mixer.th".format(path))
        th.save(self.discrim.state_dict(), "{}/discrim.th".format(path))
        th.save(self.rnn_agg.state_dict(), "{}/rnn_agg.th".format(path))
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))

    def load_models(self, path: str) -> None:
        """Restore the learner's saved model and optimizer states from the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.load_models(path)
        self.target_mac.agent.load_state_dict(
            th.load("{}/target_agent.th".format(path), map_location=lambda storage, loc: storage)
        )
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
            self.target_mixer.load_state_dict(
                th.load(
                    "{}/target_mixer.th".format(path), map_location=lambda storage, loc: storage
                )
            )
        self.discrim.load_state_dict(
            th.load("{}/discrim.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.rnn_agg.load_state_dict(
            th.load("{}/rnn_agg.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.optimiser.load_state_dict(
            th.load("{}/opt.th".format(path), map_location=lambda storage, loc: storage)
        )


class Discrim(th.nn.Module):
    """Trajectory-feature classifier predicting the episode's MAVEN latent variable.

    Args:
        input_size (int): Width of the input feature dimension.
        output_size (int): Width of the output feature dimension.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_size: int, output_size: int, args: SimpleNamespace) -> None:
        """Build the latent classifier with the configured hidden width and output categories.

        Args:
            input_size (int): Width of the input feature dimension.
            output_size (int): Width of the output feature dimension.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()

        self.args = args

        layers = [th.nn.Linear(input_size, self.args.discriminator_hidden_dim), th.nn.ReLU()]
        for _ in range(self.args.discriminator_num_layers - 1):
            layers.append(
                th.nn.Linear(self.args.discriminator_hidden_dim, self.args.discriminator_hidden_dim)
            )
            layers.append(th.nn.ReLU())
        layers.append(th.nn.Linear(self.args.discriminator_hidden_dim, output_size))

        self.model = th.nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Return latent-class logits for the supplied trajectory features.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.

        Returns:
            Tensor: Latent-class logits predicted from the aggregated trajectory features.
        """
        return self.model(x)


class RNNAggregator(th.nn.Module):
    """GRU feature aggregator used by the MAVEN trajectory discriminator.

    Args:
        input_size (int): Width of the input feature dimension.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_size: int, args: SimpleNamespace) -> None:
        """Construct the recurrent trajectory-feature aggregator.

        Args:
            input_size (int): Width of the input feature dimension.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()

        self.args = args
        self.input_size = input_size
        if isinstance(args.state_shape, tuple) and len(args.state_shape) == 4:
            self.cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)
        output_size = args.trajectory_encoder_hidden_dim

        self.rnn = th.nn.GRUCell(input_size, output_size)

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        """Advance the trajectory GRU cell and return its updated hidden state.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.
            h (Tensor): Recurrent hidden state carried from the previous step.

        Returns:
            Tensor: Updated GRUCell hidden state of shape (batch,
                trajectory_encoder_hidden_dim).
        """
        return self.rnn(x, h)
