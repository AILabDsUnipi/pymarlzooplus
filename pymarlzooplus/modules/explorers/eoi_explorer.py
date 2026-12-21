from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.components.buffers.regular_buffer import transition_mask
from pymarlzooplus.components.optimizers import OptimizerSettings, build_optimizer
from pymarlzooplus.utils.learning.checkpoint_utils import load_states
from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageEncoder,
    restore_image_border,
)
from pymarlzooplus.utils.runtime.config_utils import validate_eoi_config
from pymarlzooplus.utils.torch_utils import soft_update, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device
    from torch.nn import Module

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.utils.logger_utils import Logger


class eoiExplorer(object):
    """Learn agent identity from observations and use it for shaping or exploration.

    In reward_shaping mode only the classifier is trained. The learner queries its
    latest probabilities while constructing targets. Exploration adds a separate
    intrinsic value function (IVF) and uses it to select occasional training actions.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        episode_limit (int): Maximum number of environment transitions before the episode is
            truncated.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages. Accepted for interface compatibility; this implementation does not
            read it directly.
    """

    def __init__(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        args: SimpleNamespace,
        episode_limit: int,
        logger: Logger,
    ) -> None:
        """Create the classifier and the optional intrinsic value networks.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Replay schema containing observation/action shapes.
            groups (Dict[str, int]): Number of agents in the ``agents`` group.
            args (SimpleNamespace): Exploration probabilities, learning rates, and CNN settings.
            episode_limit: Runner horizon, accepted for the common explorer interface.
            logger (Logger): Experiment logger, retained for the explorer construction interface.

        Returns:
            None: Allocates the networks and optimizers required by the selected mode.

        Raises:
            AssertionError: The learner or EOI options are incompatible.
        """
        validate_eoi_config(args)
        self.mode: str = args.eoi_mode
        self.episode_ratio = args.eoi_exploration_episode_prob
        self.explore_ratio = args.eoi_action_override_prob
        self.n_agents = groups["agents"]
        self.device = args.device
        obs_shape = scheme["obs"]["vshape"]
        image_shape = obs_shape if isinstance(obs_shape, tuple) else None
        n_features = int(np.prod(obs_shape))
        self.eoi_net = to_cuda(
            eoiIdentityNetwork(n_features, self.n_agents, image_shape, args), self.device
        )
        self.ivf: Optional[eoiIntrinsicValueNetwork] = None
        self.ivf_tar: Optional[eoiIntrinsicValueNetwork] = None
        if self.mode == "exploration":
            self.ivf = to_cuda(
                eoiIntrinsicValueNetwork(
                    n_features + self.n_agents,
                    scheme["avail_actions"]["vshape"][0],
                    image_shape,
                    args,
                ),
                self.device,
            )
            self.ivf_tar = copy.deepcopy(self.ivf)
        for network in (self.eoi_net, self.ivf, self.ivf_tar):
            if network is None:
                continue
            for module in network.modules():
                if isinstance(module, TrainableImageEncoder):
                    to_cuda(module, args.device_cnn_modules)
        eoi_trainer = eoiTrainer(
            self.eoi_net,
            self.ivf,
            self.ivf_tar,
            self.n_agents,
            n_features,
            args.ivf_gamma,
            args.ivf_target_update_coef,
            args.ivf_lr,
            args.ivf_intrinsic_reward_coef,
            args.eoi_lr,
            args.eoi_entropy_coef,
            self.device,
            optimizer=args.aux_optimizer,
        )
        self.trainer = eoiBatchTrainer(eoi_trainer, self.n_agents, args.eoi_batch_size)
        self.ivf_flag = [False]

    def train(self, episode_sample: EpisodeBatch) -> None:
        """Fit the classifier and, for exploration, the IVF on valid transitions.

        Args:
            episode_sample (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.

        Returns:
            None: No value is returned.
        """
        self.trainer.train_batch(episode_sample)

    @torch.no_grad()
    def get_intrinsic_rewards(self, batch: EpisodeBatch) -> Tensor:
        """Recompute the EOI identity probabilities for one learner update.

        Section 3 of Jiang and Lu (2021) uses P(i | o_t^i). Only the local
        observation enters the classifier. The true identity selects an output
        column and must never be given to the classifier as an input feature.
        Score all rows after the classifier updates so they use the same weights.
        Replaying a transition therefore never reuses a stale intrinsic reward.

        Args:
            batch: Sampled episodes with the final observation retained.

        Returns:
            Detached probabilities [batch, transitions, agents] on the batch
            device. Padding and bootstrap-only slots contribute zero.
        """
        scores = batch["reward"].new_zeros(
            (batch.batch_size, batch.max_seq_length - 1, self.n_agents)
        )
        for episodes, times, agents, current in self.trainer.observation_batches(batch):
            features = current.to(device=self.device, dtype=torch.float32)
            probabilities = self.eoi_net(features)
            selected = probabilities.gather(1, agents.to(self.device).unsqueeze(1))
            scores[episodes, times, agents] = selected.squeeze(1).to(scores)
        return scores

    def build_obs(self, obs: Union[List[ndarray], ndarray]) -> Tensor:
        """Append agent identities without changing the environment's observation arrays.

        Args:
            obs (Union[List[ndarray], ndarray]): Agent observations, either vectors or
                channel-first image arrays, in environment agent order.

        Returns:
            Tensor: Flattened observations and one-hot identities with shape
                ``(n_agents, observation_size + n_agents)`` on the learner device.
                Image networks restore their spatial dimensions before convolution.
        """
        observations = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        observations = observations.reshape(self.n_agents, -1)
        identities = torch.eye(self.n_agents, device=self.device)
        return torch.cat((observations, identities), dim=-1)

    def select_actions(
        self,
        actions: Tensor,
        t: int,
        test_mode: bool,
        data: Dict[str, Any],
        overrides: Optional[Tensor] = None,
    ) -> Tensor:
        """Optionally replace one agent's action with its greedy intrinsic-value action.

        Shaping and evaluation leave policy actions untouched and consume no
        explorer randomness. In exploration mode an episode flag and a per-step
        draw gate a greedy, legal IVF action for one uniformly sampled agent.

        Args:
            actions (Tensor): Joint or per-agent actions aligned with the sampled episode and
                time axes.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration.
            data (Dict[str, Any]): Runner transition fields, including per-environment
                observations and available actions. Parallel batches include worker_ids
                mapping compact rows to persistent rollout slots.
            overrides: Optional zeroed Boolean tensor shaped (active workers, agents).
                Mark forced actions even when the actor selected the same action.

        Returns:
            Tensor: Optionally replace one agent's action with its greedy intrinsic-value
                action.
        """

        if self.ivf is None or test_mode:
            return actions
        workers = data.get("worker_ids", range(len(data["obs"])))
        for batch_idx, worker in enumerate(workers):
            if t == 0:
                while len(self.ivf_flag) <= worker:
                    self.ivf_flag.append(False)
                self.ivf_flag[worker] = np.random.rand() < self.episode_ratio

            if not self.ivf_flag[worker] or np.random.rand() >= self.explore_ratio:
                continue

            obs = self.build_obs(data["obs"][batch_idx])
            j = np.random.randint(self.n_agents)
            legal = torch.as_tensor(
                data["avail_actions"][batch_idx][j],
                device=self.device,
                dtype=torch.bool,
            )
            with torch.no_grad():
                q = self.ivf(obs)[j].masked_fill(~legal, -torch.inf)
                actions[batch_idx][j] = q.argmax()
            if overrides is not None:
                overrides[batch_idx, j] = True

        return actions

    def save_models(self, path: str) -> None:
        """Save classifier state and the exploration-only networks and optimizer.

        Args:
            path: Existing checkpoint directory shared with the learner.

        Returns:
            None: Writes two files for shaping or five for exploration.
        """
        trainer = self.trainer.eoi_trainer
        torch.save(self.eoi_net.state_dict(), f"{path}/eoi_net.th")
        torch.save(trainer.optimizer_eoi.state_dict(), f"{path}/eoi_optimizer.th")
        if self.ivf is not None:
            torch.save(self.ivf.state_dict(), f"{path}/ivf.th")
            torch.save(self.ivf_tar.state_dict(), f"{path}/ivf_tar.th")
            torch.save(trainer.optimizer_ivf.state_dict(), f"{path}/ivf_optimizer.th")

    def load_models(self, path: str) -> None:
        """Restore all networks and optimizers required by the configured EOI mode.

        Args:
            path: Source checkpoint directory.

        Returns:
            None: Restores the existing objects, including the delayed IVF if active.
            The classifier and IVF retain their separate configured rates.

        Raises:
            FileNotFoundError: A file required by this mode is absent.
            ValueError: A shaping run would discard an exploration checkpoint's IVF.
            RuntimeError: Saved model parameters do not match the live network.
        """
        if self.ivf is None and (Path(path) / "ivf.th").is_file():
            raise ValueError("This checkpoint requires eoi_mode='exploration'")
        trainer = self.trainer.eoi_trainer
        load_states(
            path,
            {"eoi_net.th": self.eoi_net, "eoi_optimizer.th": trainer.optimizer_eoi},
        )
        if self.ivf is not None:
            load_states(
                path,
                {
                    "ivf.th": self.ivf,
                    "ivf_tar.th": self.ivf_tar,
                    "ivf_optimizer.th": trainer.optimizer_ivf,
                },
            )


class eoiIdentityNetwork(nn.Module):
    """Observation classifier estimating the probability of each agent identity.

    Args:
        obs_len (int): Flattened observation width without the agent identity.
        n_agent (int): Number of output agent identities.
        image_shape (Optional[Tuple[int, int, int]]): Pixel dimensions, or ``None`` for vectors.
        args (Optional[SimpleNamespace]): CNN widths/devices; required for image inputs.
    """

    def __init__(
        self,
        obs_len: int,
        n_agent: int,
        image_shape: Optional[Tuple[int, int, int]] = None,
        args: Optional[SimpleNamespace] = None,
    ) -> None:
        """Construct a vector head with an optional trainable image encoder.

        Args:
            obs_len (int): Flattened observation width without the agent identity.
            n_agent (int): Number of output agent identities.
            image_shape (Optional[Tuple[int, int, int]]): Pixel dimensions, or ``None`` for vectors.
            args (Optional[SimpleNamespace]): CNN widths/devices; required for image inputs.

        Returns:
            None: Initializes the network, including its CNN in image mode.
        """
        super().__init__()
        self.image_shape = image_shape
        if image_shape is not None:
            self.pixel_width = int(np.prod(image_shape))
            self.cnn = TrainableImageEncoder((image_shape, 0), args)
            obs_len += args.cnn_features_dim - self.pixel_width
        self.fc1 = nn.Linear(obs_len, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, n_agent)

    def forward(self, x: Tensor) -> Tensor:
        """Return agent-identity probabilities for observation features.

        Args:
            x: Float rows of flattened local observations on the learner device.

        Returns:
            Normalized identity probabilities [rows, agents].
        """
        if self.image_shape is not None:
            pixels = x[:, : self.pixel_width].reshape(-1, *self.image_shape)
            features = self.cnn(pixels)
            x = torch.cat((features, x[:, self.pixel_width :]), dim=-1)
        y = F.relu(self.fc1(x))
        y = F.relu(self.fc2(y))
        y = F.softmax(self.fc3(y), dim=1)
        return y


class eoiIntrinsicValueNetwork(nn.Module):
    """Intrinsic action-value network conditioned on observation and agent identity.

    Args:
        obs_len (int): Flattened input width, including any appended agent identity.
        n_action (int): Number of output action values.
        image_shape (Optional[Tuple[int, int, int]]): Pixel dimensions, or ``None`` for vectors.
        args (Optional[SimpleNamespace]): CNN widths/devices; required for image inputs.
    """

    def __init__(
        self,
        obs_len: int,
        n_action: int,
        image_shape: Optional[Tuple[int, int, int]] = None,
        args: Optional[SimpleNamespace] = None,
    ) -> None:
        """Construct a vector head with an optional trainable image encoder.

        Args:
            obs_len (int): Flattened input width, including any appended agent identity.
            n_action (int): Number of output action values.
            image_shape (Optional[Tuple[int, int, int]]): Pixel dimensions, or ``None`` for vectors.
            args (Optional[SimpleNamespace]): CNN widths/devices; required for image inputs.

        Returns:
            None: Initializes the network, including its CNN in image mode.
        """
        super().__init__()
        self.image_shape = image_shape
        if image_shape is not None:
            self.pixel_width = int(np.prod(image_shape))
            self.cnn = TrainableImageEncoder((image_shape, 0), args)
            obs_len += args.cnn_features_dim - self.pixel_width
        self.fc1 = nn.Linear(obs_len, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, n_action)

    def forward(self, x: Tensor) -> Tensor:
        """Return intrinsic action values for observation-and-identity features.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.

        Returns:
            Tensor: Predicted features, intrinsic values/rewards, or latent samples with the
                sample axes retained; the final axis follows the corresponding model output.
        """
        if self.image_shape is not None:
            pixels = x[:, : self.pixel_width].reshape(-1, *self.image_shape)
            features = self.cnn(pixels)
            x = torch.cat((features, x[:, self.pixel_width :]), dim=-1)
        y = F.relu(self.fc1(x))
        y = F.relu(self.fc2(y))
        y = self.fc3(y)
        return y


class eoiTrainer(object):
    """Optimize identity prediction and optional intrinsic action values.

    Args:
        eoi_net: Classifier shared with the learner's reward calculation.
        ivf: Online intrinsic action values, present only for exploration.
        ivf_tar: Delayed copy of the IVF, or None for shaping.
        n_agent: Number of possible identities.
        n_feature: Local observation width without the identity label.
        ivf_gamma: Discount on the next intrinsic value.
        ivf_tau: Online weight in the target update.
        ivf_lr: IVF optimizer learning rate.
        ivf_alpha_intrinsic_r: Multiplier inside the IVF target.
        eoi_lr: Identity classifier learning rate.
        eoi_b2_reg: Identity distribution entropy penalty.
        device: Learner device for features, labels and targets.
        optimizer: Registry key shared by the independent classifier and IVF fits.
    """

    def __init__(
        self,
        eoi_net: Module,
        ivf: Optional[Module],
        ivf_tar: Optional[Module],
        n_agent: int,
        n_feature: int,
        ivf_gamma: float,
        ivf_tau: float,
        ivf_lr: float,
        ivf_alpha_intrinsic_r: float,
        eoi_lr: float,
        eoi_b2_reg: float,
        device: Union[str, device],
        optimizer: str = "adam",
    ) -> None:
        """Create an optimizer for each trainable network.

        Args:
            eoi_net: Classifier predicting identity given only local features.
            ivf: Online network for exploration, or None.
            ivf_tar: Target network for exploration, or None.
            n_agent: Number of agents.
            n_feature: Width of flattened observation features.
            ivf_gamma: Discount for continuing transitions.
            ivf_tau: Online fraction of the updated target.
            ivf_lr: Intrinsic action-value learning rate.
            ivf_alpha_intrinsic_r: Scale for the IVF's classification reward.
            eoi_lr: Classifier learning rate.
            eoi_b2_reg: Classifier entropy penalty.
            device: Device for learner-side tensors.
            optimizer: Registry key for the auxiliary networks.

        Returns:
            None: The delayed network never receives an optimizer.
        """

        # Parameters
        self.gamma = ivf_gamma
        self.tau = ivf_tau
        self.alpha_intrinsic_r = ivf_alpha_intrinsic_r
        self.b2_reg = eoi_b2_reg

        # Networks
        self.eoi_net = eoi_net
        self.ivf = ivf
        self.ivf_tar = ivf_tar

        # Optimizers
        self.optimizer_eoi = build_optimizer(
            optimizer,
            self.eoi_net.parameters(),
            OptimizerSettings(lr=eoi_lr),
        )
        self.optimizer_ivf = None
        if ivf is not None:
            self.optimizer_ivf = build_optimizer(
                optimizer,
                ivf.parameters(),
                OptimizerSettings(lr=ivf_lr),
            )

        # Specifications
        self.n_agent = n_agent
        self.n_feature = n_feature
        self.device = device

    def train_identity(self, features: Tensor, identities: Tensor) -> None:
        """Fit P(i | o) with cross-entropy and the existing entropy penalty.

        Args:
            features: Flattened local observations [rows, features].
            identities: One-hot labels [rows, agents] separate from the features.

        Returns:
            None: Updates the classifier once. Both means include the class axis
            to preserve the original gradient scale in exploration mode.
        """
        x = features.detach().to(device=self.device, dtype=torch.float32)
        y = identities.to(device=self.device, dtype=torch.float32)
        p = self.eoi_net(x)
        log_p = torch.log(p + 1e-8)
        loss = -(y * log_p).mean() - self.b2_reg * (p * log_p).mean()
        self.optimizer_eoi.zero_grad()
        loss.backward()
        self.optimizer_eoi.step()

    def train(
        self,
        obs: Tensor,
        obs_next: Tensor,
        actions: Tensor,
        episode_end: Tensor,
        next_available: Tensor,
    ) -> None:
        r"""Update identity classification and intrinsic TD prediction on one transition minibatch.

        Classifier probabilities supply intrinsic rewards; episode_end disables bootstrapping
        and the intrinsic target network is softly updated afterward.

        .. math::

            L_{id}=-\operatorname{mean}(y\log(p+10^{-8}))-c\operatorname{mean}(p\log(p+10^{-8}))

        p is the predicted agent-identity distribution, y is the one-hot identity target, and c
        is b2_reg. The means include the identity axis. A separate mean-squared Bellman error
        trains the intrinsic-value network.

        Args:
            obs: Detached current features and one-hot identities, shaped (rows, features).
            obs_next: Successor features and identities in the same row order.
            actions: Executed indices shaped (rows, 1).
            episode_end: True terminal flags shaped (rows, 1).
            next_available: Legal successor actions per sampled agent, in row order.
                A true terminal can have no legal action. A time limit can bootstrap.

        Returns:
            None: Updates the classifier and IVF and interpolates the target network.

        Raises:
            RuntimeError: Called without the networks required for exploration.
        """
        if self.ivf is None or self.ivf_tar is None or self.optimizer_ivf is None:
            raise RuntimeError("Intrinsic value updates require eoi_mode='exploration'")

        # Keep GPU replay on-device. CPU replay needs only one transfer per field.
        obs = obs.to(device=self.device, dtype=torch.float32)
        obs_next = obs_next.to(device=self.device, dtype=torch.float32)
        actions = actions.to(device=self.device, dtype=torch.long)
        episode_end = episode_end.to(device=self.device, dtype=torch.bool)

        # The released exploration variant fits identities on successor observations.
        # Keep its update order so the IVF receives the newly fitted probabilities.
        self.train_identity(obs_next[:, : self.n_feature], obs_next[:, self.n_feature :])

        ## IVF net optimisation
        agent_ids = (
            obs[:, self.n_feature : self.n_feature + self.n_agent]
            .argmax(axis=1, keepdim=True)
            .long()
        )
        # Get intrinsic Q-values for obs
        q_intrinsic = self.ivf(obs)
        tar_q_intrinsic = q_intrinsic.clone().detach()
        # Get max intrinsic Q-values for next obs
        with torch.no_grad():
            intrinsic_r = self.eoi_net(obs[:, : self.n_feature]).gather(1, agent_ids)
            legal = torch.as_tensor(next_available, device=self.device, dtype=torch.bool)
            next_values = self.ivf_tar(obs_next).masked_fill(~legal, -torch.inf)
            bootstrap = next_values.amax(dim=1, keepdim=True)
            bootstrap.masked_fill_(episode_end.bool() | ~legal.any(dim=1, keepdim=True), 0.0)
            next_q_intrinsic = self.alpha_intrinsic_r * intrinsic_r + self.gamma * bootstrap
        # Replace only the executed action target in each (M, A) row. Other
        # actions retain detached current predictions and have zero residual;
        # the detached bootstrap also separates IVF learning from the classifier.
        tar_q_intrinsic.scatter_(dim=-1, index=actions, src=next_q_intrinsic.detach())
        # IVF loss
        ivf_loss = (q_intrinsic - tar_q_intrinsic).pow(2).mean()
        self.optimizer_ivf.zero_grad()
        ivf_loss.backward()
        self.optimizer_ivf.step()

        # Update target IVF net
        soft_update(self.ivf_tar.parameters(), self.ivf.parameters(), self.tau)


class eoiBatchTrainer(object):
    """Gather valid agent observations without materializing entire image rollouts.

    Args:
        eoi_trainer: Classifier and optional intrinsic-value trainer.
        n_agent: Number of agents in each transition.
        eoi_batch_size: Maximum number of agent observations per classifier call.
    """

    def __init__(self, eoi_trainer: eoiTrainer, n_agent: int, eoi_batch_size: int) -> None:
        """Store the shared trainer and observation batching dimensions.

        Args:
            eoi_trainer: Optimizers and models for the selected mode.
            n_agent: Number of identity labels.
            eoi_batch_size: Positive batch limit in agent transitions.

        Returns:
            None: No rollout or device-specific storage is retained.
        """
        self.eoi_batch_size = eoi_batch_size
        self.n_agent = n_agent
        self.eoi_trainer = eoi_trainer

    def observation_batches(
        self,
        batch: EpisodeBatch,
    ) -> Iterator[Tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Yield the same valid current observations for classification and scoring.

        Args:
            batch: Sampled episodes on the replay or learner device.

        Yields:
            Episode, time and agent indices [rows] followed by detached observation
            features [rows, features] on the batch device. Each real transition,
            including a terminal one, contributes one row per agent. A filled final
            observation has no outgoing transition and is excluded.
        """
        valid = transition_mask(batch).expand(-1, -1, self.n_agent)
        # Gather one minibatch at a time. Reshaping sliced image sequences first
        # would copy the padded rollout before selecting the valid frames.
        indices = valid.nonzero(as_tuple=False)
        for start in range(0, len(indices), self.eoi_batch_size):
            rows = indices[start : start + self.eoi_batch_size]
            episodes, times, agents = rows.unbind(dim=1)
            current = batch["obs"][episodes, times, agents]
            if current.ndim == 4:
                current = restore_image_border(current, batch.scheme["obs"]["vshape"][-2:])
            yield episodes, times, agents, current.detach().flatten(start_dim=1)

    def train_batch(self, episode_sample: EpisodeBatch) -> None:
        """Fit the classifier and optionally learn the executed action's intrinsic value.

        Args:
            episode_sample: Collected or replayed episodes including bootstrap observations.

        Returns:
            None: Updates all valid minibatches, including a partial final one.
        """
        for episodes, times, agents, current in self.observation_batches(episode_sample):
            ids = F.one_hot(agents, self.n_agent).float()
            if self.eoi_trainer.ivf is None:
                # Shaping scores o_t, so train the classifier on those same observations.
                self.eoi_trainer.train_identity(current, ids)
                continue

            following = episode_sample["obs"][episodes, times + 1, agents]
            if following.ndim == 4:
                size = episode_sample.scheme["obs"]["vshape"][-2:]
                following = restore_image_border(following, size)
            # The IVF conditions on identity. Its classifier sees only image/vector features.
            self.eoi_trainer.train(
                torch.cat((current, ids), dim=-1),
                torch.cat((following.detach().flatten(start_dim=1), ids), dim=-1),
                episode_sample["actions"][episodes, times, agents],
                episode_sample["terminated"][episodes, times],
                episode_sample["avail_actions"][episodes, times + 1, agents],
            )
