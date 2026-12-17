from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pymarlzooplus.components.buffers.regular_buffer import transition_mask
from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder, restore_image_border
from pymarlzooplus.utils.torch_utils import soft_update, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device
    from torch.nn import Module

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.utils.logger_utils import Logger


class eoiExplorer(object):
    """Emergence-of-individuality explorer combining identity classification and intrinsic action
    values.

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
        """Construct the identity classifier and intrinsic value networks for EOI.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Replay schema containing observation/action shapes.
            groups (Dict[str, int]): Number of agents in the ``agents`` group.
            args (SimpleNamespace): Exploration probabilities, learning rates, and CNN settings.
            episode_limit (int): Maximum episode length used by the vector minibatch storage.
            logger (Logger): Experiment logger, retained for the explorer construction interface.

        Returns:
            None: Initializes trainable networks, their synchronized target, and minibatch trainer.
        """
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
        self.ivf = to_cuda(
            eoiIntrinsicValueNetwork(
                n_features + self.n_agents, scheme["avail_actions"]["vshape"][0], image_shape, args
            ),
            self.device,
        )
        self.ivf_tar = copy.deepcopy(self.ivf)
        for network in (self.eoi_net, self.ivf, self.ivf_tar):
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
        )
        self.trainer = eoiBatchTrainer(
            eoi_trainer,
            self.n_agents,
            obs_shape,
            episode_limit,
            args.batch_size,
            args.eoi_batch_size,
        )
        self.ivf_flag = [False]

    def train(self, episode_sample: EpisodeBatch) -> None:
        """Convert a replay episode sample into batches for identity and intrinsic-value updates.

        Args:
            episode_sample (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.

        Returns:
            None: No value is returned.
        """
        self.trainer.train_batch(episode_sample)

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
        self, actions: Tensor, t: int, test_mode: bool, data: Dict[str, Any]
    ) -> Tensor:
        """Optionally replace one agent's action with its greedy intrinsic-value action.

        An episode-level flag and per-step probability gate exploration during training only.
        Availability masks exclude invalid replacements; actions are updated in place and
        returned.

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

        Returns:
            Tensor: Optionally replace one agent's action with its greedy intrinsic-value
                action.
        """

        workers = data.get("worker_ids", range(len(data["obs"])))
        for batch_idx, worker in enumerate(workers):
            if t == 0:
                while len(self.ivf_flag) <= worker:
                    self.ivf_flag.append(False)
                self.ivf_flag[worker] = np.random.rand() < self.episode_ratio

            if not test_mode and self.ivf_flag[worker]:
                if np.random.rand() < self.explore_ratio:
                    obs = data["obs"][batch_idx]

                    # tuple to list
                    if isinstance(obs, tuple):
                        obs = list(obs)

                    obs = self.build_obs(obs)
                    q_p = self.ivf(obs).detach().cpu().numpy()

                    # Change random actions based on Q-values from IVF net
                    j = np.random.randint(self.n_agents)
                    actions[batch_idx][j] = np.argmax(
                        q_p[j] - 9e15 * (1 - np.array(data["avail_actions"][batch_idx][j]))
                    )

        return actions

    def save_models(self, path: str) -> None:
        """Persist the explorer's model state and any associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        torch.save(self.eoi_net.state_dict(), f"{path}/eoi_net.th")
        torch.save(self.ivf.state_dict(), f"{path}/ivf.th")
        torch.save(self.ivf_tar.state_dict(), f"{path}/ivf_tar.th")
        torch.save(self.trainer.eoi_trainer.optimizer_eoi.state_dict(), f"{path}/eoi_optimizer.th")
        torch.save(self.trainer.eoi_trainer.optimizer_ivf.state_dict(), f"{path}/ivf_optimizer.th")

    def load_models(self, path: str) -> None:
        """Restore the explorer's saved model state and associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.eoi_net.load_state_dict(
            torch.load(f"{path}/eoi_net.th", map_location=lambda storage, loc: storage)
        )
        self.ivf.load_state_dict(
            torch.load(f"{path}/ivf.th", map_location=lambda storage, loc: storage)
        )
        self.ivf_tar.load_state_dict(
            torch.load(f"{path}/ivf_tar.th", map_location=lambda storage, loc: storage)
        )
        self.trainer.eoi_trainer.optimizer_eoi.load_state_dict(
            torch.load(f"{path}/eoi_optimizer.th", map_location=lambda storage, loc: storage)
        )
        self.trainer.eoi_trainer.optimizer_ivf.load_state_dict(
            torch.load(f"{path}/ivf_optimizer.th", map_location=lambda storage, loc: storage)
        )


class eoiIdentityNetwork(nn.Module):
    """Observation classifier estimating the probability of each agent identity.

    Args:
        obs_len (int): Flattened input width, including any appended agent identity.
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
            obs_len (int): Flattened input width, including any appended agent identity.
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
    """Optimizer for the EOI identity classifier and intrinsic value network.

    Args:
        eoi_net (Module): Neural-network module participating in the operation; target
            modules provide detached learning targets where used.
        ivf (Module): Neural-network module participating in the operation; target modules
            provide detached learning targets where used.
        ivf_tar (Module): Neural-network module participating in the operation; target
            modules provide detached learning targets where used.
        n_agent (int): Number of agents represented by the joint input or environment.
        n_feature (int): Number of scalar features in one agent observation.
        ivf_gamma (float): Discount factor multiplying rewards or bootstrap values one
            transition into the future.
        ivf_tau (float): Interpolation coefficient for target updates or sampling
            temperature, according to the containing method.
        ivf_lr (float): Optimizer learning rate for the corresponding model parameters.
        ivf_alpha_intrinsic_r (float): Coefficient weighting the EOI intrinsic reward in
            intrinsic-value targets.
        eoi_lr (float): Optimizer learning rate for the corresponding model parameters.
        eoi_b2_reg (float): Coefficient of the EOI classifier regularization term.
        device (Union[str, device]): Device on which tensors or model parameters are stored,
            for example cpu or cuda:0.
    """

    def __init__(
        self,
        eoi_net: Module,
        ivf: Module,
        ivf_tar: Module,
        n_agent: int,
        n_feature: int,
        ivf_gamma: float,
        ivf_tau: float,
        ivf_lr: float,
        ivf_alpha_intrinsic_r: float,
        eoi_lr: float,
        eoi_b2_reg: float,
        device: Union[str, device],
    ) -> None:
        """Initialize the configured dimensions, networks, and component state.

        Optimizer for the EOI identity classifier and intrinsic value network.

        Args:
            eoi_net (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            ivf (Module): Neural-network module participating in the operation; target modules
                provide detached learning targets where used.
            ivf_tar (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            n_agent (int): Number of agents represented by the joint input or environment.
            n_feature (int): Number of scalar features in one agent observation.
            ivf_gamma (float): Discount factor multiplying rewards or bootstrap values one
                transition into the future.
            ivf_tau (float): Interpolation coefficient for target updates or sampling
                temperature, according to the containing method.
            ivf_lr (float): Optimizer learning rate for the corresponding model parameters.
            ivf_alpha_intrinsic_r (float): Coefficient weighting the EOI intrinsic reward in
                intrinsic-value targets.
            eoi_lr (float): Optimizer learning rate for the corresponding model parameters.
            eoi_b2_reg (float): Coefficient of the EOI classifier regularization term.
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0.

        Returns:
            None: Initializes the instance in place.
        """

        super(eoiTrainer, self).__init__()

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
        self.optimizer_eoi = optim.Adam(self.eoi_net.parameters(), lr=eoi_lr)
        self.optimizer_ivf = optim.Adam(self.ivf.parameters(), lr=ivf_lr)

        # Specifications
        self.n_agent = n_agent
        self.n_feature = n_feature
        self.device = device

    def train(
        self,
        obs: ndarray,
        obs_next: ndarray,
        actions: ndarray,
        episode_end: ndarray,
        next_available: ndarray,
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
            obs (ndarray): Sampled observations, action indices, or episode-end flags. The EOI
                trainer converts these arrays to tensors on its model device.
            obs_next (ndarray): Sampled observations, action indices, or episode-end flags. The
                EOI trainer converts these arrays to tensors on its model device.
            actions (ndarray): Sampled observations, action indices, or episode-end flags. The
                EOI trainer converts these arrays to tensors on its model device.
            episode_end (ndarray): Sampled observations, action indices, or episode-end flags.
                The EOI trainer converts these arrays to tensors on its model device.
            next_available: Legal successor actions per sampled agent, in row order.
                A true terminal can have no legal action. A time limit can bootstrap.

        Returns:
            None: No value is returned.
        """

        # numpy to tensor
        obs = to_cuda(torch.from_numpy(obs).to(torch.float32), self.device)
        obs_next = to_cuda(torch.from_numpy(obs_next).to(torch.float32), self.device)
        actions = to_cuda(torch.from_numpy(actions).to(torch.int32), self.device).long()
        episode_end = to_cuda(torch.from_numpy(episode_end).to(torch.float32), self.device)

        ## EOI net optimisation
        x = obs_next[:, 0 : self.n_feature]
        y = obs_next[:, self.n_feature : self.n_feature + self.n_agent]
        # Get classifier probabilities
        p = self.eoi_net(x)
        # Compute EOI losses
        # Predict agent identity from its observation: p and one-hot y are
        # (M, N). These means include the class axis, so both cross-entropy
        # and entropy regularization use a 1/N scale relative to a class sum.
        loss_ce_p_obs_onehot = -(y * (torch.log(p + 1e-8))).mean()
        loss_ce_p_obs_p_obs = -(p * (torch.log(p + 1e-8))).mean()
        # EOI total loss
        eoi_loss = loss_ce_p_obs_onehot + (self.b2_reg * loss_ce_p_obs_p_obs)
        self.optimizer_eoi.zero_grad()
        eoi_loss.backward()
        self.optimizer_eoi.step()

        ## IVF net optimisation
        agent_ids = (
            obs[:, self.n_feature : self.n_feature + self.n_agent]
            .argmax(axis=1, keepdim=True)
            .long()
        )
        intrinsic_r = self.eoi_net(obs[:, 0 : self.n_feature]).gather(dim=-1, index=agent_ids)
        # Get intrinsic Q-values for obs
        q_intrinsic = self.ivf(obs)
        tar_q_intrinsic = q_intrinsic.clone().detach()
        # Get max intrinsic Q-values for next obs
        with torch.no_grad():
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
    """Adapter converting episode batches into per-agent EOI training transitions.

    Args:
        eoi_trainer (eoiTrainer): Trainer owning the observation classifier and its
            optimization step.
        n_agent (int): Number of agents represented by the joint input or environment.
        n_feature (Union[int, Tuple[int, int, int]]): Number of scalar features in one agent observation.
        max_step (int): Maximum number of environment transitions before the episode is
            truncated.
        batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
            batch.
        eoi_batch_size (int): Number of transitions sampled for each EOI auxiliary update.
    """

    def __init__(
        self,
        eoi_trainer: eoiTrainer,
        n_agent: int,
        n_feature: Union[int, Tuple[int, int, int]],
        max_step: int,
        batch_size: int,
        eoi_batch_size: int,
    ) -> None:
        """Initialize the configured dimensions, networks, and component state.

        Adapter converting episode batches into per-agent EOI training transitions.

        Args:
            eoi_trainer (eoiTrainer): Trainer owning the observation classifier and its
                optimization step.
            n_agent (int): Number of agents represented by the joint input or environment.
            n_feature (Union[int, Tuple[int, int, int]]): Number of scalar features in one agent observation.
            max_step (int): Maximum number of environment transitions before the episode is
                truncated.
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.
            eoi_batch_size (int): Number of transitions sampled for each EOI auxiliary update.

        Returns:
            None: Initializes the instance in place.
        """
        super(eoiBatchTrainer, self).__init__()

        self.eoi_batch_size = eoi_batch_size
        self.n_agent = n_agent
        self.eoi_trainer = eoi_trainer

    def train_batch(self, episode_sample: EpisodeBatch) -> None:
        """Extract consecutive per-agent transitions, append identity features, and train all valid
        EOI transitions, including the final partial minibatch.

        Args:
            episode_sample (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.

        Returns:
            None: No value is returned.
        """
        observations = episode_sample["obs"]
        actions = episode_sample["actions"][:, :-1].reshape(-1, 1)
        ends = episode_sample["terminated"][:, :-1]
        mask = transition_mask(episode_sample)
        mask = mask.expand(-1, -1, self.n_agent).reshape(-1)
        indices = mask.nonzero(as_tuple=True)[0]
        ends = ends.expand(-1, -1, self.n_agent).reshape(-1, 1)
        for start in range(0, indices.numel(), self.eoi_batch_size):
            rows = indices[start : start + self.eoi_batch_size]
            # Index replay directly: reshaping the sliced pixel sequence would copy
            # both complete observation batches before selecting a small minibatch.
            agents = rows % self.n_agent
            times = (rows // self.n_agent) % (observations.shape[1] - 1)
            episodes = rows // (self.n_agent * (observations.shape[1] - 1))
            ids = torch.nn.functional.one_hot(rows % self.n_agent, self.n_agent).float()
            current = observations[episodes, times, agents]
            following = observations[episodes, times + 1, agents]
            if current.ndim == 4:
                # The identity predictor appends IDs after a full image.
                size = episode_sample.scheme["obs"]["vshape"][-2:]
                current = restore_image_border(current, size)
                following = restore_image_border(following, size)
            current = torch.cat((current.flatten(start_dim=1), ids), dim=-1)
            following = torch.cat((following.flatten(start_dim=1), ids), dim=-1)
            self.eoi_trainer.train(
                current.detach().cpu().numpy(),
                following.detach().cpu().numpy(),
                actions[rows].cpu().numpy(),
                ends[rows].cpu().numpy(),
                episode_sample["avail_actions"][episodes, times + 1, agents].cpu().numpy(),
            )
