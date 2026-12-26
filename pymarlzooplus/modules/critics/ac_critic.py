from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import validate_critic_observations

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class acCritic(nn.Module):
    """Shared local value network using observations and agent identities.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        Shared local value network using observations and agent identities.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Local observations were requested a second time.
        """
        super(acCritic, self).__init__()
        validate_critic_observations(args)

        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.obs_dim = None
        self.is_image = False
        self.cnn_features_dim = args.cnn_features_dim

        input_shape = self._get_input_shape(scheme)
        self.output_type = "v"
        if isinstance(input_shape, tuple):  # Image input
            self.obs_dim = self.cnn_features_dim
            self.obs_dim += input_shape[1]
        else:  # Vector input
            self.obs_dim = input_shape

        if self.is_image is True:
            self.cnn = TrainableImageEncoder([input_shape[0][1:]], args)

        # Set up network layers
        self.fc1 = nn.Linear(self.obs_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc3 = nn.Linear(args.hidden_dim, 1)

    def forward(self, batch: EpisodeBatch, t: Optional[int] = None) -> Tensor:
        """Return per-agent scalar value estimates for one timestep or the full episode batch.

        A supplied t retains a singleton time dimension; t=None evaluates all stored timesteps,
        including the final bootstrap slot.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
        """
        inputs, bs, max_t = self._build_inputs(batch, t=t)

        if self.is_image is True:
            ## Observations
            channels = inputs[0].shape[3]
            height = inputs[0].shape[4]
            width = inputs[0].shape[5]
            # Reshape the observations
            # from [batch size, max steps, n_agents, channels, height, width]
            # to [batch size x max steps x n_agents, channels, height, width]
            inputs[0] = inputs[0].reshape(-1, channels, height, width)
            # CNN
            # from [batch size x max steps x n_agents, channels, height, width]
            # to [batch size x max steps x n_agents, cnn features dim]
            inputs[0] = self.cnn(inputs[0])
            # Reshape the encoded observations
            # from [batch size x max steps x n_agents, cnn features dim]
            # to [batch size, max steps, n_agents, cnn features dim]
            inputs[0] = inputs[0].view(bs, max_t, self.n_agents, self.cnn_features_dim)
            # Concatenate agent ids
            inputs = th.cat(inputs, dim=-1)

        # Linear layers transform only the final feature axis. Retain the
        # episode/time/agent layout (B, T, N, F) and emit values (B, T, N, 1).
        x = F.relu(self.fc1(inputs))
        x = F.relu(self.fc2(x))
        q = self.fc3(x)
        return q

    def _build_inputs(
        self, batch: EpisodeBatch, t: Optional[int] = None
    ) -> Tuple[Union[Tensor, List[Tensor]], int, int]:
        """Assemble local observations for one timestep or the full episode.

        Keep batch and time axes and return (inputs, batch_size, selected_timesteps). Image
        features remain separate until the forward pass encodes them.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tuple[Union[Tensor, List[Tensor]], int, int]: Critic input features, batch size, and
                number of selected time positions. Image inputs remain separate from appended
                scalar features until encoding.
        """
        bs = batch.batch_size
        max_t = batch.max_seq_length if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)

        # observations, agent ids
        inputs = [
            batch["obs"][:, ts],
            th.eye(self.n_agents, device=batch.device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(bs, max_t, -1, -1),
        ]

        if self.is_image is False:
            inputs = th.cat(inputs, dim=-1)

        return inputs, bs, max_t

    def _get_input_shape(self, scheme: Dict[str, Dict[str, Any]]) -> Union[int, Tuple[Any, ...]]:
        """Derive network input dimensions from the batch scheme and enabled auxiliary features.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            Union[int, Tuple[Any, ...]]: Flat critic feature width, or image shapes and
                auxiliary-feature widths for the image-capable path.
        """
        # observations
        input_shape = scheme["obs"]["vshape"]
        if isinstance(input_shape, int):  # Vector input
            # agent id
            input_shape += self.n_agents
        elif isinstance(input_shape, tuple):  # Image input
            self.is_image = True
            # observations
            input_shape = [(self.n_agents, *input_shape), 0]
            # agent id
            input_shape[1] += self.n_agents
            input_shape = tuple(input_shape)

        return input_shape
