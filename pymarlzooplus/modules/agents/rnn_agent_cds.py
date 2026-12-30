# code adapted from https://github.com/wendelinboehmer/dcg
# and https://github.com/lich14/CDS/blob/main/CDS_GRF/modules/agents/rnn_agent.py


from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageEncoder,
    encode_image_inputs,
)
from pymarlzooplus.utils.runtime.config_utils import validate_hidden_dim, validate_rnn_mode

if TYPE_CHECKING:
    from torch import Tensor


class cdsRnnAgent(nn.Module):
    """CDS recurrent agent combining a shared action-value head with agent-specific local heads.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        CDS recurrent agent combining a shared action-value head with agent-specific local
        heads.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Invalid recurrence setting or hidden width.
        """
        super(cdsRnnAgent, self).__init__()
        validate_rnn_mode(args.use_rnn, required=True)
        validate_hidden_dim(args.hidden_dim)
        self.args = args
        self.algo_name = args.name
        self.use_rnn: bool = args.use_rnn
        self.n_agents = args.n_agents

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        self.rnn = nn.GRU(
            input_size=args.hidden_dim,
            num_layers=1,
            hidden_size=args.hidden_dim,
            batch_first=True,
        )
        self.fc2 = nn.Linear(args.hidden_dim, args.n_actions)

        # Create an MLP module list to generate local Q values for each agent
        self.mlp = nn.ModuleList(
            [nn.Linear(args.hidden_dim, args.n_actions) for _ in range(self.n_agents)]
        )

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero initial recurrent state on the model device. Controllers expand its
                leading axis to the rollout batch and agent count.
        """
        # make hidden states on same device as model
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(
        self, inputs: Union[Tensor, Sequence[Any]], hidden_state: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Combine the shared Q head with the correct agent-specific residual head.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Rollout vectors ``(B*N, D)`` or
                sequences ``(B, N, T, D)``. Image mode supplies the corresponding
                ``(..., C, H, W)`` tensor and separate previous-action features.
            hidden_state (Tensor): Initial recurrent features with ``B*N*hidden_dim`` values.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Combined Q-values, recurrent features, and local
                Q residuals. Rollout values have shape ``(B*N, A)``; sequence values have
                shape ``(B, T, N, A)`` and recurrent features ``(B*N, T, hidden_dim)``.
        """
        if self.is_image:
            inputs = encode_image_inputs(self.cnn, inputs)
        sequence = inputs.ndim == 4
        if sequence:
            bs, n_agents, steps, width = inputs.shape
            if n_agents != self.n_agents:
                raise ValueError("CDS input agent count does not match the configured heads.")
        else:
            bs, steps, width = inputs.shape[0] // self.n_agents, 1, inputs.shape[-1]
        inputs = inputs.reshape(bs * self.n_agents, steps, width)
        hidden_state = hidden_state.reshape(
            1, bs * self.n_agents, self.args.hidden_dim
        ).contiguous()
        x = F.relu(self.fc1(inputs))
        recurrent, next_hidden = self.rnn(x, hidden_state)
        agent_features = recurrent.reshape(bs, self.n_agents, steps, self.args.hidden_dim)
        local_q = th.stack([head(agent_features[:, i]) for i, head in enumerate(self.mlp)], dim=1)
        shared_q = self.fc2(agent_features)
        q = shared_q + local_q
        if sequence:
            return q.permute(0, 2, 1, 3), recurrent, local_q.permute(0, 2, 1, 3)
        return (
            q.reshape(bs * self.n_agents, -1),
            next_hidden.squeeze(0),
            local_q.reshape(bs * self.n_agents, -1),
        )
