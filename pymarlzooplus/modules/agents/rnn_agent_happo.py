# code adapted from https://github.com/wendelinboehmer/dcg
# and https://github.com/morning9393/HAPPO-HATRPO/tree/master


from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, Union

import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageEncoder,
    encode_image_inputs,
)
from pymarlzooplus.utils.runtime.config_utils import validate_happo_input, validate_happo_networks
from pymarlzooplus.utils.torch_utils import init, init_gru, masked_gru

if TYPE_CHECKING:
    from torch import Tensor


class happoRnnAgent(nn.Module):
    """HAPPO policy network with optional observation normalization and masked GRU recurrence.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        HAPPO policy network with optional observation normalization and masked GRU recurrence.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Inconsistent network settings or a normalized scalar input.
        """
        super(happoRnnAgent, self).__init__()
        validate_happo_networks(args)
        self.args = args
        self.algo_name = args.name
        self.use_rnn = args.use_rnn
        self.use_orthogonal_init_rnn = args.use_orthogonal_init_rnn
        self.use_feature_normalization = args.use_feature_normalization

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        if self.is_image is False and self.use_feature_normalization is True:
            # The controller has already appended any one-hot agent ID to
            # this vector. Image inputs bypass this LayerNorm altogether.
            validate_happo_input(input_shape, critic=False)
            self.feature_norm = nn.LayerNorm(input_shape)

        weight_init = (
            nn.init.orthogonal_ if self.use_orthogonal_init_rnn else nn.init.xavier_uniform_
        )
        initialize = partial(init, weight_init=weight_init, gain=nn.init.calculate_gain("relu"))

        # MLP layers
        self.fc1 = nn.Sequential(
            initialize(nn.Linear(input_shape, args.hidden_dim)),
            nn.ReLU(),
            nn.LayerNorm(args.hidden_dim),
        )
        if self.is_image is False:
            self.fc2 = nn.Sequential(
                initialize(nn.Linear(args.hidden_dim, args.hidden_dim)),
                nn.ReLU(),
                nn.LayerNorm(args.hidden_dim),
            )

        # PKU-MARL/TRPO-PPO-in-MARL's Actor passes the base features directly
        # to its action head when recurrence is disabled. For vectors, the
        # input projection and one hidden block above implement layer_N=1.
        # Substituting a Linear for the GRU would add a third transformation
        # only to the actor. The same optional GRU follows our image encoder.
        if self.use_rnn:
            self.rnn = nn.GRU(args.hidden_dim, args.hidden_dim, num_layers=1)
            init_gru(self.rnn, weight_init)
            self.after_rnn_norm = nn.LayerNorm(args.hidden_dim)

        # Initialize the action projection once, after all recurrent parameters.
        # Constructing it inside the GRU loop discarded three projections and
        # changed the random draws used by the remaining agents. Preserve the
        # existing checkpoint names for the vector and image architectures.
        head = init(
            nn.Linear(args.hidden_dim, args.n_actions),
            weight_init=weight_init,
            gain=0.01,
        )
        if self.is_image:
            self.fc2 = head
        else:
            self.fc3 = head

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero initial recurrent state on the model device. Controllers expand its
                leading axis to the rollout batch and agent count.
        """
        return self.fc1[0].weight.new_zeros((1, self.args.hidden_dim))

    def forward(
        self,
        inputs: Union[Tensor, Sequence[Any]],
        hidden_states: Optional[Tensor],
        masks: Optional[Tensor] = None,
        boundaries: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return action logits and the next recurrent state for a step or training sequence.

        Masks reset hidden state at episode boundaries. Sequence evaluation groups uninterrupted
        segments so each GRU call can process several timesteps without leaking history across a
        reset.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            hidden_states: Initial state of shape (batch, 1, hidden_dim) for a
                recurrent step or chunk. Feed-forward calls may pass None.
            masks (Optional[Tensor]): Validity or recurrent-boundary indicators. Zero entries
                suppress padded transitions or reset the corresponding hidden state. Defaults to
                ``None``.
            boundaries: Shared GRU segment endpoints for the supplied masks.
                Standalone sequence calls can derive them from the masks.

        Returns:
            Logits with a final n_actions axis and the GRU state. Feed-forward
            calls return the hidden_dim features in the second slot for the
            controller interface. They never consume a previous step's features.
        """

        if self.is_image:
            inputs = encode_image_inputs(self.cnn, inputs)

        if self.is_image is False and self.use_feature_normalization is True:
            inputs = self.feature_norm(inputs)

        if self.is_image is False:
            x = self.fc2(self.fc1(inputs))
        else:
            x = F.relu(self.fc1(inputs))

        if self.use_rnn is True:
            # hidden_state shape: [batch_size, n_agents, hidden_dim]
            assert (
                hidden_states is not None
                and len(hidden_states.shape) == 3
                and hidden_states.shape[1] == 1
                and hidden_states.shape[2] == self.args.hidden_dim
            ), "'hidden_states.shape': {hidden_states.shape}"

            initial_x_shape = x.shape
            if len(initial_x_shape) == 3:
                # shape: [batch_size, timesteps, hidden_dim]
                batch_size = x.shape[0]
                epi_len = x.shape[1]
                # shape: [timesteps, batch_size, hidden_dim] --> [timesteps*batch_size, hidden_dim]
                x = x.transpose(0, 1).reshape(batch_size * epi_len, -1)
                assert (
                    len(masks.shape) == 3
                    and masks.shape[0] == batch_size
                    and masks.shape[1] == epi_len
                    and masks.shape[2] == 1
                ), f"'masks.shape': {masks.shape}"
                # shape: [timesteps, batch_size, hidden_dim] --> [timesteps*batch_size, hidden_dim]
                masks = masks.transpose(0, 1).reshape(batch_size * epi_len, 1)

            if len(initial_x_shape) == 2 and x.size(0) == hidden_states.size(0):
                x, h = self.rnn(
                    x.unsqueeze(0),
                    (hidden_states * masks.repeat(1, 1).unsqueeze(-1)).transpose(0, 1).contiguous(),
                )
                x = x.squeeze(0)
                h = h.transpose(0, 1)
            else:  # Preserve the sequence axis even for a single training step.
                sequences = hidden_states.size(0)
                x, h = masked_gru(
                    self.rnn,
                    x.view(-1, sequences, x.size(1)),
                    hidden_states,
                    masks.view(-1, sequences),
                    boundaries,
                )
                if len(initial_x_shape) == 3:
                    x = x.transpose(0, 1)
                elif len(initial_x_shape) == 2:
                    x = x.reshape(-1, x.size(-1))
                else:
                    raise ValueError(f"'initial_x_shape': {initial_x_shape}")

            x = self.after_rnn_norm(x)
        else:
            h = x.clone()
        if self.is_image is False:
            q = self.fc3(x)
        else:
            q = self.fc2(x)

        return q, h
