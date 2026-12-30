from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageEncoder,
    encode_state_conditioned_images,
)
from pymarlzooplus.utils.runtime.config_utils import validate_hidden_dim, validate_rnn_mode

if TYPE_CHECKING:
    from torch import Tensor


class icesCritic(nn.Module):
    """ICES value network preserving separate batch and agent axes around an optional recurrent
    core.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        ICES value network preserving separate batch and agent axes around an optional recurrent
        core.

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
        super(icesCritic, self).__init__()
        validate_rnn_mode(args.use_rnn)
        validate_hidden_dim(args.hidden_dim)
        self.args = args
        self.use_rnn: bool = args.use_rnn
        self.is_image = False
        if isinstance(input_shape, tuple):
            self.cnn = TrainableImageEncoder(input_shape, args)
            self.state_cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)
            input_shape = args.cnn_features_dim * (1 + args.state_shape[0]) + input_shape[1]
            self.is_image = True

        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        if self.use_rnn:
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, 1)

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero recurrent hidden state on the critic parameter device.
        """
        # make hidden states on same device as model
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(
        self, inputs: Union[Tensor, Sequence[Any]], hidden_state: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Return action values and next hidden states with explicit [batch, agents, features]
        axes.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.

        Returns:
            Tuple[Tensor, Tensor]: Action values and updated hidden states, each retaining batch
                and agent axes.
        """
        if self.is_image:
            inputs = encode_state_conditioned_images(self.cnn, self.state_cnn, inputs)
        b, a, e = inputs.size()

        # Apply the shared critic to B*N rows. A recurrent row keeps its own
        # hidden vector; restore (B, N, 1) values and (B, N, H) hidden states.
        inputs = inputs.view(-1, e)
        x = F.relu(self.fc1(inputs), inplace=True)
        if self.use_rnn:
            h_in = hidden_state.reshape(-1, self.args.hidden_dim)
            hh = self.rnn(x, h_in)
        else:
            hh = F.relu(self.rnn(x))

        q = self.fc2(hh)

        return q.view(b, a, -1), hh.view(b, a, -1)
