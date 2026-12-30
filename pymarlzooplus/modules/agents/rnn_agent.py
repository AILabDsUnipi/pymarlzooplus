# code adapted from https://github.com/wendelinboehmer/dcg

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import validate_hidden_dim, validate_rnn_mode

if TYPE_CHECKING:
    from torch import Tensor


class rnnAgent(nn.Module):
    """Shared observation encoder, optional recurrent core, and per-action output head.

    Controllers flatten batch and agent axes before calling this network. Outputs are Q-values
    or policy logits according to the learner using them.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        Shared observation encoder, optional recurrent core, and per-action output head.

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
        super(rnnAgent, self).__init__()
        validate_rnn_mode(args.use_rnn)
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
        if self.use_rnn:
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.n_actions)

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero initial recurrent state on the model device. Controllers expand its
                leading axis to the rollout batch and agent count.
        """
        # make hidden states on the same device as the model
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(
        self, inputs: Union[Tensor, Sequence[Any]], hidden_state: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Encode inputs and return (action outputs, next hidden state).

        Vector inputs have shape [batch * agents, features]. Image inputs are a pair containing
        images and auxiliary vectors; CNN features are concatenated before the recurrent or
        feed-forward core.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.

        Returns:
            Tuple[Tensor, Tensor]: Per-action outputs and updated recurrent hidden state. Action
                outputs have a final n_actions axis; the hidden state has a final hidden_dim or
                transformer embedding axis.
        """

        if self.is_image is True:
            inputs[0] = self.cnn(inputs[0])
            if len(inputs[1]) > 0:
                inputs = th.concat(inputs, dim=1)
            else:
                inputs = inputs[0]

        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.args.hidden_dim)
        if self.use_rnn:
            h = self.rnn(x, h_in)
        else:
            h = F.relu(self.rnn(x))
        q = self.fc2(h)

        return q, h
