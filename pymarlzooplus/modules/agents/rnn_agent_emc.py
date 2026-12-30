# code adapted from https://github.com/wendelinboehmer/dcg
# and https://github.com/lich14/CDS/blob/main/CDS_GRF/modules/agents/rnn_agent.py


from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageEncoder,
    encode_image_inputs,
)
from pymarlzooplus.utils.runtime.config_utils import validate_hidden_dim, validate_rnn_mode

if TYPE_CHECKING:
    from torch import Tensor


class emcRnnAgent(nn.Module):
    """EMC GRU agent evaluating complete per-agent sequences as well as single-step sequences.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        EMC GRU agent evaluating complete per-agent sequences as well as single-step sequences.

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
        super(emcRnnAgent, self).__init__()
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
    ) -> Tuple[Tensor, Tensor]:
        """Unroll the GRU over [batch * agents, time, features] inputs.

        Return [batch * agents, time, actions] values and the final GRU hidden state; the
        controller restores episode and agent dimensions.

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

        if self.is_image:
            inputs = encode_image_inputs(self.cnn, inputs)

        bs = inputs.shape[0]
        epi_len = inputs.shape[1]
        num_feat = inputs.shape[2]
        inputs = inputs.reshape(bs * epi_len, num_feat)

        x = F.relu(self.fc1(inputs))
        x = x.reshape(bs, epi_len, self.args.hidden_dim)
        h_in = hidden_state.reshape(1, bs, self.args.hidden_dim).contiguous()
        x, h = self.rnn(x, h_in)
        x = x.reshape(bs * epi_len, self.args.hidden_dim)
        q = self.fc2(x)
        q = q.reshape(bs, epi_len, self.args.n_actions)

        return q, h
