# Code based on: https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/modules/agents/noise_rnn_agent.py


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

if TYPE_CHECKING:
    from torch import Tensor


class mavenRnnAgent(nn.Module):
    """MAVEN recurrent agent whose action-value head is generated from latent noise and agent
    identity.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        MAVEN recurrent agent whose action-value head is generated from latent noise and agent
        identity.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(mavenRnnAgent, self).__init__()
        self.args = args

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        self.hyper_noise_fc1 = nn.Linear(
            args.num_latent_skills + args.n_agents, args.hidden_dim * args.n_actions
        )

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero initial recurrent state on the model device. Controllers expand its
                leading axis to the rollout batch and agent count.
        """
        # make hidden states on the same device as the model
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(
        self, inputs: Union[Tensor, Sequence[Any]], hidden_state: Tensor, noise: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Return latent-conditioned action values and the next GRU state.

        Repeat each episode's noise for its agents, concatenate agent IDs, and generate the
        linear action head through a hypernetwork.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.
            noise (Tensor): One-hot MAVEN episode latent, broadcast over the corresponding
                sequence positions.

        Returns:
            Tuple[Tensor, Tensor]: Per-action outputs and updated recurrent hidden state. Action
                outputs have a final n_actions axis; the hidden state has a final hidden_dim or
                transformer embedding axis.
        """
        if self.is_image:
            inputs = encode_image_inputs(self.cnn, inputs)
        agent_ids = th.eye(self.args.n_agents, device=inputs.device).repeat(noise.shape[0], 1)
        noise_repeated = noise.repeat(1, self.args.n_agents).reshape(agent_ids.shape[0], -1)

        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.args.hidden_dim)
        h = self.rnn(x, h_in)

        noise_input = th.cat([noise_repeated, agent_ids], dim=-1)

        # A fixed episode latent changes the action-value mapping while the GRU
        # continues to summarize the agent's observation history.
        W = self.hyper_noise_fc1(noise_input).reshape(-1, self.args.n_actions, self.args.hidden_dim)
        wq = th.bmm(W, h.unsqueeze(2))

        return wq, h
