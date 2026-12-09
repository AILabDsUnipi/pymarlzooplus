from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch as th
import torch.nn as nn

from pymarlzooplus.modules.agents.rnn_agent import rnnAgent

if TYPE_CHECKING:
    from torch import Tensor, device


class rnnNonSharedAgent(nn.Module):
    """Collection of independently parameterized recurrent agents behind one batched interface.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        Collection of independently parameterized recurrent agents behind one batched interface.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(rnnNonSharedAgent, self).__init__()
        self.args = args
        self.n_agents = args.n_agents
        self.input_shape = input_shape

        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.is_image = True

        # Create the non-shared agents
        self.agents = th.nn.ModuleList([rnnAgent(input_shape, args) for _ in range(self.n_agents)])

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero initial recurrent state on the model device. Controllers expand its
                leading axis to the rollout batch and agent count.
        """
        # make hidden states on the same device as the model
        return th.cat([a.init_hidden() for a in self.agents])

    def forward(
        self, inputs: Union[Tensor, Sequence[Any]], hidden_state: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Dispatch each agent's inputs and hidden state to its own network.

        Return concatenated action outputs and hidden states in the controller's batch/agent
        ordering; both single-sample and batched layouts are supported.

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
        hiddens = []
        qs = []

        if (self.is_image is False and inputs.size(0) == self.n_agents) or (
            self.is_image is True and inputs[0].size(0) == self.n_agents
        ):  # Single sample
            for i in range(self.n_agents):
                if self.is_image is True:  # Image observation
                    agent_inputs = [inputs[0][i].unsqueeze(0), []]
                    if len(inputs[1]) > 0:
                        agent_inputs[1] = inputs[1][i].unsqueeze(0)
                else:  # Vector observation
                    agent_inputs = inputs[i].unsqueeze(0)
                q, h = self.agents[i](agent_inputs, hidden_state[:, i])
                hiddens.append(h)
                qs.append(q)
            return th.cat(qs), th.cat(hiddens).unsqueeze(0)

        else:  # Multiple samples
            if self.is_image is True:  # Image observation
                inputs[0] = inputs[0].view(-1, self.n_agents, *self.input_shape[0])
                if len(inputs[1]) > 0:
                    inputs[1] = inputs[1].view(-1, self.n_agents, self.input_shape[1])
            else:  # Vector observation
                inputs = inputs.view(-1, self.n_agents, self.input_shape)
            for i in range(self.n_agents):
                if self.is_image is True:  # Image observation
                    agent_inputs = [inputs[0][:, i], []]
                    if len(inputs[1]) > 0:
                        agent_inputs[1] = inputs[1][:, i]
                else:  # Vector observation
                    agent_inputs = inputs[:, i]
                q, h = self.agents[i](agent_inputs, hidden_state[:, i])
                hiddens.append(h.unsqueeze(1))
                qs.append(q.unsqueeze(1))
            return th.cat(qs, dim=-1).view(-1, q.size(-1)), th.cat(hiddens, dim=1)

    def cuda(self, device: Union[str, device] = "cuda:0") -> None:
        """Move each independently stored network to the requested CUDA device.

        Args:
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0. Defaults to ``'cuda:0'``.

        Returns:
            None: No value is returned.
        """
        # TODO: Fix this in case of image inputs and different devices. Do the same for RNN agent
        for a in self.agents:
            a.cuda(device=device)
