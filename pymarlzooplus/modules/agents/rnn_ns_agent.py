from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch as th
import torch.nn as nn

from pymarlzooplus.modules.agents.rnn_agent import rnnAgent
from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames

if TYPE_CHECKING:
    from torch import Tensor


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

        Input rows interleave agents within each episode. Taking every Nth row gives
        an independent network one observation per episode, including when B=1.

        Args:
            inputs: Flattened (B * N, features) vectors, or dense or indexed frames
                with matching optional scalar features in episode and agent order.
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.

        Returns:
            Action outputs (B * N, actions) and updated hidden states (B, N, hidden_dim)
            in the same agent order. Each CNN receives only its own frames.
        """
        hiddens = []
        qs = []
        for i, agent in enumerate(self.agents):
            rows = slice(i, None, self.n_agents)
            if self.is_image:
                frames, extras = inputs
                # Split the small coordinate table before the independent CNNs
                # gather their own microbatches. All heads share replay storage.
                if isinstance(frames, IndexedFrames):
                    local = IndexedFrames(frames.pixels, frames.indices[rows])
                else:
                    local = frames[rows]
                agent_inputs = [local, extras[rows]]
            else:
                agent_inputs = inputs[rows]
            q, h = agent(agent_inputs, hidden_state[:, i])
            qs.append(q)
            hiddens.append(h)
        return th.stack(qs, dim=1).flatten(0, 1), th.stack(hiddens, dim=1)
