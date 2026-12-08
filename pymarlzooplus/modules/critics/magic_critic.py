"""MAGIC value head combining an agent's recurrent state with communicated features."""

import torch as th
import torch.nn as nn


class magicCritic(nn.Module):
    """MAGIC value head combining an agent's recurrent state with communicated features."""

    def __init__(self, scheme, args):
        """Construct the layers and configuration for this network.

        MAGIC value head combining an agent's recurrent state with communicated features.
        """
        super(magicCritic, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        self.input_shape = self._get_input_shape(scheme)
        self.output_type = "v"

        self.fc1 = nn.Linear(self.input_shape, 1)

    def forward(self, hidden_state, communicated_state):
        """Predict scalar values from recurrent and communicated features supplied by the MAGIC
        agent.
        """
        inputs = self._build_inputs(hidden_state, communicated_state)
        v = self.fc1(inputs)
        return v

    def _build_inputs(self, hidden_state, communicated_state):
        """Concatenate recurrent state and communicated messages along the feature axis."""
        return th.cat([hidden_state, communicated_state], dim=-1)

    def _get_input_shape(self, scheme):
        """Derive network input dimensions from the batch scheme and enabled auxiliary features."""
        return 2 * self.args.hidden_dim
