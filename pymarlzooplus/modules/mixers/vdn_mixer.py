"""Value-decomposition mixer summing the selected action values across agents."""

import torch as th
import torch.nn as nn


class vdnMixer(nn.Module):
    """Value-decomposition mixer summing the selected action values across agents."""

    def __init__(self):
        """Initialize the configured dimensions, networks, and component state.

        Value-decomposition mixer summing the selected action values across agents.
        """
        super(vdnMixer, self).__init__()

    def forward(self, agent_qs, batch):
        """Sum over the agent axis and retain a singleton joint-value dimension.

        The batch argument is accepted for mixer-interface compatibility and is not used.
        """
        return th.sum(agent_qs, dim=2, keepdim=True)
