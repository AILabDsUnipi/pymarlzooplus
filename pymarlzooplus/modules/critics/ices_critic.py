"""ICES value network preserving separate batch and agent axes around an optional recurrent core."""

import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np


class icesCritic(nn.Module):
    """ICES value network preserving separate batch and agent axes around an optional recurrent
    core.
    """

    def __init__(self, input_shape, args):
        """Construct the layers and configuration for this network.

        ICES value network preserving separate batch and agent axes around an optional recurrent
        core.
        """
        super(icesCritic, self).__init__()
        self.args = args
        self.use_rnn = args.use_rnn
        self.is_image = False

        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        if self.use_rnn is True:
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, 1)

    def init_hidden(self):
        """Return zero recurrent state on the same device and dtype as the network parameters."""
        # make hidden states on same device as model
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(self, inputs, hidden_state):
        """Return action values and next hidden states with explicit [batch, agents, features]
        axes.
        """
        b, a, e = inputs.size()

        inputs = inputs.view(-1, e)
        x = F.relu(self.fc1(inputs), inplace=True)
        if self.use_rnn:
            h_in = hidden_state.reshape(-1, self.args.hidden_dim)
            hh = self.rnn(x, h_in)
        else:
            hh = F.relu(self.rnn(x))

        q = self.fc2(hh)

        return q.view(b, a, -1), hh.view(b, a, -1)
