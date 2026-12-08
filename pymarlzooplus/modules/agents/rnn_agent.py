# code adapted from https://github.com/wendelinboehmer/dcg
"""Shared observation encoder, optional recurrent core, and per-action output head.

Controllers flatten batch and agent axes before calling this network. Outputs are Q-values or
policy logits according to the learner using them.
"""

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder


class rnnAgent(nn.Module):
    """Shared observation encoder, optional recurrent core, and per-action output head.

    Controllers flatten batch and agent axes before calling this network. Outputs are Q-values
    or policy logits according to the learner using them.
    """

    def __init__(self, input_shape, args):
        """Construct the layers and configuration for this network.

        Shared observation encoder, optional recurrent core, and per-action output head.
        """
        super(rnnAgent, self).__init__()
        self.args = args
        self.algo_name = args.name
        self.use_rnn = args.use_rnn
        self.n_agents = args.n_agents

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        if self.use_rnn is True:
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.n_actions)

    def init_hidden(self):
        """Return zero recurrent state on the same device and dtype as the network parameters."""
        # make hidden states on the same device as the model
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(self, inputs, hidden_state):
        """Encode inputs and return (action outputs, next hidden state).

        Vector inputs have shape [batch * agents, features]. Image inputs are a pair containing
        images and auxiliary vectors; CNN features are concatenated before the recurrent or
        feed-forward core.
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
