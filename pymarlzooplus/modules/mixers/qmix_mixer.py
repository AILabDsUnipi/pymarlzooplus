from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor


class qmixMixer(nn.Module):
    """QMIX monotonic mixing of per-agent action values using state-conditioned hypernetworks.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize the configured dimensions, networks, and component state.

        QMIX monotonic mixing of per-agent action values using state-conditioned hypernetworks.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        assert args.hypernet_layers in (1, 2), "qmixMixer requires hypernet_layers in (1, 2)"
        super(qmixMixer, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.state_dim = None
        self.is_image = False
        if isinstance(args.state_shape, int):  # Vector input
            self.state_dim = int(np.prod(args.state_shape))
        elif (len(args.state_shape) == 4) and (args.state_shape[1] == 3):  # Image input
            self.state_dim = args.cnn_features_dim * args.state_shape[0]
            self.is_image = True
        else:
            raise ValueError(f"Invalid 'state_shape': {args.state_shape}")

        self.embed_dim = args.mixing_embed_dim
        # cnn
        if self.is_image is True:
            self.cnn = TrainableImageEncoder([args.state_shape[1:]], args)

        if args.hypernet_layers == 1:
            self.hyper_w_1 = nn.Linear(self.state_dim, self.embed_dim * self.n_agents)
            self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)
        elif args.hypernet_layers == 2:
            hypernet_embed = self.args.hypernet_hidden_dim
            self.hyper_w_1 = nn.Sequential(
                nn.Linear(self.state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, self.embed_dim * self.n_agents),
            )
            self.hyper_w_final = nn.Sequential(
                nn.Linear(self.state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, self.embed_dim),
            )
        elif args.hypernet_layers > 2:
            raise Exception("Sorry >2 hypernet layers is not implemented!")
        else:
            raise Exception("Error setting number of hypernet layers.")

        # State dependent bias for hidden layer
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # V(s) instead of a bias for the last layers
        self.V = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim), nn.ReLU(), nn.Linear(self.embed_dim, 1)
        )

    def forward(self, agent_qs: Tensor, states: Tensor) -> Tensor:
        r"""Mix [batch, time, agents] action values into [batch, time, 1] joint values.

        Hypernetwork weights are made nonnegative to preserve monotonic dependence on each
        agent's value. State-dependent biases model context independent of the selected actions.

        .. math::

            Q_{\mathrm{tot}}=W_2\operatorname{ELU}(W_1\mathbf{q}+b_1)+V(s),\qquad W_1,W_2\geq0

        Hypernetworks generate weights whose absolute values enforce nonnegative dependence on
        individual agent values. MAVEN also conditions these hypernetworks on its episode
        latent. Batch and time axes are flattened for mixing and restored afterward.

        Args:
            agent_qs (Tensor): Selected per-agent action values, usually shaped (batch, time,
                agents), before joint-value mixing.
            states (Tensor): Global state features with batch/time axes, used by centralized
                critics or state-conditioned mixing networks.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
        """

        bs = agent_qs.size(0)
        agent_qs = agent_qs.view(-1, 1, self.n_agents)

        if self.is_image is True:
            channels = states.shape[3]
            height = states.shape[4]
            width = states.shape[5]
            # Reshape the states
            # from [batch size, max steps, n_agents, channels, height, width]
            # to [batch size x max steps x n_agents, channels, height, width]
            states = states.reshape(-1, channels, height, width)
            total_samples = states.shape[0]
            n_batches = math.ceil(total_samples / bs)

            # state-images are processed in batches due to memory limitations
            states_new = []
            for batch in range(n_batches):
                # from [batch size, channels, height, width]
                # to [batch size, cnn features dim]
                states_new.append(self.cnn(states[batch * bs : (batch + 1) * bs]))

            # to [batch size x max steps x n_agents, cnn features dim]
            states = th.concat(states_new, dim=0)
            states = states.view(-1, self.state_dim)
        else:
            states = states.reshape(-1, self.state_dim)

        # First layer
        # Nonnegative weights enforce the monotonicity needed to recover a greedy
        # joint action from independently greedy agent actions.
        w1 = th.abs(self.hyper_w_1(states))
        b1 = self.hyper_b_1(states)
        w1 = w1.view(-1, self.n_agents, self.embed_dim)
        b1 = b1.view(-1, 1, self.embed_dim)
        # Flatten B episodes and T steps for batched matrix products:
        # (B*T, 1, N) @ (B*T, N, E) + (B*T, 1, E) -> (B*T, 1, E).
        hidden = F.elu(th.bmm(agent_qs, w1) + b1)
        # Second layer
        w_final = th.abs(self.hyper_w_final(states))
        w_final = w_final.view(-1, self.embed_dim, 1)
        # State-dependent bias
        v = self.V(states).view(-1, 1, 1)
        # Contract the E hidden features to one joint value, then add a
        # state-dependent baseline: (B*T, 1, 1), restored to (B, T, 1).
        y = th.bmm(hidden, w_final) + v
        # Reshape and return
        q_tot = y.view(bs, -1, 1)
        return q_tot
