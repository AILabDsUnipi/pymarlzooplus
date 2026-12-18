# Code based on: https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/modules/mixers/noise_mix.py


from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor


class mavenMixer(nn.Module):
    """MAVEN monotonic value mixer conditioned on global state and the episode latent.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize the configured dimensions, networks, and component state.

        MAVEN monotonic value mixer conditioned on global state and the episode latent.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(mavenMixer, self).__init__()

        self.args = args
        self.n_agents = args.n_agents

        self.is_image = isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        self.state_dim = (
            args.state_shape[0] * args.cnn_features_dim
            if self.is_image
            else int(np.prod(args.state_shape))
        )
        if self.is_image:
            self.cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)
        self.state_dim += args.num_latent_skills
        self.embed_dim = args.mixing_embed_dim

        self.hyper_w_1 = nn.Linear(self.state_dim, self.embed_dim * self.n_agents)
        self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)

        # State dependent bias for hidden layer
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # V(s) instead of a bias for the last layers
        self.V = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim), nn.ReLU(), nn.Linear(self.embed_dim, 1)
        )

    def forward(self, agent_qs: Tensor, states: Tensor, noise: Tensor) -> Tensor:
        r"""Mix [batch, time, agents] action values into [batch, time, 1] joint values.

        Hypernetwork weights are made nonnegative to preserve monotonic dependence on each
        agent's value. State-dependent biases model context independent of the selected actions.
        The episode latent additionally conditions the hypernetworks.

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
            noise (Tensor): One-hot MAVEN episode latent, broadcast over the corresponding
                sequence positions.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
        """
        bs = agent_qs.size(0)
        if self.is_image:
            states = self.cnn(states).flatten(start_dim=-2)
        # The latent augments the state features along the final axis. Positive
        # hypernetwork weights retain monotonic utility mixing for each fixed latent.
        states = th.cat([states, noise], dim=-1)
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_qs.view(-1, 1, self.n_agents)

        # First layer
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
