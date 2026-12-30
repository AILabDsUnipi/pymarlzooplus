from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn

from pymarlzooplus.utils.runtime.config_utils import validate_qtran_mixer

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class qtranMixer(nn.Module):
    """QTRAN joint-action value and state-value networks using agent recurrent features.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize the configured dimensions, networks, and component state.

        QTRAN joint-action value and state-value networks using agent recurrent features.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The requested architecture, depth or width is invalid.
        """
        super(qtranMixer, self).__init__()
        validate_qtran_mixer(args)

        self.args = args

        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.state_dim = int(np.prod(args.state_shape))
        self.arch = self.args.qtran_arch  # QTran architecture

        self.embed_dim = args.mixing_embed_dim

        # Q(s,u)
        if self.arch == "coma_critic":
            # Q takes [state, u] as input
            q_input_size = self.state_dim + (self.n_agents * self.n_actions)
        else:
            # Each controller supplies hidden_dim features per agent. Concatenating
            # the one-hot action fixes the encoder width, and summing the encoded
            # vectors over agents preserves it. A second configurable RNN width
            # could make the first linear layer disagree with the actual histories.
            encoding_size = args.hidden_dim + self.n_actions
            q_input_size = self.state_dim + encoding_size

        if self.args.network_size == "small":
            self.Q = nn.Sequential(
                nn.Linear(q_input_size, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, 1),
            )

            # V(s)
            self.V = nn.Sequential(
                nn.Linear(self.state_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, 1),
            )
        else:
            self.Q = nn.Sequential(
                nn.Linear(q_input_size, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, 1),
            )
            # V(s)
            self.V = nn.Sequential(
                nn.Linear(self.state_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, 1),
            )

        # The state-and-joint-action critic never reads controller histories.
        if self.arch == "qtran_paper":
            self.action_encoding = nn.Sequential(
                nn.Linear(encoding_size, encoding_size),
                nn.ReLU(),
                nn.Linear(encoding_size, encoding_size),
            )

    def forward(
        self, batch: EpisodeBatch, hidden_states: Tensor, actions: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Return joint action values and state baselines for QTRAN constraints.

        Use supplied actions when evaluating a counterfactual joint action; otherwise read
        actions from the batch. Agent hidden states encode observation histories.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            hidden_states (Tensor): Histories after processing each observation,
                shaped (batch, time, agents, hidden_dim) for the corresponding actions.
            actions (Optional[Tensor]): Joint or per-agent actions aligned with the sampled
                episode and time axes. Defaults to ``None``.

        Returns:
            Tuple[Tensor, Tensor]: Centralized joint-action value and state-only baseline, each
                flattened over batch and time with a singleton output axis.
        """
        bs = batch.batch_size
        ts = batch.max_seq_length

        states = batch["state"].reshape(bs * ts, self.state_dim)

        if self.arch == "coma_critic":
            if actions is None:
                # Use the actions taken by the agents
                actions = batch["actions_onehot"].reshape(bs * ts, self.n_agents * self.n_actions)
            else:
                # It will arrive as (bs, ts, agents, actions), we need to reshape it
                actions = actions.reshape(bs * ts, self.n_agents * self.n_actions)
            inputs = th.cat([states, actions], dim=1)
        elif self.arch == "qtran_paper":
            if actions is None:
                # Use the actions taken by the agents
                actions = batch["actions_onehot"].reshape(bs * ts, self.n_agents, self.n_actions)
            else:
                # It will arrive as (bs, ts, agents, actions), we need to reshape it
                actions = actions.reshape(bs * ts, self.n_agents, self.n_actions)

            hidden_states = hidden_states.reshape(bs * ts, self.n_agents, -1)
            agent_state_action_input = th.cat([hidden_states, actions], dim=2)
            agent_state_action_encoding = self.action_encoding(
                agent_state_action_input.reshape(bs * ts * self.n_agents, -1)
            ).reshape(bs * ts, self.n_agents, -1)
            # Sum the shared per-agent encodings: (B*T, N, E) -> (B*T, E).
            # This aggregates history/action information without depending on agent order.
            agent_state_action_encoding = agent_state_action_encoding.sum(
                dim=1
            )  # Sum across agents

            inputs = th.cat([states, agent_state_action_encoding], dim=1)

        # Q uses the joint action representation; V depends only on state. Both
        # outputs are (B*T, 1), aligned with the learner transformation constraints.
        q_outputs = self.Q(inputs)

        states = batch["state"].reshape(bs * ts, self.state_dim)
        v_outputs = self.V(states)

        return q_outputs, v_outputs
