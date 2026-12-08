"""QPLEX dueling mixer combining transformed agent values and weighted advantages.

Multi-head state/action-conditioned weights for the QPLEX advantage term.
"""

import torch as th
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


class qplexMixer(nn.Module):
    """QPLEX dueling mixer combining transformed agent values and weighted advantages."""

    def __init__(self, args):
        """Initialize the configured dimensions, networks, and component state.

        QPLEX dueling mixer combining transformed agent values and weighted advantages.
        """
        super(qplexMixer, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions

        assert not isinstance(args.state_shape, tuple), (
            f"{args.name} does not support image obs for the time being!"
        )

        self.state_dim = int(np.prod(args.state_shape))
        self.action_dim = args.n_agents * self.n_actions
        self.state_action_dim = self.state_dim + self.action_dim + 1

        self.embed_dim = args.mixing_embed_dim

        hypernet_embed = self.args.hypernet_hidden_dim
        self.hyper_w_final = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(),
            nn.Linear(hypernet_embed, self.n_agents),
        )
        self.V = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(),
            nn.Linear(hypernet_embed, self.n_agents),
        )

        self.si_weight = qplexAdvantageWeights(args)

    def calc_v(self, agent_qs):
        """Sum transformed per-agent values into the joint value component."""
        agent_qs = agent_qs.view(-1, self.n_agents)
        v_tot = th.sum(agent_qs, dim=-1)
        return v_tot

    def calc_adv(self, agent_qs, states, actions, max_q_i):
        """Weight detached differences between selected and maximal agent values.

        State/action-conditioned weights train the advantage mixing branch; the configured
        subtraction of one controls how it complements the value branch.
        """
        states = states.reshape(-1, self.state_dim)
        actions = actions.reshape(-1, self.action_dim)
        agent_qs = agent_qs.view(-1, self.n_agents)
        max_q_i = max_q_i.view(-1, self.n_agents)

        # Detach the utility differences so this branch trains advantage weights
        # without backpropagating through the selected/maximal utility difference.
        adv_q = (agent_qs - max_q_i).view(-1, self.n_agents).detach()

        adv_w_final = self.si_weight(states, actions)
        adv_w_final = adv_w_final.view(-1, self.n_agents)

        if self.args.subtract_one_from_advantage_weights:
            adv_tot = th.sum(adv_q * (adv_w_final - 1.0), dim=1)
        else:
            adv_tot = th.sum(adv_q * adv_w_final, dim=1)
        return adv_tot

    def calc(self, agent_qs, states, actions=None, max_q_i=None, is_v=False):
        """Select the value or advantage branch according to is_v."""

        if is_v:
            v_tot = self.calc_v(agent_qs)
            return v_tot
        else:
            adv_tot = self.calc_adv(agent_qs, states, actions, max_q_i)
            return adv_tot

    def forward(self, agent_qs, states, actions=None, max_q_i=None, is_v=False):
        """Transform agent values using global context, then evaluate the requested dueling branch.

        Return [batch, time, 1] values.
        """
        bs = agent_qs.size(0)
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_qs.view(-1, self.n_agents)

        w_final = self.hyper_w_final(states)
        w_final = th.abs(w_final)
        w_final = w_final.view(-1, self.n_agents) + 1e-10
        v = self.V(states)
        v = v.view(-1, self.n_agents)

        if self.args.use_mixer_state_weights:
            agent_qs = w_final * agent_qs + v
        if not is_v:
            max_q_i = max_q_i.view(-1, self.n_agents)
            if self.args.use_mixer_state_weights:
                max_q_i = w_final * max_q_i + v

        y = self.calc(agent_qs, states, actions=actions, max_q_i=max_q_i, is_v=is_v)
        v_tot = y.view(bs, -1, 1)

        return v_tot


# Advantage-weight network shared by both QPLEX mixer variants.
class qplexAdvantageWeights(nn.Module):
    """Multi-head state/action-conditioned weights for the QPLEX advantage term."""

    def __init__(self, args):
        """Initialize the configured dimensions, networks, and component state.

        Multi-head state/action-conditioned weights for the QPLEX advantage term.
        """
        super(qplexAdvantageWeights, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.state_dim = int(np.prod(args.state_shape))
        self.action_dim = args.n_agents * self.n_actions
        self.state_action_dim = self.state_dim + self.action_dim

        self.num_kernel = args.advantage_attention_heads

        self.key_extractors = nn.ModuleList()
        self.agents_extractors = nn.ModuleList()
        self.action_extractors = nn.ModuleList()

        adv_hypernet_embed = self.args.advantage_hypernet_hidden_dim
        for i in range(self.num_kernel):  # multi-head attention
            if getattr(args, "adv_hypernet_layers", 1) == 1:
                self.key_extractors.append(nn.Linear(self.state_dim, 1))  # key
                self.agents_extractors.append(nn.Linear(self.state_dim, self.n_agents))  # agent
                self.action_extractors.append(
                    nn.Linear(self.state_action_dim, self.n_agents)
                )  # action
            elif getattr(args, "adv_hypernet_layers", 1) == 2:
                self.key_extractors.append(
                    nn.Sequential(
                        nn.Linear(self.state_dim, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, 1),
                    )
                )  # key
                self.agents_extractors.append(
                    nn.Sequential(
                        nn.Linear(self.state_dim, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, self.n_agents),
                    )
                )  # agent
                self.action_extractors.append(
                    nn.Sequential(
                        nn.Linear(self.state_action_dim, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, self.n_agents),
                    )
                )  # action
            elif getattr(args, "adv_hypernet_layers", 1) == 3:
                self.key_extractors.append(
                    nn.Sequential(
                        nn.Linear(self.state_dim, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, 1),
                    )
                )  # key
                self.agents_extractors.append(
                    nn.Sequential(
                        nn.Linear(self.state_dim, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, self.n_agents),
                    )
                )  # agent
                self.action_extractors.append(
                    nn.Sequential(
                        nn.Linear(self.state_action_dim, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, adv_hypernet_embed),
                        nn.ReLU(),
                        nn.Linear(adv_hypernet_embed, self.n_agents),
                    )
                )  # action
            else:
                raise Exception("Error setting number of adv hypernet layers.")

    def forward(self, states, actions):
        """Return per-agent advantage weights from state keys, agent selectors, and joint-action
        gates.
        """
        states = states.reshape(-1, self.state_dim)
        actions = actions.reshape(-1, self.action_dim)
        data = th.cat([states, actions], dim=1)

        all_head_key = [k_ext(states) for k_ext in self.key_extractors]
        all_head_agents = [k_ext(states) for k_ext in self.agents_extractors]
        all_head_action = [sel_ext(data) for sel_ext in self.action_extractors]

        head_attend_weights = []
        for curr_head_key, curr_head_agents, curr_head_action in zip(
            all_head_key, all_head_agents, all_head_action
        ):
            x_key = th.abs(curr_head_key).repeat(1, self.n_agents) + 1e-10
            x_agents = F.sigmoid(curr_head_agents)
            x_action = F.sigmoid(curr_head_action)
            weights = x_key * x_agents * x_action
            head_attend_weights.append(weights)

        head_attend = th.stack(head_attend_weights, dim=1)
        head_attend = head_attend.view(-1, self.num_kernel, self.n_agents)
        head_attend = th.sum(head_attend, dim=1)

        return head_attend
