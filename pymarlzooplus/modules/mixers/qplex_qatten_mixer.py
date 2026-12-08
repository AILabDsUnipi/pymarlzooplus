"""QPLEX mixer with Qatten state-conditioned attention for agent-value transformation.

Multi-head attention producing agent weights, state bias, and attention diagnostics.

Alternative state/action hypernetwork for QPLEX advantage weights without attention.
"""

import torch as th
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle as pkl
from .qplex_mixer import qplexAdvantageWeights


class qplexQattenMixer(nn.Module):
    """QPLEX mixer with Qatten state-conditioned attention for agent-value transformation."""

    def __init__(self, args):
        """Initialize the configured dimensions, networks, and component state.

        QPLEX mixer with Qatten state-conditioned attention for agent-value transformation.
        """
        super(qplexQattenMixer, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.state_dim = int(np.prod(args.state_shape))
        self.action_dim = args.n_agents * self.n_actions
        self.state_action_dim = self.state_dim + self.action_dim + 1

        self.attention_weight = qplexAttentionWeights(args)
        self.si_weight = (
            qplexAdvantageWeights(args)
            if self.args.use_advantage_attention
            else qplexSimpleAdvantageWeights(args)
        )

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

        Return [batch, time, 1] values, together with attention-magnitude regularization and
        per-head entropies.
        """
        bs = agent_qs.size(0)

        w_final, v, attend_mag_regs, head_entropies = self.attention_weight(
            agent_qs, states, actions
        )
        w_final = w_final.view(-1, self.n_agents) + 1e-10
        v = v.view(-1, 1).repeat(1, self.n_agents)
        v /= self.n_agents

        agent_qs = agent_qs.view(-1, self.n_agents)
        agent_qs = w_final * agent_qs + v
        if not is_v:
            max_q_i = max_q_i.view(-1, self.n_agents)
            max_q_i = w_final * max_q_i + v

        y = self.calc(agent_qs, states, actions=actions, max_q_i=max_q_i, is_v=is_v)
        v_tot = y.view(bs, -1, 1)

        return v_tot, attend_mag_regs, head_entropies


# Attention weights for the Qatten mixing variant.
class qplexAttentionWeights(nn.Module):
    """Multi-head attention producing agent weights, state bias, and attention diagnostics."""

    def __init__(self, args):
        """Initialize the configured dimensions, networks, and component state.

        Multi-head attention producing agent weights, state bias, and attention diagnostics.
        """
        super(qplexAttentionWeights, self).__init__()

        self.name = "qatten_weight"
        self.args = args
        self.n_agents = args.n_agents
        self.state_dim = int(np.prod(args.state_shape))
        self.unit_dim = args.unit_dim
        self.n_actions = args.n_actions
        self.sa_dim = self.state_dim + self.n_agents * self.n_actions
        self.n_head = args.mixer_attention_heads  # attention head num

        self.embed_dim = args.mixing_embed_dim
        self.attend_reg_coef = args.attention_logit_reg_coef

        self.key_extractors = nn.ModuleList()
        self.selector_extractors = nn.ModuleList()

        hypernet_embed = self.args.hypernet_hidden_dim
        for i in range(self.n_head):  # multi-head attention
            selector_nn = nn.Sequential(
                nn.Linear(self.state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, self.embed_dim, bias=False),
            )
            self.selector_extractors.append(selector_nn)  # query
            if self.args.include_q_values_in_attention_keys:  # add qs
                self.key_extractors.append(
                    nn.Linear(self.unit_dim + 1, self.embed_dim, bias=False)
                )  # key
            else:
                self.key_extractors.append(
                    nn.Linear(self.unit_dim, self.embed_dim, bias=False)
                )  # key
        if self.args.use_mixer_state_weights:
            self.hyper_w_head = nn.Sequential(
                nn.Linear(self.state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, self.n_head),
            )

        # V(s) instead of a bias for the last layers
        self.V = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim), nn.ReLU(), nn.Linear(self.embed_dim, 1)
        )

    def forward(self, agent_qs, states, actions):
        """Attend from the global state to per-agent state features.

        Return agent mixing weights, a state bias, logit-magnitude regularization, and head
        entropies. Optional action masking treats action zero as inactive according to the
        existing convention.
        """
        states = states.reshape(-1, self.state_dim)
        unit_states = states[
            :, : self.unit_dim * self.n_agents
        ]  # get agent own features from state
        unit_states = unit_states.reshape(-1, self.n_agents, self.unit_dim)
        unit_states = unit_states.permute(1, 0, 2)

        agent_qs = agent_qs.view(-1, 1, self.n_agents)  # agent_qs: (batch_size, 1, agent_num)

        if self.args.include_q_values_in_attention_keys:
            unit_states = th.cat((unit_states, agent_qs.permute(2, 0, 1)), dim=2)
        # states: (batch_size, state_dim)
        all_head_selectors = [sel_ext(states) for sel_ext in self.selector_extractors]
        # all_head_selectors: (head_num, batch_size, embed_dim)
        # unit_states: (agent_num, batch_size, unit_dim)
        all_head_keys = [[k_ext(enc) for enc in unit_states] for k_ext in self.key_extractors]
        # all_head_keys: (head_num, agent_num, batch_size, embed_dim)

        # calculate attention per head
        head_attend_logits = []
        head_attend_weights = []
        for curr_head_keys, curr_head_selector in zip(all_head_keys, all_head_selectors):
            # curr_head_keys: (agent_num, batch_size, embed_dim)
            # curr_head_selector: (batch_size, embed_dim)

            # (batch_size, 1, embed_dim) * (batch_size, embed_dim, agent_num)
            attend_logits = th.matmul(
                curr_head_selector.view(-1, 1, self.embed_dim),
                th.stack(curr_head_keys).permute(1, 2, 0),
            )
            # attend_logits: (batch_size, 1, agent_num)
            # scale dot-products by size of key (from Attention is All You Need)
            scaled_attend_logits = attend_logits / np.sqrt(self.embed_dim)
            if self.args.mask_inactive_agents_in_attention:
                # actions: (episode_batch, episode_length - 1, agent_num, 1)
                actions = actions.reshape(-1, 1, self.n_agents)
                # actions: (batch_size, 1, agent_num)
                scaled_attend_logits[actions == 0] = -99999999  # action == 0 means the unit is dead
            attend_weights = F.softmax(scaled_attend_logits, dim=2)  # (batch_size, 1, agent_num)

            head_attend_logits.append(attend_logits)
            head_attend_weights.append(attend_weights)

        head_attend = th.stack(
            head_attend_weights, dim=1
        )  # (batch_size, self.n_head, self.n_agents)
        head_attend = head_attend.view(-1, self.n_head, self.n_agents)

        v = self.V(states).view(-1, 1)  # v: (bs, 1)
        # head_qs: [head_num, bs, 1]
        if self.args.use_mixer_state_weights:
            w_head = th.abs(self.hyper_w_head(states))  # w_head: (bs, head_num)
            w_head = w_head.view(-1, self.n_head, 1).repeat(
                1, 1, self.n_agents
            )  # w_head: (bs, head_num, self.n_agents)
            head_attend *= w_head

        head_attend = th.sum(head_attend, dim=1)

        if not self.args.use_mixer_state_bias:
            v *= 0.0

        # regularize magnitude of attention logits
        attend_mag_regs = self.attend_reg_coef * sum(
            (logit**2).mean() for logit in head_attend_logits
        )
        head_entropies = [
            (-((probs + 1e-8).log() * probs).squeeze().sum(1).mean())
            for probs in head_attend_weights
        ]

        return head_attend, v, attend_mag_regs, head_entropies


# Alternative advantage weights when advantage attention is disabled.
class qplexSimpleAdvantageWeights(nn.Module):
    """Alternative state/action hypernetwork for QPLEX advantage weights without attention."""

    def __init__(self, args):
        """Initialize the configured dimensions, networks, and component state.

        Alternative state/action hypernetwork for QPLEX advantage weights without attention.
        """
        super(qplexSimpleAdvantageWeights, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.state_dim = int(np.prod(args.state_shape))
        self.action_dim = args.n_agents * self.n_actions
        self.state_action_dim = self.state_dim + self.action_dim

        adv_hypernet_embed = self.args.advantage_hypernet_hidden_dim
        if getattr(args, "adv_hypernet_layers", 1) == 1:
            self.key = nn.Linear(self.state_action_dim, self.n_agents)  # key
            self.action = nn.Linear(self.state_action_dim, self.n_agents)  # action
        elif getattr(args, "adv_hypernet_layers", 1) == 2:
            self.key = nn.Sequential(
                nn.Linear(self.state_action_dim, adv_hypernet_embed),
                nn.ReLU(),
                nn.Linear(adv_hypernet_embed, self.n_agents),
            )  # key
            self.action = nn.Sequential(
                nn.Linear(self.state_action_dim, adv_hypernet_embed),
                nn.ReLU(),
                nn.Linear(adv_hypernet_embed, self.n_agents),
            )  # action

    def forward(self, states, actions):
        """Multiply positive state/action keys by sigmoid gates to produce per-agent advantage
        weights.
        """
        states = states.reshape(-1, self.state_dim)
        actions = actions.reshape(-1, self.action_dim)
        data = th.cat([states, actions], dim=1)

        x_key = th.abs(self.key(data)) + 1e-10
        x_agents = F.sigmoid(self.action(data))
        weights = x_key * x_agents
        return weights
