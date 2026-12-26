from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import validate_qplex_advantage, validate_qplex_config

if TYPE_CHECKING:
    from torch import Tensor


class qplexMixer(nn.Module):
    """QPLEX dueling mixer combining transformed agent values and weighted advantages.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize the configured dimensions, networks, and component state.

        The plain mixer generates one weight and bias per agent. Its hidden width
        is hypernet_hidden_dim. Only Qatten needs a separate attention embedding.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: A value or advantage network dimension is invalid.
        """
        validate_qplex_config(args, qatten=False)
        super(qplexMixer, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions

        self.is_image = isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        self.state_dim = (
            args.state_shape[0] * args.cnn_features_dim
            if self.is_image
            else int(np.prod(args.state_shape))
        )
        self.action_dim = args.n_agents * self.n_actions
        self.state_action_dim = self.state_dim + self.action_dim + 1
        if self.is_image:
            self.cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)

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

    def calc_v(self, agent_qs: Tensor) -> Tensor:
        """Sum transformed per-agent values into the joint value component.

        Args:
            agent_qs (Tensor): Selected per-agent action values, usually shaped (batch, time,
                agents), before joint-value mixing.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
        """
        agent_qs = agent_qs.view(-1, self.n_agents)
        v_tot = th.sum(agent_qs, dim=-1)
        return v_tot

    def calc_adv(
        self, agent_qs: Tensor, states: Tensor, actions: Tensor, max_q_i: Tensor
    ) -> Tensor:
        r"""Weight detached differences between selected and maximal agent values.

        State/action-conditioned weights train the advantage mixing branch; the configured
        subtraction of one controls how it complements the value branch.

        .. math::

            A_{\mathrm{tot}}=\sum_a w_a(s,\mathbf{u})\,\operatorname{stopgrad}(Q_a-\max_{u_a}Q_a)

        When subtract_one_from_advantage_weights is enabled, the coefficient is w_a - 1 instead.
        The local advantage is detached here; the weighting network supplies the trainable
        advantage transformation.

        Args:
            agent_qs (Tensor): Selected per-agent action values, usually shaped (batch, time,
                agents), before joint-value mixing.
            states (Tensor): Global state features with batch/time axes, used by centralized
                critics or state-conditioned mixing networks.
            actions (Tensor): Joint or per-agent actions aligned with the sampled episode and
                time axes.
            max_q_i (Tensor): Per-agent maximum action values, aligned with agent_qs, used to
                form local advantages.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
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

        # The value path already includes each selected utility once. The
        # (lambda_i - 1) correction replaces that coefficient on its advantage;
        # at a greedy action Q_i - max Q_i is zero. Sum N agents to (B*T,).
        if self.args.subtract_one_from_advantage_weights:
            adv_tot = th.sum(adv_q * (adv_w_final - 1.0), dim=1)
        else:
            adv_tot = th.sum(adv_q * adv_w_final, dim=1)
        return adv_tot

    def calc(
        self,
        agent_qs: Tensor,
        states: Tensor,
        actions: Optional[Tensor] = None,
        max_q_i: Optional[Tensor] = None,
        is_v: bool = False,
    ) -> Tensor:
        """Select the value or advantage branch according to is_v.

        Args:
            agent_qs (Tensor): Selected per-agent action values, usually shaped (batch, time,
                agents), before joint-value mixing.
            states (Tensor): Global state features with batch/time axes, used by centralized
                critics or state-conditioned mixing networks.
            actions (Optional[Tensor]): Joint or per-agent actions aligned with the sampled
                episode and time axes. Defaults to ``None``.
            max_q_i (Optional[Tensor]): Per-agent maximum action values, aligned with agent_qs,
                used to form local advantages. Defaults to ``None``.
            is_v (bool): Whether to compute the value branch; false selects the advantage branch
                of the QPLEX decomposition. Defaults to ``False``.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
        """

        if is_v:
            v_tot = self.calc_v(agent_qs)
            return v_tot
        else:
            adv_tot = self.calc_adv(agent_qs, states, actions, max_q_i)
            return adv_tot

    def forward(
        self,
        agent_qs: Tensor,
        states: Tensor,
        actions: Optional[Tensor] = None,
        max_q_i: Optional[Tensor] = None,
        is_v: bool = False,
    ) -> Tensor:
        """Transform agent values using global context, then evaluate the requested dueling branch.

        Return [batch, time, 1] values.

        Args:
            agent_qs (Tensor): Selected per-agent action values, usually shaped (batch, time,
                agents), before joint-value mixing.
            states (Tensor): Global state features with batch/time axes, used by centralized
                critics or state-conditioned mixing networks.
            actions (Optional[Tensor]): Joint or per-agent actions aligned with the sampled
                episode and time axes. Defaults to ``None``.
            max_q_i (Optional[Tensor]): Per-agent maximum action values, aligned with agent_qs,
                used to form local advantages. Defaults to ``None``.
            is_v (bool): Whether to compute the value branch; false selects the advantage branch
                of the QPLEX decomposition. Defaults to ``False``.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
        """
        if self.is_image:
            # Encode each agent image, then concatenate in the environment's state order.
            states = self.cnn(states).flatten(start_dim=-2)
        bs = agent_qs.size(0)
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_qs.view(-1, self.n_agents)

        w_final = self.hyper_w_final(states)
        w_final = th.abs(w_final)
        w_final = w_final.view(-1, self.n_agents) + 1e-10
        v = self.V(states)
        v = v.view(-1, self.n_agents)

        # Apply the same positive affine transform to selected and maximal
        # utilities so their ordering is preserved and the bias cancels in advantages.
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
    """Multi-head state/action-conditioned weights for the QPLEX advantage term.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Build the state and action projections for each advantage head.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The head count, network depth or active width is invalid.
        """
        validate_qplex_advantage(args, attention=True)
        super(qplexAdvantageWeights, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.is_image = isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        self.state_dim = (
            args.state_shape[0] * args.cnn_features_dim
            if self.is_image
            else int(np.prod(args.state_shape))
        )
        self.action_dim = args.n_agents * self.n_actions
        self.state_action_dim = self.state_dim + self.action_dim

        self.num_kernel = args.advantage_attention_heads

        self.key_extractors = nn.ModuleList()
        self.agents_extractors = nn.ModuleList()
        self.action_extractors = nn.ModuleList()

        for _ in range(self.num_kernel):
            if args.adv_hypernet_layers == 1:
                self.key_extractors.append(nn.Linear(self.state_dim, 1))  # key
                self.agents_extractors.append(nn.Linear(self.state_dim, self.n_agents))  # agent
                self.action_extractors.append(
                    nn.Linear(self.state_action_dim, self.n_agents)
                )  # action
                continue

            adv_hypernet_embed = args.advantage_hypernet_hidden_dim
            if args.adv_hypernet_layers == 2:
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
            else:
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

    def forward(self, states: Tensor, actions: Tensor) -> Tensor:
        """Return per-agent advantage weights from state keys, agent selectors, and joint-action
        gates.

        Args:
            states (Tensor): Global state features with batch/time axes, used by centralized
                critics or state-conditioned mixing networks.
            actions (Tensor): Joint or per-agent actions aligned with the sampled episode and
                time axes.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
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
            # Each head contributes nonnegative state/action-conditioned weights
            # of shape (B*T, N); summing heads retains nonnegative coefficients.
            weights = x_key * x_agents * x_action
            head_attend_weights.append(weights)

        head_attend = th.stack(head_attend_weights, dim=1)
        head_attend = head_attend.view(-1, self.num_kernel, self.n_agents)
        head_attend = th.sum(head_attend, dim=1)

        return head_attend
