from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.components.action_selection.selectors import masked_action_scores
from pymarlzooplus.components.buffers.per_buffer import weight_episodes
from pymarlzooplus.modules.mixers.qplex_mixer import qplexAdvantageWeights
from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import (
    validate_qplex_advantage,
    validate_qplex_config,
    validate_qplex_values,
)
from pymarlzooplus.utils.torch_utils import promote_fp16

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor


class qplexQattenMixer(nn.Module):
    """Transform individual utilities with Qatten before mixing QPLEX advantages.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Build the Qatten value network and the selected advantage network.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The key mode, advantage selection or an active dimension is invalid.
        """
        validate_qplex_config(args, qatten=True)
        super(qplexQattenMixer, self).__init__()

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

        self.attention_weight = qplexAttentionWeights(args)
        self.si_weight = (
            qplexAdvantageWeights(args)
            if self.args.use_advantage_attention
            else qplexSimpleAdvantageWeights(args)
        )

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

        # Freeze utility differences here: this branch trains the action-conditioned
        # weights, while the value branch supplies gradients to agent utilities.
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
        *,
        mask: Optional[Tensor] = None,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Tuple[Tensor, Tensor, List[Tensor]]:
        """Transform agent values using global context, then evaluate the requested dueling branch.

        Return [batch, time, 1] values, together with attention-magnitude regularization and
        per-head entropies. Validity and importance weights affect only the auxiliary
        reductions; mixed values remain available at every supplied state for bootstrapping.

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
            mask (Optional[Tensor]): Binary real-transition indicators shaped (batch, time, 1).
                Excludes padding and final observation-only slots, but includes the last real
                transition before termination or truncation. None treats all rows as valid.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): Detached episode
                importance weights applied to the attention penalty, with one value per batch
                row. The denominator remains the valid-transition count; entropies are unweighted.

        Returns:
            Tuple[Tensor, Tensor, List[Tensor]]: Joint value (batch, time, 1), scalar
                attention-logit regularizer, and one valid-state entropy per attention head.
                Empty masks produce zero auxiliary scalars. Gradients through valid attention
                penalties remain live; neither the inputs nor the mask are mutated.

        Raises:
            ValueError: The mask shape or episode importance weights violate their contracts.
        """
        if self.is_image:
            # Encode each agent image, then concatenate in the environment's state order.
            states = self.cnn(states).flatten(start_dim=-2)
        bs = agent_qs.size(0)

        w_final, v, attend_mag_regs, head_entropies = self.attention_weight(
            agent_qs, states, actions, mask=mask, per_weights=per_weights
        )
        w_final = w_final.view(-1, self.n_agents) + 1e-10
        v = v.view(-1, 1).repeat(1, self.n_agents)
        # Split the state baseline across N agents so summing utilities adds V
        # once. It cancels when selected and maximal utilities are subtracted.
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
    """Multi-head attention producing agent weights, state bias, and attention diagnostics.

    The value transformation and the advantage weights play different roles in QPLEX.
    With the default subtraction of one, adding the two branches gives, per agent,

        w_i * V_i + b_i + lambda_i * w_i * (Q_i - V_i).

    Here V_i is the maximum legal utility at the current history. In QPLEX Eqs. 7-9,
    the positive advantage weight lambda_i may depend on the joint action. The
    positive transformation weight w_i and the bias b_i stay fixed across actions.
    Then a greedy joint action has zero advantage and a worse choice can only lower
    the joint score. This is the individual-global-max (IGM) property.

    With "state" keys, the query and keys use only state features, including any
    encoded images. With "selected_q" keys, the released nonlinear=True variant
    appends the utility being scored to each agent's features. Changing one action
    can then redistribute attention across all agents and raise the baseline enough
    to outweigh a negative advantage. This mode reproduces the released option
    without guaranteeing IGM. Detaching the utility would change gradients while
    leaving that forward dependence intact.

    Args:
        args: QPLEX, CDS or EMC settings and environment-provided dimensions.

    Attributes:
        use_selected_q: Whether each key projection takes an extra utility input.
            Fixed at construction so its input layout matches the saved weights.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Build the per-head value projections, optional head weights and state bias.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The key mode, value head count or a projection width is invalid.
        """
        validate_qplex_values(args, qatten=True)
        super(qplexAttentionWeights, self).__init__()

        self.name = "qatten_weight"
        self.args = args
        self.n_agents = args.n_agents
        self.is_image = isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        self.state_dim = (
            args.state_shape[0] * args.cnn_features_dim
            if self.is_image
            else int(np.prod(args.state_shape))
        )
        self.unit_dim = args.cnn_features_dim if self.is_image else args.unit_dim
        self.n_actions = args.n_actions
        self.sa_dim = self.state_dim + self.n_agents * self.n_actions
        self.n_head = args.mixer_attention_heads  # attention head num

        self.embed_dim = args.mixing_embed_dim
        self.attend_reg_coef = args.attention_logit_reg_coef

        self.key_extractors = nn.ModuleList()
        self.selector_extractors = nn.ModuleList()

        self.use_selected_q: bool = args.attention_key_mode == "selected_q"
        key_dim = self.unit_dim + int(self.use_selected_q)
        hypernet_embed = self.args.hypernet_hidden_dim
        for _ in range(self.n_head):
            selector_nn = nn.Sequential(
                nn.Linear(self.state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, self.embed_dim, bias=False),
            )
            self.selector_extractors.append(selector_nn)  # query
            self.key_extractors.append(nn.Linear(key_dim, self.embed_dim, bias=False))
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

    def forward(
        self,
        agent_qs: Tensor,
        states: Tensor,
        actions: Optional[Tensor],
        *,
        mask: Optional[Tensor] = None,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, List[Tensor]]:
        r"""Attend from the global state to the configured per-agent keys.

        Return agent mixing weights, a state bias, logit-magnitude regularization, and head
        entropies. Optional action masking treats action zero as inactive according to the
        existing convention.

        .. math::

            \operatorname{Attn}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k}+M)V

        d_k is the per-head key width. M suppresses disallowed connections before normalization.
        The learners disable inactive-agent masking, so the mask does not vary by action.

        Args:
            agent_qs (Tensor): Selected utilities (batch, time, agents) before transformation.
                Only selected_q feeds these into the keys. Both modes mix the selected utilities.
            states (Tensor): Global features (batch, time, state_dim) on the same device.
                The leading columns contain each agent's features in agent order.
            actions (Optional[Tensor]): Agent action indices aligned with batch/time axes,
                required only when inactive-agent attention masking is enabled.
            mask (Optional[Tensor]): Binary (batch, time, 1) transition validity on the input
                device. Converted to the penalty dtype and detached. None includes all states.
                True terminal transitions remain valid; bootstrap-only states and padding do not.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One nonnegative,
                finite importance weight per episode, detached before scaling the penalty.
                Does not weight the denominator or the per-head entropy diagnostics.

        Returns:
            Tuple[Tensor, Tensor, Tensor, List[Tensor]]: Agent mixing weights, state bias,
                scalar attention-logit penalty, and scalar per-head attention entropies.
                Weights and bias retain their flattened batch/time layout. Auxiliary scalars
                average only valid transitions and are zero for an empty mask. Penalties keep
                gradients through valid logits; inputs, masks and importance weights are unchanged.

        Raises:
            ValueError: The mask is not shaped (batch, time, 1), or importance weights are
                incorrectly shaped, nonfinite or negative.
        """
        batch_size = agent_qs.size(0)
        states = states.reshape(-1, self.state_dim)
        unit_states = states[
            :, : self.unit_dim * self.n_agents
        ]  # get agent own features from state
        unit_states = unit_states.reshape(-1, self.n_agents, self.unit_dim)
        unit_states = unit_states.permute(1, 0, 2)

        if self.use_selected_q:
            # Match the released dmaq_qatten_weight.py nonlinear path. Align one
            # selected utility with each (agent, batch * time) feature row. Keep
            # gradients from the value and logit penalty live on the online path.
            # The learner owns target selection and its no-grad boundary.
            selected = agent_qs.reshape(-1, self.n_agents, 1).transpose(0, 1)
            unit_states = th.cat((unit_states, selected), dim=2)

        # states: (batch_size, state_dim)
        all_head_selectors = [sel_ext(states) for sel_ext in self.selector_extractors]
        # all_head_selectors: (head_num, batch_size, embed_dim)
        # unit_states: (agents, batch * time, unit_dim + optional utility column)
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
            # Keep the squared-logit penalty and the 1e-8 entropy stabilizer
            # representable even when the query/key product was autocast to half.
            attend_logits = promote_fp16(attend_logits)
            scaled_attend_logits = attend_logits / np.sqrt(self.embed_dim)
            if self.args.mask_inactive_agents_in_attention:
                # Zero action indices denote inactive agents. Mask across the
                # agent axis with the same empty-row rule as action selection.
                scaled_attend_logits = masked_action_scores(scaled_attend_logits, actions)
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

        # Preserve the original mean over agents and sum over heads, but retain batch/time
        # axes until validity and replay weights have been applied. Averaging storage first
        # lets padding both contribute gradients and dilute the real-transition penalty.
        penalties = self.attend_reg_coef * sum(
            logit.square().mean(dim=-1).reshape(batch_size, -1, 1)
            for logit in head_attend_logits
        )
        valid = th.ones_like(penalties) if mask is None else mask.detach().to(penalties)
        if valid.shape != penalties.shape:
            raise ValueError("Qatten mask must have shape (batch, time, 1)")
        count = valid.sum().clamp_min(1)
        attend_mag_regs = weight_episodes(penalties * valid, per_weights).sum() / count
        # Entropy describes the valid sampled states rather than the weighted objective.
        head_entropies = [
            (
                -((probs + 1e-8).log() * probs).sum(dim=-1).reshape(batch_size, -1, 1)
                * valid
            ).sum() / count
            for probs in head_attend_weights
        ]

        return head_attend, v, attend_mag_regs, head_entropies


# Alternative advantage weights when advantage attention is disabled.
class qplexSimpleAdvantageWeights(nn.Module):
    """Alternative state/action hypernetwork for QPLEX advantage weights without attention.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Build the simple state-action networks for Qatten advantage weights.

        Args:
            args: Merged settings with agent, action and state dimensions.

        Returns:
            None. Creates separate key and gating networks at the selected depth.

        Raises:
            AssertionError: The depth is outside one or two layers, or the hidden
                width of a two-layer network is invalid.
        """
        validate_qplex_advantage(args, attention=False)
        super(qplexSimpleAdvantageWeights, self).__init__()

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

        if args.adv_hypernet_layers == 1:
            self.key = nn.Linear(self.state_action_dim, self.n_agents)  # key
            self.action = nn.Linear(self.state_action_dim, self.n_agents)  # action
        else:
            adv_hypernet_embed = args.advantage_hypernet_hidden_dim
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

    def forward(self, states: Tensor, actions: Tensor) -> Tensor:
        """Multiply positive state/action keys by sigmoid gates to produce per-agent advantage
        weights.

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

        x_key = th.abs(self.key(data)) + 1e-10
        x_agents = F.sigmoid(self.action(data))
        weights = x_key * x_agents
        return weights
