from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from pymarlzooplus.components.action_selection.selectors import masked_policy_logits
from pymarlzooplus.utils.media.image_encoder_utils import encode_image_inputs
from pymarlzooplus.utils.runtime.config_utils import (
    validate_commformer_ppo_graph_mode,
    validate_transformer_dimensions,
    validate_transformer_input,
)
from pymarlzooplus.utils.torch_utils import init_orthogonal

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.modules.critics.commformer_critic import commformerCritic


class commformerAgent(nn.Module):
    """CommFormer policy decoding actions under a learned inter-agent communication graph.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.

    Attributes:
        ppo_graph_mode: Selects the graph used to score recorded actions. The learner
            attaches its critic to supply the encoder and learned edge scores in both modes.
        critic: Shared observation encoder and value head attached by the learner.
    """

    critic: commformerCritic

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Validate PPO graph selection and construct the autoregressive decoder.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Invalid PPO graph mode, transformer dimensions or token width.
        """

        super().__init__()

        validate_commformer_ppo_graph_mode(args.ppo_graph_mode)
        validate_transformer_dimensions(args, split_heads=True)
        self.ppo_graph_mode: str = args.ppo_graph_mode
        self.args = args
        self.n_agent = args.n_agents

        # The controller disallows identity and previous-action features. The
        # critic owns the single CNN used by both the policy and the value loss.
        self.is_image: bool = isinstance(input_shape, tuple)
        self.input_shape: int = args.cnn_features_dim if self.is_image else input_shape
        validate_transformer_input(self.input_shape, mat_dec=False)

        self.action_dim = args.n_actions
        self.n_embd = args.transformer_embed_dim
        self.n_head = args.transformer_num_heads
        self.n_block = args.transformer_num_blocks

        self.share_actor = args.share_actor
        self.dec_agent = args.use_decentralized_actor
        self.decoder = commformerDecoder(
            self.action_dim,
            self.n_block,
            self.n_embd,
            self.n_head,
            self.n_agent,
            dec_agent=self.dec_agent,
            share_actor=self.share_actor,
        )

        self.device = None

    def encode_inputs(self, inputs: Union[Tensor, List[Any]]) -> Tensor:
        """Prepare observation features before the controller restores the agent axis.

        Args:
            inputs: Flattened batch of agent vectors or a pair containing channel-first
                images and an empty auxiliary-feature list.

        Returns:
            Tensor: Features of shape (batch * agents, input_shape) with the gradient
            path through the shared CNN intact for image observations.
        """
        return encode_image_inputs(self.critic.cnn, inputs) if self.is_image else inputs

    def model_parameters(self) -> List[Tensor]:
        """Return model parameters for the policy/value optimizer.

        Returns:
            List[Tensor]: Policy/value parameters excluding critic.edges, which has its own
                graph optimizer.
        """
        return [parameter for name, parameter in self.named_parameters() if name != "critic.edges"]

    def discrete_autoregreesive_act(
        self,
        obs_rep: Tensor,
        relations_embed: Tensor,
        relations: Tensor,
        batch_size: int,
        available_actions: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Generate discrete actions and their log probabilities in agent order.

        Availability masks remove invalid actions; deterministic selects the categorical mode,
        otherwise actions are sampled.

        Args:
            obs_rep (Tensor): Encoded observation features with an agent/token axis and a final
                embedding axis.
            relations_embed (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            relations (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.
            deterministic (bool): Whether to choose the highest-probability action or exact
                graph instead of sampling. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor]: Autoregressively sampled action indices and their conditional
                log probabilities, both shaped (batch, agents, 1).
        """
        shifted_action = torch.zeros(
            (batch_size, self.n_agent, self.action_dim + 1), device=obs_rep.device
        )
        shifted_action[:, 0, 0] = 1
        output_action = torch.zeros(
            (batch_size, self.n_agent, 1), dtype=torch.long, device=obs_rep.device
        )
        output_action_log = torch.zeros_like(output_action, dtype=torch.float32)
        for i in range(self.n_agent):
            logit = self.decoder(shifted_action, obs_rep, relations_embed, relations)[:, i, :]
            if available_actions is not None:
                logit = masked_policy_logits(logit, available_actions[:, i, :])
            distri = Categorical(logits=logit)
            action = distri.probs.argmax(dim=-1) if deterministic else distri.sample()
            action_log = distri.log_prob(action)
            output_action[:, i, :] = action.unsqueeze(-1)
            output_action_log[:, i, :] = action_log.unsqueeze(-1)
            if i + 1 < self.n_agent:
                shifted_action[:, i + 1, 1:] = F.one_hot(action, num_classes=self.action_dim)
        return output_action, output_action_log

    def discrete_parallel_act(
        self,
        obs_rep: Tensor,
        action: Tensor,
        relation_embed: Tensor,
        relations: Tensor,
        batch_size: int,
        available_actions: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Compute stored-action log probabilities and categorical entropy for a policy update.

        Apply availability masks before building the action distribution.

        Args:
            obs_rep (Tensor): Encoded observation features with an agent/token axis and a final
                embedding axis.
            action (Tensor): Recorded action indices or shifted one-hot action features, in the
                representation expected by this decoder.
            relation_embed (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            relations (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.

        Returns:
            Tuple[Tensor, Tensor]: Recorded-action log probabilities and categorical entropy,
                both shaped (batch, agents, 1).
        """
        one_hot_action = F.one_hot(action.squeeze(-1), num_classes=self.action_dim)
        shifted_action = torch.zeros(
            (batch_size, self.n_agent, self.action_dim + 1), device=obs_rep.device
        )
        shifted_action[:, 0, 0] = 1
        shifted_action[:, 1:, 1:] = one_hot_action[:, :-1, :]
        logit = self.decoder(shifted_action, obs_rep, relation_embed, relations)
        if available_actions is not None:
            logit = masked_policy_logits(logit, available_actions)
        distri = Categorical(logits=logit)
        action_log = distri.log_prob(action.squeeze(-1)).unsqueeze(-1)
        entropy = distri.entropy().unsqueeze(-1)
        return action_log, entropy

    def forward(
        self,
        obs_rep: Tensor,
        obs: Tensor,
        action: Tensor,
        available_actions: Tensor,
        relations: Tensor,
        relations_embed: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Return action log probabilities and entropy for the supplied actions and policy inputs.

        Args:
            obs_rep (Tensor): Encoded observation features with an agent/token axis and a final
                embedding axis.
            obs: Retained for callers of the agent interface. Only the graph encoder's
                representation enters the decoder, as in CommFormer Algorithm 1.
            action (Tensor): Recorded action indices or shifted one-hot action features, in the
                representation expected by this decoder.
            available_actions (Tensor): Legal-action indicator with the same leading axes and
                final action axis as the policy scores; zero marks an unavailable action.
            relations (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            relations_embed (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.

        Returns:
            Tuple[Tensor, Tensor]: Recorded-action log probabilities and policy entropy, each
                retaining batch and agent axes.
        """
        return self.discrete_parallel_act(
            obs_rep, action, relations_embed, relations, obs_rep.size(0), available_actions
        )

    def get_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        obs: Tensor,
        available_actions: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Collect actions, log probabilities and values under an exact top-k graph.

        Both PPO modes select deterministic graph edges during collection, including
        during training warmup. The action distribution remains categorical and
        ``deterministic`` controls only whether actions are sampled or chosen greedily.
        Rollout callers own the no-grad boundary. This method does not detach outputs.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Zero-based timestep within the episode.
            obs: Controller features (batch, agents, width) for the shared graph encoder.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.
            deterministic (bool): Choose the highest-probability available actions instead
                of sampling them. Does not change graph selection. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Action indices, action log probabilities, and
                centralized values, each shaped (batch, agents, 1). The controller reorders
                these into its rollout interface.
        """
        # Exact graph selection is independent of stochastic rollout action sampling.
        v_loc, obs_rep, relations, relations_embed = self.critic(
            ep_batch, t, deterministic=True, inputs=obs
        )

        output_action, output_action_log = self.discrete_autoregreesive_act(
            obs_rep, relations_embed, relations, obs_rep.size(0), available_actions, deterministic
        )

        return output_action, output_action_log, v_loc

    def get_values(
        self, ep_batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tensor:
        """Extract value estimates from the critic's tuple using its deterministic graph.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tensor: Centralized values of shape (batch, agents, 1), using the critic without
                sampling actions.
        """
        values, _, _, _ = self.critic(ep_batch, t, deterministic=True)
        return values

    def evaluate_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        agent_inputs: Tensor,
        actions: Tensor,
        available_actions: Tensor,
        steps: int = 0,
        total_step: int = 0,
        rollout_index: int = 0,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Score stored actions and estimate values under the selected PPO graph rule.

        Rollout log probabilities always come from deterministic top-k edges. PPO
        divides the current probability of each stored action by its rollout probability.
        The choice of ``ppo_graph_mode`` affects the numerator and policy entropy.

        ``original`` follows the authors' CommFormer.forward. One encoder pass supplies
        the values, observation features and relations for the whole minibatch. The
        actor shares the critic's dense warmup graph, a single Gumbel top-k sample
        after warmup, or the exact top-k graph after optional freezing. A different
        graph or training dropout can change the ratio even before an optimizer step.

        ``rollout_consistent`` scores actions with dropout disabled and exact top-k
        from the current edge scores. With unchanged parameters the initial ratio is
        one up to rounding. Later updates can change which edges rank highest. A
        separate value pass keeps the critic's training schedule until freezing.
        Both passes reuse the same input features and retain encoder gradients.
        Decentralized attention also differentiates through the floating graph mask.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the batch, zero for a prepared minibatch.
            agent_inputs (Tensor): Vector or encoded image features of shape
                (batch, agents, features) on the policy device.
            actions (Tensor): Recorded action indices of shape (batch, agents, 1).
            available_actions (Tensor): Mask of shape (batch, agents, actions).
                A zero excludes that action from the categorical distribution.
            steps: Environment steps collected so far, used for optional freezing.
            total_step: Environment-step budget for optional graph freezing.
            rollout_index: Zero-based training batch for dense warmup. This counter
                affects the scheduled critic pass in either policy scoring mode.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Recorded-action log probabilities, centralized
                values, and per-agent entropy, in that order. Each retains the batch/agent axes
                and trailing singleton value axis.
        """
        match_rollout = self.ppo_graph_mode == "rollout_consistent"
        restore_training = match_rollout and self.training
        if restore_training:
            # eval() reproduces rollout dropout behavior while preserving autograd.
            self.eval()
        try:
            if match_rollout:
                # Omit the schedule counters so dense warmup cannot override exact top-k.
                values, obs_rep, relations, relations_embed = self.critic(
                    ep_batch, t, deterministic=True, inputs=agent_inputs
                )
            else:
                # Reuse this exact draw for the decoder. Sampling again would give
                # the policy and value losses different communication graphs.
                values, obs_rep, relations, relations_embed = self.critic(
                    ep_batch,
                    t,
                    steps=steps,
                    total_step=total_step,
                    inputs=agent_inputs,
                    rollout_index=rollout_index,
                )
            action_log, entropy = self.forward(
                obs_rep, agent_inputs, actions, available_actions, relations, relations_embed
            )
        finally:
            if restore_training:
                self.train()

        # Only the rollout-consistent policy needs a separate value pass. Once
        # frozen, both objectives can reuse the same deterministic encoder output.
        if match_rollout and not self.critic.graph_frozen(steps, total_step):
            values = self.critic(
                ep_batch,
                t,
                steps=steps,
                total_step=total_step,
                inputs=agent_inputs,
                rollout_index=rollout_index,
            )[0]
        return action_log, values, entropy


class commformerRelationAttention(nn.Module):
    """Multi-head attention with relation embeddings, graph masks, and optional causal masking.

    Args:
        embed_dim (int): Width of the hidden or embedding feature dimension.
        num_heads (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
        dropout (float): Probability of dropping an activation or attention weight during
            training. Defaults to ``0.0``.
        weights_dropout (bool): Whether dropout is applied to normalized attention weights.
            Defaults to ``False``.
        masked (bool): Whether attention masks future agent tokens to preserve
            autoregressive action generation. Defaults to ``False``.
        self_loop_add (bool): Whether agents may attend to their own features in the
            communication graph. Defaults to ``True``.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        n_agent: int,
        dropout: float = 0.0,
        weights_dropout: bool = False,
        masked: bool = False,
        self_loop_add: bool = True,
    ) -> None:
        """Construct the layers and configuration for this network.

        Multi-head attention with relation embeddings, graph masks, and optional causal masking.

        Args:
            embed_dim (int): Width of the hidden or embedding feature dimension.
            num_heads (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.
            dropout (float): Probability of dropping an activation or attention weight during
                training. Defaults to ``0.0``.
            weights_dropout (bool): Whether dropout is applied to normalized attention weights.
                Defaults to ``False``.
            masked (bool): Whether attention masks future agent tokens to preserve
                autoregressive action generation. Defaults to ``False``.
            self_loop_add (bool): Whether agents may attend to their own features in the
                communication graph. Defaults to ``True``.

        Returns:
            None: Initializes the instance in place.
        """

        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim
        self.scaling = self.head_dim**-0.5
        self.masked = masked
        self.self_loop_add = self_loop_add

        self.in_proj_weight = nn.Parameter(torch.Tensor(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.Tensor(3 * embed_dim))
        self.relation_in_proj = nn.Linear(embed_dim, 2 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.weights_dropout = weights_dropout
        self.register_buffer("mask", torch.tril(torch.ones(n_agent, n_agent)) == 0)
        # Reuse the same diagonal across heads, batches and decoder steps. It
        # follows this module between devices and is derived from the agent count
        # on construction, so it needs no checkpoint entry.
        self.register_buffer(
            "self_loop",
            torch.eye(n_agent, dtype=torch.long).unsqueeze(-1),
            persistent=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the layer's learnable projections with its configured weight and bias
        initialization.

        Returns:
            None: No value is returned.
        """
        nn.init.normal_(self.in_proj_weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.normal_(self.relation_in_proj.weight, std=0.02)
        nn.init.constant_(self.relation_in_proj.bias, 0.0)
        nn.init.constant_(self.in_proj_bias, 0.0)
        nn.init.constant_(self.out_proj.bias, 0.0)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        relation: Tensor,
        attn_mask: Optional[Tensor] = None,
        need_weights: bool = False,
        dec_agent: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        r"""Compute relation-aware attention and optionally return per-head attention weights.

        Inputs use [tokens, batch, embedding] order. Graph masks constrain communication, and
        causal masks prevent the decoder from using future agents' actions.

        .. math::

            \operatorname{Attn}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k}+M)V

        d_k is the per-head key width. M suppresses disallowed connections before normalization.
        Projections, relation terms, head recombination, and optional dropout follow the
        layer-specific implementation below.

        Args:
            query (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.
            key (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.
            value (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.
            relation (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            attn_mask (Optional[Tensor]): Communication adjacency, pairwise relation features,
                or visibility mask aligned with sender and receiver agent axes. Defaults to
                ``None``.
            need_weights (bool): Whether to include the attention weights in the returned
                result. Defaults to ``False``.
            dec_agent (bool): Whether the decoder uses independent agent policy heads instead of
                the autoregressive decoder path. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Optional[Tensor]]: Attention output and attention weights; weights are
                None when need_weights is false.
        """
        # Shared projection weights can be sliced according to whether query, key,
        # and value refer to the same storage; the attention computation is unchanged.
        qkv_same = query.data_ptr() == key.data_ptr() == value.data_ptr()
        kv_same = key.data_ptr() == value.data_ptr()

        tgt_len, bsz, embed_dim = query.size()
        src_len = key.size(0)
        assert key.size() == value.size()

        if qkv_same:
            q, k, v = self.in_proj_qkv(query)
        elif kv_same:
            q = self.in_proj_q(query)
            k, v = self.in_proj_kv(key)
        else:
            q = self.in_proj_q(query)
            k = self.in_proj_k(key)
            v = self.in_proj_v(value)

        q = q.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim)
        k = k.contiguous().view(src_len, bsz * self.num_heads, self.head_dim)
        v = v.contiguous().view(src_len, bsz * self.num_heads, self.head_dim)

        if relation is None:
            attn_weights = torch.einsum("ibn,jbn->ijb", [q, k]) * (1.0 / math.sqrt(k.size(-1)))
        else:
            rel = self.relation_in_proj(relation)
            ra, rb = rel.chunk(2, dim=-1)
            ra = (
                ra.contiguous()
                .view(tgt_len, src_len, bsz * self.num_heads, self.head_dim)
                .transpose(0, 1)
            )
            rb = (
                rb.contiguous()
                .view(tgt_len, src_len, bsz * self.num_heads, self.head_dim)
                .transpose(0, 1)
            )
            q = q.unsqueeze(1) + ra
            k = k.unsqueeze(0) + rb
            q *= self.scaling
            attn_weights = torch.einsum("ijbn,ijbn->ijb", [q, k]) * (1.0 / math.sqrt(k.size(-1)))

        if self.masked:
            attn_weights.masked_fill_(self.mask.unsqueeze(-1), float("-inf"))

        if dec_agent:
            self_loop = self.self_loop[:tgt_len, :tgt_len]
            if self.self_loop_add:
                attn_mask = attn_mask + self_loop
            else:
                attn_mask = attn_mask * (1 - self_loop) + self_loop
            attn_weights.masked_fill_(attn_mask == 0, float("-inf"))
            attn_weights = F.softmax(attn_weights, dim=1)
            attn_weights = attn_weights * attn_mask
        else:
            attn_weights = F.softmax(attn_weights, dim=1)

        if self.weights_dropout:
            attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        attn = torch.einsum("ijb,jbn->bin", [attn_weights, v])
        if not self.weights_dropout:
            attn = F.dropout(attn, p=self.dropout, training=self.training)

        attn = attn.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        attn = self.out_proj(attn)

        if need_weights:
            attn_weights = attn_weights.view(tgt_len, src_len, bsz, self.num_heads)
        else:
            attn_weights = None
        return attn, attn_weights

    def in_proj_qkv(self, query: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Apply the packed projection weights for query, key, and value features.

        Args:
            query (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Query, key, and value projections split from the
                packed linear output along the final feature axis.
        """
        return self._in_proj(query).chunk(3, dim=-1)

    def in_proj_kv(self, key: Tensor) -> Tuple[Tensor, Tensor]:
        """Apply the packed projection weights for key and value features.

        Args:
            key (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.

        Returns:
            Tuple[Tensor, Tensor]: Key and value projections split along the final feature axis.
        """
        return self._in_proj(key, start=self.embed_dim).chunk(2, dim=-1)

    def in_proj_q(self, query: Tensor) -> Tensor:
        """Apply the packed projection weights for query features.

        Args:
            query (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.

        Returns:
            Tensor: Projected features, communication messages, or selected adjacency values on
                the input device, with the dimensions specified by the projection or graph
                operation.
        """
        return self._in_proj(query, end=self.embed_dim)

    def in_proj_k(self, key: Tensor) -> Tensor:
        """Apply the packed projection weights for key features.

        Args:
            key (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.

        Returns:
            Tensor: Projected features, communication messages, or selected adjacency values on
                the input device, with the dimensions specified by the projection or graph
                operation.
        """
        return self._in_proj(key, start=self.embed_dim, end=2 * self.embed_dim)

    def in_proj_v(self, value: Tensor) -> Tensor:
        """Apply the packed projection weights for value features.

        Args:
            value (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.

        Returns:
            Tensor: Projected features, communication messages, or selected adjacency values on
                the input device, with the dimensions specified by the projection or graph
                operation.
        """
        return self._in_proj(value, start=2 * self.embed_dim)

    def _in_proj(self, input: Tensor, start: int = 0, end: Optional[int] = None) -> Tensor:
        """Apply the selected slice of the packed linear projection parameters.

        Args:
            input (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.
            start (int): Inclusive start or exclusive end row of the packed linear projection
                parameters. Defaults to ``0``.
            end (Optional[int]): Inclusive start or exclusive end row of the packed linear
                projection parameters. Defaults to ``None``.

        Returns:
            Tensor: Projected features, communication messages, or selected adjacency values on
                the input device, with the dimensions specified by the projection or graph
                operation.
        """
        weight = self.in_proj_weight[start:end, :]
        bias = self.in_proj_bias[start:end]
        return F.linear(input, weight, bias)


class commformerGraphTransformerLayer(nn.Module):
    """Relation-aware attention followed by a residual feed-forward transformation.

    Args:
        embed_dim (int): Width of the hidden or embedding feature dimension.
        ff_embed_dim (int): Width of the transformer feed-forward layer between attention
            blocks.
        num_heads (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
        self_loop_add (bool): Whether agents may attend to their own features in the
            communication graph.
        dropout (float): Probability of dropping an activation or attention weight during
            training. Defaults to ``0.1``.
        weights_dropout (bool): Whether dropout is applied to normalized attention weights.
            Defaults to ``False``.
        masked (bool): Whether attention masks future agent tokens to preserve
            autoregressive action generation. Defaults to ``False``.
    """

    def __init__(
        self,
        embed_dim: int,
        ff_embed_dim: int,
        num_heads: int,
        n_agent: int,
        self_loop_add: bool,
        dropout: float = 0.1,
        weights_dropout: bool = False,
        masked: bool = False,
    ) -> None:
        """Construct the layers and configuration for this network.

        Relation-aware attention followed by a residual feed-forward transformation.

        Args:
            embed_dim (int): Width of the hidden or embedding feature dimension.
            ff_embed_dim (int): Width of the transformer feed-forward layer between attention
                blocks.
            num_heads (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.
            self_loop_add (bool): Whether agents may attend to their own features in the
                communication graph.
            dropout (float): Probability of dropping an activation or attention weight during
                training. Defaults to ``0.1``.
            weights_dropout (bool): Whether dropout is applied to normalized attention weights.
                Defaults to ``False``.
            masked (bool): Whether attention masks future agent tokens to preserve
                autoregressive action generation. Defaults to ``False``.

        Returns:
            None: Initializes the instance in place.
        """

        super().__init__()

        self.self_attn = commformerRelationAttention(
            embed_dim, num_heads, n_agent, dropout, weights_dropout, masked, self_loop_add
        )
        self.fc1 = nn.Linear(embed_dim, ff_embed_dim)
        self.fc2 = nn.Linear(ff_embed_dim, embed_dim)
        self.attn_layer_norm = nn.LayerNorm(embed_dim)
        self.ff_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the layer's learnable projections with its configured weight and bias
        initialization.

        Returns:
            None: No value is returned.
        """
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(
        self,
        x: Tensor,
        relation: Tensor,
        kv: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        need_weights: bool = False,
        dec_agent: bool = False,
    ) -> Tensor:
        """Apply relation-aware self-attention or cross-attention, followed by normalized residual
        feed-forward layers.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.
            relation (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            kv (Optional[Tensor]): Query, key, value, or combined features projected along the
                final embedding dimension. Defaults to ``None``.
            attn_mask (Optional[Tensor]): Communication adjacency, pairwise relation features,
                or visibility mask aligned with sender and receiver agent axes. Defaults to
                ``None``.
            need_weights (bool): Whether to include the attention weights in the returned
                result. Defaults to ``False``.
            dec_agent (bool): Whether the decoder uses independent agent policy heads instead of
                the autoregressive decoder path. Defaults to ``False``.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        residual = x
        if kv is None:
            x, _ = self.self_attn(
                x,
                x,
                x,
                relation,
                attn_mask=attn_mask,
                need_weights=need_weights,
                dec_agent=dec_agent,
            )
        else:
            x, _ = self.self_attn(
                x,
                kv,
                kv,
                relation,
                attn_mask=attn_mask,
                need_weights=need_weights,
                dec_agent=dec_agent,
            )
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.attn_layer_norm(residual + x)

        residual = x
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.ff_layer_norm(residual + x)
        return x


class commformerDecoderBlock(nn.Module):
    """Causal action attention and cross-attention to encoded observations.

    Args:
        n_embd (int): Width of the hidden or embedding feature dimension.
        n_head (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
        self_loop_add (bool): Whether agents may attend to their own features in the
            communication graph.
    """

    def __init__(self, n_embd: int, n_head: int, n_agent: int, self_loop_add: bool) -> None:
        """Construct the layers and configuration for this network.

        Causal action attention and cross-attention to encoded observations.

        Args:
            n_embd (int): Width of the hidden or embedding feature dimension.
            n_head (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.
            self_loop_add (bool): Whether agents may attend to their own features in the
                communication graph.

        Returns:
            None: Initializes the instance in place.
        """

        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln3 = nn.LayerNorm(n_embd)
        self.attn1 = commformerRelationAttention(
            n_embd, n_head, n_agent, masked=True, self_loop_add=self_loop_add
        )
        self.attn2 = commformerRelationAttention(
            n_embd, n_head, n_agent, masked=True, self_loop_add=self_loop_add
        )
        # Match the reference DecodeBlock: ReLU gain before GELU and a small
        # (0.01) output gain on the residual branch, both with zero bias.
        self.mlp = nn.Sequential(
            init_orthogonal(nn.Linear(n_embd, n_embd), activate=True),
            nn.GELU(),
            init_orthogonal(nn.Linear(n_embd, n_embd)),
        )

    def forward(
        self, x: Tensor, rep_enc: Tensor, relation_embed: Tensor, attn_mask: Tensor, dec_agent: bool
    ) -> Tensor:
        """Combine causal action attention with encoded observations under the communication graph
        mask.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.
            rep_enc (Tensor): Encoded observation features with an agent/token axis and a final
                embedding axis.
            relation_embed (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            attn_mask (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            dec_agent (bool): Whether the decoder uses independent agent policy heads instead of
                the autoregressive decoder path.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        bs, n_agent, _ = x.shape
        x_back = x.permute(1, 0, 2).contiguous()
        if relation_embed is not None:
            relations_back = relation_embed.permute(1, 2, 0, 3).contiguous()
        else:
            relations_back = relation_embed
        attn_mask_back = attn_mask.permute(1, 2, 0).contiguous()
        y, _ = self.attn1(
            x_back, x_back, x_back, relations_back, attn_mask=attn_mask_back, dec_agent=dec_agent
        )
        y = y.permute(1, 0, 2).contiguous()
        x = self.ln1(x + y)

        rep_enc_back = rep_enc.permute(1, 0, 2).contiguous()
        x_back = x.permute(1, 0, 2).contiguous()
        y, _ = self.attn2(
            rep_enc_back,
            x_back,
            x_back,
            relations_back,
            attn_mask=attn_mask_back,
            dec_agent=dec_agent,
        )
        y = y.permute(1, 0, 2).contiguous()
        x = self.ln2(rep_enc + y)
        x = self.ln3(x + self.mlp(x))
        return x


class commformerDecoder(nn.Module):
    """Action decoder combining shifted action tokens, observations, and graph-aware attention.

    Args:
        action_dim (int): Number of discrete actions available to each agent.
        n_block (int): Number of stacked transformation or attention blocks.
        n_embd (int): Width of the hidden or embedding feature dimension.
        n_head (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
        self_loop_add (bool): Whether agents may attend to their own features in the
            communication graph. Defaults to ``True``.
        dec_agent (bool): Whether the decoder uses independent agent policy heads instead of
            the autoregressive decoder path. Defaults to ``True``.
        share_actor (bool): Whether all agents use the same decoder policy head. Defaults to
            ``False``.
    """

    def __init__(
        self,
        action_dim: int,
        n_block: int,
        n_embd: int,
        n_head: int,
        n_agent: int,
        self_loop_add: bool = True,
        dec_agent: bool = True,
        share_actor: bool = False,
    ) -> None:
        """Construct the layers and configuration for this network.

        The first attention sees shifted action tokens. Cross-attention and its
        residual connection bring in the encoded observations.

        Args:
            action_dim (int): Number of discrete actions available to each agent.
            n_block (int): Number of stacked transformation or attention blocks.
            n_embd (int): Width of the hidden or embedding feature dimension.
            n_head (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.
            self_loop_add (bool): Whether agents may attend to their own features in the
                communication graph. Defaults to ``True``.
            dec_agent (bool): Whether the decoder uses independent agent policy heads instead of
                the autoregressive decoder path. Defaults to ``True``.
            share_actor (bool): Whether all agents use the same decoder policy head. Defaults to
                ``False``.

        Returns:
            None: Initializes the instance in place.
        """

        super().__init__()

        self.action_dim = action_dim
        self.n_embd = n_embd
        self.dec_agent = dec_agent
        self.share_actor = share_actor
        self.n_agent = n_agent

        self.action_encoder = nn.Sequential(
            init_orthogonal(nn.Linear(action_dim + 1, n_embd, bias=False), activate=True), nn.GELU()
        )

        self.ln = nn.LayerNorm(n_embd)

        self.blocks = nn.Sequential(
            *[
                commformerDecoderBlock(n_embd, n_head, n_agent, self_loop_add)
                for _ in range(n_block)
            ]
        )

        if self.dec_agent:
            if self.share_actor:
                self.mlp = nn.Sequential(
                    nn.LayerNorm(n_embd),
                    init_orthogonal(nn.Linear(n_embd, n_embd), activate=True),
                    nn.GELU(),
                    nn.LayerNorm(n_embd),
                    init_orthogonal(nn.Linear(n_embd, n_embd), activate=True),
                    nn.GELU(),
                    nn.LayerNorm(n_embd),
                    init_orthogonal(nn.Linear(n_embd, action_dim)),
                )
            else:
                self.mlp = nn.ModuleList()
                for _ in range(n_agent):
                    self.mlp.append(
                        nn.Sequential(
                            nn.LayerNorm(n_embd),
                            init_orthogonal(nn.Linear(n_embd, n_embd), activate=True),
                            nn.GELU(),
                            nn.LayerNorm(n_embd),
                            init_orthogonal(nn.Linear(n_embd, action_dim)),
                        )
                    )
        else:
            self.head = nn.Sequential(
                init_orthogonal(nn.Linear(n_embd, n_embd), activate=True),
                nn.GELU(),
                nn.LayerNorm(n_embd),
                init_orthogonal(nn.Linear(n_embd, action_dim)),
            )

    def forward(
        self,
        action: Tensor,
        obs_rep: Tensor,
        relation_embed: Tensor,
        attn_mask: Tensor,
    ) -> Tensor:
        """Decode shifted action tokens conditioned on graph-encoded observations.

        Args:
            action: Start token and previous agents' one-hot actions with shape
                (batch, agents, action_dim + 1), shifted in agent order.
            obs_rep (Tensor): Encoded observation features with an agent/token axis and a final
                embedding axis.
            relation_embed (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            attn_mask (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        # Both collection and parallel PPO scoring follow the same causal shift.
        # Local observations have already passed through the graph encoder.
        x = self.ln(self.action_encoder(action))

        for block in self.blocks:
            x = block(x, obs_rep, relation_embed, attn_mask, self.dec_agent)

        if self.dec_agent:
            if self.share_actor:
                logit = self.mlp(x)
            else:
                logit = torch.stack([self.mlp[i](x[:, i]) for i in range(self.n_agent)], dim=1)
        else:
            logit = self.head(x)

        return logit
