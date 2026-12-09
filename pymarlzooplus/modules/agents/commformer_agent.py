from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from pymarlzooplus.utils.image_encoder_utils import (
    TrainableImageEncoder,
    encode_image_inputs,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class commformerAgent(nn.Module):
    """CommFormer policy decoding actions under a learned inter-agent communication graph.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        CommFormer policy decoding actions under a learned inter-agent communication graph.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """

        super().__init__()

        self.args = args
        self.n_agent = args.n_agents

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        self.input_shape = input_shape

        self.action_dim = args.n_actions
        self.n_embd = args.transformer_embed_dim
        self.n_head = args.transformer_num_heads
        self.n_block = args.transformer_num_blocks

        self.share_actor = args.share_actor
        self.dec_agent = args.use_decentralized_actor
        self.decoder = commformerDecoder(
            input_shape,
            self.action_dim,
            self.n_block,
            self.n_embd,
            self.n_head,
            self.n_agent,
            dec_agent=self.dec_agent,
            share_actor=self.share_actor,
        )

        self.critic = None
        self.device = None

    def encode_inputs(self, inputs: Union[Tensor, List[Any]]) -> Tensor:
        """Prepare observation features before the controller restores the agent axis.

        Args:
            inputs (Union[Tensor, List[Any]]): Controller inputs: a vector tensor or a
                pair of channel-first images and optional action/identity features.

        Returns:
            Tensor: Features with final width ``input_shape``. In image mode, gradients
                update this policy's NatureCNN through the policy loss.
        """
        return encode_image_inputs(self.cnn, inputs) if self.is_image else inputs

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
        obs: Tensor,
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
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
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
            logit = self.decoder(
                shifted_action, obs_rep, obs, relations_embed, attn_mask=relations
            )[:, i, :]
            if available_actions is not None:
                logit[available_actions[:, i, :] == 0] = -1e10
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
        obs: Tensor,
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
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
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
        logit = self.decoder(shifted_action, obs_rep, obs, relation_embed, attn_mask=relations)
        if available_actions is not None:
            logit[available_actions == 0] = -1e10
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
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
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
        action_log, entropy = self.discrete_parallel_act(
            obs_rep, obs, action, relations_embed, relations, obs.size(0), available_actions
        )
        return action_log, entropy

    def get_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        obs: Tensor,
        available_actions: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluate the attached critic and return (actions, action_log_probs, values) for
        collection.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.
            deterministic (bool): Whether to choose the highest-probability action or exact
                graph instead of sampling. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Action indices, action log probabilities, and
                centralized values, each shaped (batch, agents, 1). The controller reorders
                these into its rollout interface.
        """
        batch_size = np.shape(obs)[0]
        v_loc, obs_rep, relations, relations_embed = self.critic(
            ep_batch, t, deterministic=deterministic
        )

        output_action, output_action_log = self.discrete_autoregreesive_act(
            obs_rep, obs, relations_embed, relations, batch_size, available_actions, deterministic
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
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return (action_log_probs, values, entropy) for stored actions under the current
        parameters.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            agent_inputs (Tensor): Per-action scores with the action axis last; controller
                selection usually uses shape (batch, agents, actions).
            actions (Tensor): Joint or per-agent actions aligned with the sampled episode and
                time axes.
            available_actions (Tensor): Legal-action indicator with the same leading axes and
                final action axis as the policy scores; zero marks an unavailable action.
            steps (int): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``0``.
            total_step (int): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``0``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Recorded-action log probabilities, centralized
                values, and per-agent entropy, in that order. Each retains the batch/agent axes
                and trailing singleton value axis.
        """
        v_loc, obs_rep, relations, relations_embed = self.critic(
            ep_batch, t, steps=steps, total_step=total_step
        )

        action_log, entropy = self.forward(
            obs_rep, agent_inputs, actions, available_actions, relations, relations_embed
        )

        return action_log, v_loc, entropy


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
            self_loop = torch.eye(tgt_len).unsqueeze(-1).long().to(attn_weights.device)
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
        self.mlp = nn.Sequential(nn.Linear(n_embd, n_embd), nn.GELU(), nn.Linear(n_embd, n_embd))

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
        obs_dim (int): Number of scalar features in one agent observation.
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
        obs_dim: int,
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

        Action decoder combining shifted action tokens, observations, and graph-aware attention.

        Args:
            obs_dim (int): Number of scalar features in one agent observation.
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
            self.init_(nn.Linear(action_dim + 1, n_embd, bias=False), activate=True), nn.GELU()
        )

        self.obs_encoder = nn.Sequential(
            nn.LayerNorm(obs_dim), self.init_(nn.Linear(obs_dim, n_embd), activate=True), nn.GELU()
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
                    self.init_(nn.Linear(n_embd, n_embd), activate=True),
                    nn.GELU(),
                    nn.LayerNorm(n_embd),
                    self.init_(nn.Linear(n_embd, n_embd), activate=True),
                    nn.GELU(),
                    nn.LayerNorm(n_embd),
                    self.init_(nn.Linear(n_embd, action_dim)),
                )
            else:
                self.mlp = nn.ModuleList()
                for _ in range(n_agent):
                    self.mlp.append(
                        nn.Sequential(
                            nn.LayerNorm(n_embd),
                            self.init_(nn.Linear(n_embd, n_embd), activate=True),
                            nn.GELU(),
                            nn.LayerNorm(n_embd),
                            self.init_(nn.Linear(n_embd, action_dim)),
                        )
                    )
        else:
            self.head = nn.Sequential(
                self.init_(nn.Linear(n_embd, n_embd), activate=True),
                nn.GELU(),
                nn.LayerNorm(n_embd),
                self.init_(nn.Linear(n_embd, action_dim)),
            )

    def forward(
        self,
        action: Tensor,
        obs_rep: Tensor,
        obs: Tensor,
        relation_embed: Tensor,
        attn_mask: Tensor,
    ) -> Tensor:
        """Encode shifted actions and observations, apply decoder blocks, and return per-agent
        action logits.

        Args:
            action (Tensor): Recorded action indices or shifted one-hot action features, in the
                representation expected by this decoder.
            obs_rep (Tensor): Encoded observation features with an agent/token axis and a final
                embedding axis.
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
            relation_embed (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            attn_mask (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        action_embeddings = self.action_encoder(action)
        obs_embeddings = self.obs_encoder(obs)
        x = self.ln(action_embeddings + obs_embeddings)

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

    @staticmethod
    def init(
        module: Module,
        weight_init: Callable[..., Tensor],
        bias_init: Callable[..., Tensor],
        gain: float = 1,
    ) -> Module:
        """Apply the supplied weight and bias initializers to a module, then return that module.

        Args:
            module (Module): Layer whose weight and bias tensors are initialized in place.
            weight_init (Callable[..., Tensor]): In-place initializer applied to the layer's
                weight or bias tensor.
            bias_init (Callable[..., Tensor]): In-place initializer applied to the layer's
                weight or bias tensor.
            gain (float): Multiplicative gain supplied to the weight initialization rule.
                Defaults to ``1``.

        Returns:
            Module: The same module instance, with its weight and bias tensors initialized in
                place.
        """
        weight_init(module.weight.data, gain=gain)
        if module.bias is not None:
            bias_init(module.bias.data)
        return module

    def init_(self, m: Module, gain: float = 0.01, activate: bool = False) -> Module:
        """Initialize a layer with the local orthogonal/Xavier and activation-gain conventions.

        Args:
            m (Module): Layer whose weight and bias tensors are initialized in place.
            gain (float): Multiplicative gain supplied to the weight initialization rule.
                Defaults to ``0.01``.
            activate (bool): Whether the initialized linear layer uses the activation-dependent
                gain. Defaults to ``False``.

        Returns:
            Module: The same module instance, with its weight and bias tensors initialized in
                place.
        """
        if activate:
            gain = nn.init.calculate_gain("relu")
        return self.init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain=gain)


def gumbel_softmax_topk(
    logits: Tensor, topk: int = 1, tau: float = 1, hard: bool = False, dim: int = -1
) -> Tensor:
    r"""Sample a differentiable top-k graph mask using Gumbel-perturbed logits.

    When hard is enabled, return a discrete mask in the forward pass while retaining gradients
    through the soft probabilities.

    .. math::

        y=\operatorname{softmax}((\ell+g)/\tau),\quad g=-\log(-\log U)

    U is uniform noise, ell denotes logits, and tau is the sampling temperature. Hard
    selections use the straight-through expression y_hard - stop_gradient(y) + y; the
    forward selection is discrete while gradients follow the soft sample.

    Args:
        logits (Tensor): Per-action scores with the action axis last; controller selection
            usually uses shape (batch, agents, actions).
        topk (int): Number of entries retained along the selected dimension when
            constructing a sparse graph or sample. Defaults to ``1``.
        tau (float): Interpolation coefficient for target updates or sampling temperature,
            according to the containing method. Defaults to ``1``.
        hard (bool): Whether to return a hard selection while retaining the differentiable
            soft-sample gradient. Defaults to ``False``.
        dim (int): Tensor axis on which sampling, reduction, or normalization is performed;
            negative values count from the end. Defaults to ``-1``.

    Returns:
        Tensor: Projected features, communication messages, or selected adjacency values on
            the input device, with the dimensions specified by the projection or graph
            operation.
    """
    gumbels = -torch.empty_like(logits).exponential_().log()
    gumbels = (logits + gumbels) / tau
    y_soft = gumbels.softmax(dim)
    if hard:
        index = y_soft.topk(k=topk, dim=dim)[1]
        y_hard = torch.zeros_like(logits).scatter_(dim, index, 1.0)
        ret = y_hard - y_soft.detach() + y_soft
    else:
        ret = y_soft
    return ret
