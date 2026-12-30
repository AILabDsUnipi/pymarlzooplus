from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from pymarlzooplus.modules.agents.commformer_agent import (
    commformerGraphTransformerLayer,
)
from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder, select_frame_steps
from pymarlzooplus.utils.runtime.config_utils import (
    validate_commformer_graph,
    validate_critic_observations,
    validate_transformer_dimensions,
    validate_transformer_input,
)
from pymarlzooplus.utils.torch_utils import gumbel_softmax_topk, init_orthogonal

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class commformerCritic(nn.Module):
    """Observation encoder shared by the action decoder and per-agent value head.

    The encoder owns the only trainable image CNN. The edge optimizer owns the
    score matrix, while the model optimizer owns both relation embeddings.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Build the shared encoder and derive the top-k budget once for all graph draws.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Invalid observation override, graph density,
                graph schedule, transformer dimensions or observation token width.
        """
        super().__init__()
        validate_critic_observations(args)
        validate_commformer_graph(args)
        validate_transformer_dimensions(args, split_heads=True)
        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        self.input_shape = self._get_input_shape(scheme)
        if isinstance(self.input_shape, tuple):
            self.cnn = TrainableImageEncoder((self.input_shape, 0), args)
            self.input_shape = self.cnn.features_dim
            self.is_image = True
        # Both the policy and value head depend on the same normalized token.
        validate_transformer_input(self.input_shape, mat_dec=False)
        self.n_block = args.transformer_num_blocks
        self.n_embd = args.transformer_embed_dim
        self.n_head = args.transformer_num_heads
        self.topk: int = max(1, int(self.n_agents * args.communication_graph_sparsity))
        self.warmup_rollouts: int = args.communication_graph_warmup_rollouts
        self.post_stable: bool = args.freeze_communication_graph
        self.post_ratio: float = args.communication_graph_freeze_fraction
        self.dec_agent: bool = args.use_decentralized_actor
        self.encoder = commformerEncoder(
            self.input_shape, self.n_block, self.n_embd, self.n_head, self.n_agents
        )
        self.edges = nn.Parameter(torch.ones(self.n_agents, self.n_agents), requires_grad=True)
        self.edges_embed = nn.Embedding(2, self.n_embd)

    def model_parameters(self) -> List[Tensor]:
        """Return encoder and value parameters while excluding the separately optimized edges
        tensor.

        Returns:
            List[Tensor]: Parameters assigned to the graph-edge or ordinary model optimizer,
                respectively.
        """
        return [p for name, p in self.named_parameters() if name != "edges"]

    def edge_parameters(self) -> List[Tensor]:
        """Return the learned edges tensor as the communication-graph optimizer parameter list.

        Returns:
            List[Tensor]: Parameters assigned to the graph-edge or ordinary model optimizer,
                respectively.
        """
        return [self.edges]

    def forward(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        t: Optional[int] = None,
        steps: Optional[int] = None,
        total_step: Optional[int] = None,
        deterministic: bool = False,
        inputs: Optional[Tensor] = None,
        rollout_index: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (values, observation representations, relations, relation embeddings).

        Training progress controls graph warmup and stabilization; the actor consumes the same
        relations and encoded observations when decoding actions.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Episode fields or prepared on-policy
                minibatch, including the batch_size and max_seq_length metadata required by the
                input builder.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.
            steps: Elapsed environment steps for optional freezing.
            total_step: Environment-step budget for optional freezing.
            deterministic: Use the exact top-k graph even during dense warmup.
            inputs: Optional controller features (batch, agents, width) on the learner
                device. Reuse the differentiable CNN result across policy and value
                passes. Standalone value queries build these features from the batch.
            rollout_index: Number of previously trained batches. Unscheduled queries
                omit this argument. Exact rollout and bootstrap graphs bypass warmup.

        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor]: Centralized values, encoded observations,
                sampled communication relations, and relation embeddings, in that order.
        """
        if inputs is None:
            inputs, _, _ = self._build_inputs(batch, t)
        inputs = inputs.reshape(-1, self.n_agents, self.input_shape)

        relations = self.edge_return(
            exact=deterministic,
            steps=steps,
            total_step=total_step,
            rollout_index=rollout_index,
        )
        relations = relations.unsqueeze(0)
        # The authors index a two-row table. Only its weights receive gradients
        # through this lookup. Keep the floating graph for the attention multiplier,
        # which carries the straight-through gradient to the decentralized edges.
        # Raw warmup scores can leave the binary range, so bound the indices only.
        relations_embed = self.edges_embed(relations.long().clamp_(0, 1))
        relations_embed = relations_embed.expand(inputs.size(0), -1, -1, -1)

        v, obs_rep = self.encoder(inputs, relations_embed, relations, dec_agent=self.dec_agent)

        return v, obs_rep, relations, relations_embed

    def graph_frozen(self, steps: Optional[int], total_step: Optional[int]) -> bool:
        """Check the same strict freeze boundary for sampling and optimization.

        Upstream knows the total number of fixed-length rollouts in advance.
        Here episodes can terminate early and only the environment budget is known.
        Use that budget for the fraction, preserving the release's strict greater-than
        test. The independent warmup index has no role in this comparison.

        Args:
            steps: Elapsed environment steps, omitted for unscheduled calls.
            total_step: Environment-step budget or None outside training.

        Returns:
            True after the configured fraction of the budget has elapsed.
        """
        return (
            self.post_stable
            and steps is not None
            and total_step is not None
            and steps > int(self.post_ratio * total_step)
        )

    def edge_return(
        self,
        exact: bool = False,
        topk: int = -1,
        steps: Optional[int] = None,
        total_step: Optional[int] = None,
        rollout_index: Optional[int] = None,
    ) -> Tensor:
        """Construct the current communication graph from learned edge scores.

        The reference is charleshsc/CommFormer at c6cd65e. SMACRunner.run in
        runner/shared/smac_runner.py passes the zero-based episode loop index
        to train after a whole batch of parallel trajectories. In
        algorithms/mat/algorithm/cformer.py, CommFormer.forward samples only
        when that index exceeds the inclusive threshold in config.py. Thus
        warmup=10 covers indices 0 through 10. Our option is a count, so
        index < 11 is equivalent and zero cleanly disables dense training.

        Exact queries and freezing take precedence. During warmup the attention
        multiplier is the raw score matrix, retaining gradients for the graph
        optimizer. Switching to hard Gumbel top-k changes the forward mask and
        keeps a straight-through gradient. Neither mode changes collection.

        Args:
            exact: Select the highest scores without consuming random numbers.
            topk: Explicit deterministic row budget. Use -1 for the configured budget.
            steps: Elapsed environment steps for optional freezing.
            total_step: Environment-step budget for optional freezing.
            rollout_index: Zero-based PPO batch index for warmup. An unscheduled
                draw with no index samples top-k unless an exact graph is requested.

        Returns:
            Tensor: Floating (agents, agents) graph on the scores' device, before
            adding self-loops. Hard selections use softmax gradients.

        Raises:
            ValueError: The explicit row budget is outside the agent count.
        """
        if topk != -1 and (type(topk) is not int or not 1 <= topk <= self.n_agents):
            raise ValueError("topk must be -1 or an integer between 1 and n_agents")
        if exact or topk != -1 or self.graph_frozen(steps, total_step):
            k = self.topk if topk == -1 else topk
            indices = self.edges.topk(k=k, dim=-1).indices
            hard = torch.zeros_like(self.edges).scatter_(-1, indices, 1.0)
            soft = self.edges.softmax(dim=-1)
            return hard - soft.detach() + soft

        if rollout_index is not None and rollout_index < self.warmup_rollouts:
            return self.edges
        return gumbel_softmax_topk(self.edges, topk=self.topk, hard=True, dim=-1)

    def _build_inputs(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tuple[Tensor, int, int]:
        """Select local observations at t or across the complete sequence, retaining batch and time
        metadata.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Episode fields or prepared on-policy
                minibatch, including the batch_size and max_seq_length metadata required by the
                input builder.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Encoded local features, batch size and selected step count. Direct
            critic queries accept both dense rollouts and indexed PPO minibatches.
        """
        bs = batch["batch_size"]
        max_t = batch["max_seq_length"] if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)

        if self.is_image:
            # Preserve B, T, and agent ordering before the graph transformer consumes tokens.
            return self.cnn(select_frame_steps(batch["obs"], ts)), bs, max_t
        inputs = [batch["obs"][:, ts]]

        inputs = torch.cat([x.reshape(bs, max_t, self.n_agents, -1) for x in inputs], dim=-1)
        return inputs, bs, max_t

    @staticmethod
    def _get_input_shape(scheme: Dict[str, Dict[str, Any]]) -> Union[int, Tuple[Any, ...]]:
        """Derive network input dimensions from the batch scheme and enabled auxiliary features.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            Union[int, Tuple[Any, ...]]: Flat critic feature width, or image shapes and
                auxiliary-feature widths for the image-capable path.
        """
        return scheme["obs"]["vshape"]


class commformerEncoder(nn.Module):
    """Relation-aware observation encoder producing per-agent values and latent representations.

    Args:
        obs_dim (int): Number of scalar features in one agent observation.
        n_block (int): Number of stacked transformation or attention blocks.
        n_embd (int): Width of the hidden or embedding feature dimension.
        n_head (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
        self_loop_add (bool): Whether agents may attend to their own features in the
            communication graph. Defaults to ``True``.
    """

    def __init__(
        self,
        obs_dim: int,
        n_block: int,
        n_embd: int,
        n_head: int,
        n_agent: int,
        self_loop_add: bool = True,
    ) -> None:
        """Construct the layers and configuration for this network.

        Relation-aware observation encoder producing per-agent values and latent
        representations.

        Args:
            obs_dim (int): Number of scalar features in one agent observation.
            n_block (int): Number of stacked transformation or attention blocks.
            n_embd (int): Width of the hidden or embedding feature dimension.
            n_head (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.
            self_loop_add (bool): Whether agents may attend to their own features in the
                communication graph. Defaults to ``True``.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()

        self.obs_encoder = nn.Sequential(
            nn.LayerNorm(obs_dim),
            init_orthogonal(nn.Linear(obs_dim, n_embd), activate=True),
            nn.GELU(),
        )
        self.ln = nn.LayerNorm(n_embd)

        self.blocks = nn.ModuleList(
            [
                commformerGraphTransformerLayer(n_embd, n_embd, n_head, n_agent, self_loop_add)
                for _ in range(n_block)
            ]
        )

        self.head = nn.Sequential(
            init_orthogonal(nn.Linear(n_embd, n_embd), activate=True),
            nn.GELU(),
            nn.LayerNorm(n_embd),
            init_orthogonal(nn.Linear(n_embd, 1)),
        )

    def forward(
        self, obs: Tensor, relation_embed: Tensor, attn_mask: Tensor, dec_agent: bool
    ) -> Tuple[Tensor, Tensor]:
        """Encode observations under relation-aware attention and return per-agent values and
        latent features.

        Args:
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
            relation_embed (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            attn_mask (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.
            dec_agent (bool): Whether the decoder uses independent agent policy heads instead of
                the autoregressive decoder path.

        Returns:
            Tuple[Tensor, Tensor]: Centralized per-agent values and the encoded observation
                representations, in that order.
        """
        obs_embeddings = self.obs_encoder(obs)
        x = self.ln(obs_embeddings)
        x = x.permute(1, 0, 2).contiguous()
        relation = (
            relation_embed.permute(1, 2, 0, 3).contiguous()
            if relation_embed is not None
            else relation_embed
        )
        attn_mask = attn_mask.permute(1, 2, 0).contiguous()
        for layer in self.blocks:
            x = layer(x, relation, attn_mask=attn_mask, dec_agent=dec_agent)
        rep = x.permute(1, 0, 2).contiguous()
        v = self.head(rep)
        return v, rep
