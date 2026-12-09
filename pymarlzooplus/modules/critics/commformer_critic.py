from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from pymarlzooplus.modules.agents.commformer_agent import (
    commformerGraphTransformerLayer,
)
from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class commformerCritic(nn.Module):
    """CommFormer value encoder with separately optimized communication-edge parameters.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        CommFormer value encoder with separately optimized communication-edge parameters.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()
        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        self.input_shape = self._get_input_shape(scheme)
        if isinstance(self.input_shape, tuple):
            self.cnn = TrainableImageEncoder((self.input_shape, 0), args)
            self.input_shape = self.cnn.features_dim
            self.is_image = True
        self.n_block = args.transformer_num_blocks
        self.n_embd = args.transformer_embed_dim
        self.n_head = args.transformer_num_heads
        self.warmup = args.communication_graph_warmup_steps
        self.post_stable = args.freeze_communication_graph
        self.post_ratio = args.communication_graph_freeze_fraction
        self.dec_agent = args.use_decentralized_actor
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
            steps (Optional[int]): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``None``.
            total_step (Optional[int]): Current or total environment-step budget used to
                schedule communication-graph learning. Defaults to ``None``.
            deterministic (bool): Whether to choose the highest-probability action or exact
                graph instead of sampling. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor]: Centralized values, encoded observations,
                sampled communication relations, and relation embeddings, in that order.
        """
        inputs, bs, max_t = self._build_inputs(batch, t)
        inputs = inputs.reshape(-1, self.n_agents, self.input_shape)

        relations = self.edge_return(exact=deterministic, steps=steps, total_step=total_step)
        relations = relations.unsqueeze(0)
        relations_embed = self.edges_embed(relations.long()).repeat(inputs.size(0), 1, 1, 1)

        v, obs_rep = self.encoder(inputs, relations_embed, relations, dec_agent=self.dec_agent)

        return v, obs_rep, relations, relations_embed

    def edge_return(
        self,
        exact: bool = False,
        topk: int = -1,
        steps: Optional[int] = None,
        total_step: Optional[int] = None,
    ) -> Tensor:
        """Construct the current communication graph from learned edge scores.

        Warmup uses raw scores. Later updates use sampled or deterministic top-k edges with
        straight-through gradients; an explicit topk overrides the default edge count.

        Args:
            exact (bool): Whether to return the discrete communication adjacency rather than its
                learned scores. Defaults to ``False``.
            topk (int): Number of entries retained along the selected dimension when
                constructing a sparse graph or sample. Defaults to ``-1``.
            steps (Optional[int]): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``None``.
            total_step (Optional[int]): Current or total environment-step budget used to
                schedule communication-graph learning. Defaults to ``None``.

        Returns:
            Tensor: Communication adjacency, pairwise relation features, or visibility mask
                aligned with sender and receiver agent axes.
        """
        # Warmup and post-stable logic
        if steps is not None:
            if steps <= self.warmup:
                return self.edges
            if (
                self.post_stable
                and total_step is not None
                and steps > int(self.post_ratio * total_step)
            ):
                exact = True

        edges = self.edges
        if not exact:
            relations = gumbel_softmax_topk(
                edges, topk=max(int(self.n_agents * 0.4), 1), hard=True, dim=-1
            )
        else:
            y_soft = edges.softmax(dim=-1)
            index = edges.topk(k=max(int(self.n_agents * 0.4), 1), dim=-1)[1]
            relations = torch.zeros_like(edges).scatter_(-1, index, 1.0)
            relations = relations - y_soft.detach() + y_soft

        if topk != -1:
            y_soft = edges.softmax(dim=-1)
            index = edges.topk(k=topk, dim=-1)[1]
            relations = torch.zeros_like(edges).scatter_(-1, index, 1.0)
            relations = relations - y_soft.detach() + y_soft

        return relations

    def _build_inputs(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tuple[Union[Tensor, List[Tensor]], int, int]:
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
            Tuple[Union[Tensor, List[Tensor]], int, int]: Critic input features, batch size, and
                number of selected time positions. Image inputs remain separate from appended
                scalar features until encoding.
        """
        bs = batch["batch_size"]
        max_t = batch["max_seq_length"] if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)

        if self.is_image:
            # Preserve B, T, and agent ordering before the graph transformer consumes tokens.
            return self.cnn(batch["obs"][:, ts]), bs, max_t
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
            nn.LayerNorm(obs_dim), self.init_(nn.Linear(obs_dim, n_embd), activate=True), nn.GELU()
        )
        self.ln = nn.LayerNorm(n_embd)

        self.blocks = nn.ModuleList(
            [
                commformerGraphTransformerLayer(n_embd, n_embd, n_head, n_agent, self_loop_add)
                for _ in range(n_block)
            ]
        )

        self.head = nn.Sequential(
            self.init_(nn.Linear(n_embd, n_embd), activate=True),
            nn.GELU(),
            nn.LayerNorm(n_embd),
            self.init_(nn.Linear(n_embd, 1)),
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
        Tensor: Sample a differentiable top-k graph mask using Gumbel-perturbed logits.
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
