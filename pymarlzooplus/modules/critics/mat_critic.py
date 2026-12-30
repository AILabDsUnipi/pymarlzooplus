from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch as th
import torch.nn as nn
from torch.nn import functional as F

from pymarlzooplus.utils.media.image_encoder_utils import (
    IndexedFrames,
    TrainableImageEncoder,
    select_frame_steps,
)
from pymarlzooplus.utils.runtime.config_utils import (
    validate_transformer_dimensions,
    validate_transformer_input,
)
from pymarlzooplus.utils.torch_utils import init_orthogonal

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class matCritic(nn.Module):
    """Centralized MAT value critic using observations available before action selection.

    The encoder attends across agents' observation tokens and predicts one scalar
    baseline per agent. Inputs contain observations and enabled auxiliary features,
    with no columns reserved for current actions. Encoder and optimizer checkpoints
    from the previous wider input layout cannot be loaded directly.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.

    Attributes:
        encoder (matEncoder): Owned transformer and scalar value head, trained by the
            learner's joint actor/critic optimizer.
        cnn (TrainableImageEncoder): Owned image encoder, present only for pixel observations.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        MAT transformer critic assembling episode inputs for per-agent value prediction.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Invalid transformer dimensions or a constant input after LayerNorm.
        """
        super(matCritic, self).__init__()
        validate_transformer_dimensions(args, split_heads=True)

        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False

        self.input_shape = self._get_input_shape(scheme)
        if self.is_image:
            self.cnn = TrainableImageEncoder(self.input_shape, args)
            self.input_shape = self.cnn.features_dim + self.input_shape[1]

        # A second copy of a scalar is still constant across coordinates.
        # Count the original observation once, plus any distinct ID columns.
        width = self.cnn.features_dim if self.is_image else scheme["obs"]["vshape"]
        if args.obs_agent_id:
            width += self.n_agents
        validate_transformer_input(width, mat_dec=True)

        self.encoder = matEncoder(
            self.input_shape,
            args.transformer_num_blocks,
            args.transformer_embed_dim,
            args.transformer_num_heads,
            self.n_agents,
        )

    def forward(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        t: Optional[int] = None,
    ) -> Tensor:
        """Assemble batch inputs and return per-agent values from the transformer encoder.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Episode fields or prepared on-policy
                minibatch, including the batch_size and max_seq_length metadata required by the
                input builder.
            t (Optional[int]): Episode timestep; None selects every stored observation,
                including final bootstrap observations and padding. Defaults to ``None``.

        Returns:
            Tensor: Values shaped (batch * selected_timesteps, agents, 1). Gradients
            flow through the encoder and optional CNN; current actions have no gradient
            path. The learner masks padding and true termination, retaining the final
            pre-reset observation's value for time-limit bootstrapping.
        """
        inputs, bs, max_t = self._build_inputs(batch, t=t)
        if self.is_image:
            features = self.cnn(inputs[0])
            # Match the vector critic's optional repeated local observation without
            # duplicating pixel storage or running the same CNN twice.
            observations = [features, features] if self.args.obs_individual_obs else [features]
            inputs = th.cat([*observations, inputs[1]], dim=-1)
        inputs = inputs.reshape(-1, self.n_agents, self.input_shape)

        v_loc = self.encoder(inputs)

        return v_loc

    def _build_inputs(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        t: Optional[int] = None,
    ) -> Tuple[Union[Tensor, List[Union[Tensor, IndexedFrames]]], int, int]:
        """Combine joint observations with configured features available before acting.

        Current actions, previous actions, and placeholder columns are excluded. MAT-DEC
        validation and the controller require obs_last_action=False. Agent IDs and repeated
        local observations follow their settings.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Episode fields or prepared on-policy
                minibatch, with obs, device, batch_size and max_seq_length. Observations
                have batch, time and agent axes followed by features, CHW pixels
                or replay coordinates. No action fields are required or read.
            t (Optional[int]): Episode timestep, or None for the full stored sequence.

        Returns:
            Critic inputs, batch size and selected step count. Dense or indexed
            frames stay separate from the optional scalar features until encoding.
            With no scalar features their tensor has shape (batch, steps, agents, 0).
        """
        bs = batch["batch_size"]
        max_t = batch["max_seq_length"] if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)
        obs = batch["obs"]
        inputs = [select_frame_steps(obs, ts) if self.is_image else obs[:, ts]]
        if self.args.obs_individual_obs and not self.is_image:
            inputs.append(batch["obs"][:, ts])

        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch["device"])
                .unsqueeze(0)
                .unsqueeze(0)
                .expand(bs, max_t, -1, -1)
            )

        if self.is_image is False:
            inputs = th.cat([x.reshape(bs, max_t, self.n_agents, -1) for x in inputs], dim=-1)
        else:
            scalar_inputs = [x.reshape(bs, max_t, self.n_agents, -1) for x in inputs[1:]]
            if scalar_inputs:
                scalars = th.cat(scalar_inputs, dim=-1)
            else:
                # A zero-width tensor keeps the image/scalar pair without adding features.
                pixels = obs.pixels if isinstance(obs, IndexedFrames) else obs
                scalars = pixels.new_empty((bs, max_t, self.n_agents, 0))
            inputs = [inputs[0], scalars]
        return inputs, bs, max_t

    def _get_input_shape(self, scheme: Dict[str, Dict[str, Any]]) -> Union[int, Tuple[Any, ...]]:
        """Derive network input dimensions from the batch scheme and enabled auxiliary features.

        Count only observation features and enabled auxiliary features. All action
        dimensions are excluded from both the vector and image encoder layouts.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            Union[int, Tuple[Any, ...]]: Flat critic feature width, or image shapes and
                auxiliary-feature widths for the image-capable path.
        """
        # local observation tokens; the encoder supplies centralized attention
        input_shape = scheme["obs"]["vshape"]
        if isinstance(input_shape, int):
            # observation
            if self.args.obs_individual_obs:
                input_shape += scheme["obs"]["vshape"]
            # agent id
            if self.args.obs_agent_id:
                input_shape += self.n_agents
        elif isinstance(input_shape, tuple):
            self.is_image = True
            input_shape = [input_shape, 0]
            if self.args.obs_individual_obs:
                input_shape[1] += self.args.cnn_features_dim
            if self.args.obs_agent_id:
                input_shape[1] += self.n_agents
            input_shape = tuple(input_shape)
        return input_shape


class matEncoder(nn.Module):
    """Observation encoder with transformer blocks and a per-agent scalar value head.

    Args:
        obs_dim (int): Number of scalar features in one agent observation.
        n_block (int): Number of stacked transformation or attention blocks.
        n_embd (int): Width of the hidden or embedding feature dimension.
        n_head (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
    """

    def __init__(self, obs_dim: int, n_block: int, n_embd: int, n_head: int, n_agent: int) -> None:
        """Construct the layers and configuration for this network.

        Observation encoder with transformer blocks and a per-agent scalar value head.

        Args:
            obs_dim (int): Number of scalar features in one agent observation.
            n_block (int): Number of stacked transformation or attention blocks.
            n_embd (int): Width of the hidden or embedding feature dimension.
            n_head (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.

        Returns:
            None: Initializes the instance in place.
        """
        super(matEncoder, self).__init__()

        self.obs_dim = obs_dim
        self.n_embd = n_embd
        self.n_agent = n_agent

        self.obs_encoder = nn.Sequential(
            nn.LayerNorm(obs_dim),
            init_orthogonal(nn.Linear(obs_dim, n_embd), activate=True),
            nn.GELU(),
        )

        self.ln = nn.LayerNorm(n_embd)
        self.blocks = nn.Sequential(
            *[matEncoderBlock(n_embd, n_head, n_agent) for _ in range(n_block)]
        )
        self.head = nn.Sequential(
            init_orthogonal(nn.Linear(n_embd, n_embd), activate=True),
            nn.GELU(),
            nn.LayerNorm(n_embd),
            init_orthogonal(nn.Linear(n_embd, 1)),
        )

    def forward(self, obs: Tensor) -> Tensor:
        """Embed observations, attend across agents, and predict a scalar value for each agent.

        Args:
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
        """
        # obs: (batch, n_agent, obs_dim)
        obs_embeddings = self.obs_encoder(obs)
        x = obs_embeddings

        rep = self.blocks(self.ln(x))
        v_loc = self.head(rep)

        return v_loc


class matEncoderBlock(nn.Module):
    """Residual self-attention and feed-forward block for centralized value features.

    Args:
        n_embd (int): Width of the hidden or embedding feature dimension.
        n_head (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
    """

    def __init__(self, n_embd: int, n_head: int, n_agent: int) -> None:
        """Construct the layers and configuration for this network.

        Residual self-attention and feed-forward block for centralized value features.

        Args:
            n_embd (int): Width of the hidden or embedding feature dimension.
            n_head (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.

        Returns:
            None: Initializes the instance in place.
        """
        super(matEncoderBlock, self).__init__()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        # self.attn = SelfAttention(n_embd, n_head, n_agent, masked=True)
        self.attn = matSelfAttention(n_embd, n_head, n_agent, masked=False)
        self.mlp = nn.Sequential(
            init_orthogonal(nn.Linear(n_embd, 1 * n_embd), activate=True),
            nn.GELU(),
            init_orthogonal(nn.Linear(1 * n_embd, n_embd)),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply self-attention and feed-forward residual updates with layer normalization.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
        """
        x = self.ln1(x + self.attn(x, x, x))
        x = self.ln2(x + self.mlp(x))
        return x


class matSelfAttention(nn.Module):
    """Multi-head scaled dot-product attention with optional causal masking.

    Args:
        n_embd (int): Width of the hidden or embedding feature dimension.
        n_head (int): Number of attention heads; the embedding width must split evenly
            across heads.
        n_agent (int): Number of agents represented by the joint input or environment.
        masked (bool): Whether attention masks future agent tokens to preserve
            autoregressive action generation. Defaults to ``False``.
    """

    def __init__(self, n_embd: int, n_head: int, n_agent: int, masked: bool = False) -> None:
        """Construct the layers and configuration for this network.

        Multi-head scaled dot-product attention with optional causal masking.

        Args:
            n_embd (int): Width of the hidden or embedding feature dimension.
            n_head (int): Number of attention heads; the embedding width must split evenly
                across heads.
            n_agent (int): Number of agents represented by the joint input or environment.
            masked (bool): Whether attention masks future agent tokens to preserve
                autoregressive action generation. Defaults to ``False``.

        Returns:
            None: Initializes the instance in place.
        """
        super(matSelfAttention, self).__init__()

        assert n_embd % n_head == 0
        self.masked = masked
        self.n_head = n_head
        # key, query, value projections for all heads
        self.key = init_orthogonal(nn.Linear(n_embd, n_embd))
        self.query = init_orthogonal(nn.Linear(n_embd, n_embd))
        self.value = init_orthogonal(nn.Linear(n_embd, n_embd))
        # output projection
        self.proj = init_orthogonal(nn.Linear(n_embd, n_embd))
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer(
            "mask", th.tril(th.ones(n_agent + 1, n_agent + 1)).view(1, 1, n_agent + 1, n_agent + 1)
        )

        self.att_bp = None

    def forward(self, key: Tensor, value: Tensor, query: Tensor) -> Tensor:
        r"""Return scaled dot-product attention over [batch, agents, embedding] inputs.

        When masked is enabled, the causal mask prevents a token from attending to later tokens.

        .. math::

            \operatorname{Attn}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k}+M)V

        d_k is the per-head key width. M suppresses disallowed connections before normalization.
        Projections, relation terms, head recombination, and optional dropout follow the
        layer-specific implementation below.

        Args:
            key (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.
            value (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.
            query (Tensor): Query, key, value, or combined features projected along the final
                embedding dimension.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
        """
        B, L, D = query.size()

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = (
            self.key(key).view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        )  # (B, nh, L, hs)
        q = (
            self.query(query).view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        )  # (B, nh, L, hs)
        v = (
            self.value(value).view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        )  # (B, nh, L, hs)

        # causal attention: (B, nh, L, hs) x (B, nh, hs, L) -> (B, nh, L, L)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))

        # self.att_bp = F.softmax(att, dim=-1)

        if self.masked:
            att = att.masked_fill(self.mask[:, :, :L, :L] == 0, float("-inf"))
        # Normalize each query over key agents, producing weights (B, heads, N, N).
        # Multiplication by v then averages value features across permitted agents;
        # masking is optional, so the centralized encoder can attend bidirectionally.
        att = F.softmax(att, dim=-1)

        y = att @ v  # (B, nh, L, L) x (B, nh, L, hs) -> (B, nh, L, hs)
        y = (
            y.transpose(1, 2).contiguous().view(B, L, D)
        )  # re-assemble all head outputs side by side

        # output projection
        y = self.proj(y)
        return y
