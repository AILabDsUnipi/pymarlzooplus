from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor


class updetAgent(nn.Module):
    """UPDeT action-value network using a self-observation token and a recurrent memory token.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    # Adapted from the original UPDeT (SMAC) for gymma environments (LBF, RWARE, MPE).
    #
    # What was removed vs. the original and why:
    #   - Policy decoupling (separate heads for ally/enemy/self actions): pymarlzoo+ envs have
    #     homogeneous agents with a shared, fixed action space and no opponent agents, so
    #     per-entity action heads are meaningless.
    #   - ally_num / enemy_num inputs: entity counts are not needed, the number of tokens
    #     is derived automatically as obs_dim // token_dim.
    #   - Aggregation (mean-pool) forward: the paper shows Aggregation Transformer < GRU,
    #     so we use the self-token output only.
    #   - PRESERVE and ABANDON (paper §4.2): these modes carry entity token representations
    #     across timesteps. Dropped because pymarlzoo+ envs use a flat obs vector with no explicit
    #     entity structure that benefits from per-entity recurrence — the single recurrent
    #     hidden-state token (index -1) is sufficient.
    #
    # What we keep:
    #   - Self-token output: after attention, token[0] (the agent's own token) aggregates
    #     context from all other tokens and is passed through a linear layer to produce Q-values.
    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        UPDeT action-value network using a self-observation token and a recurrent memory token.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(updetAgent, self).__init__()
        self.args = args

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        self.transformer = updetTransformer(
            input_shape,
            args.transformer_embed_dim,
            args.transformer_num_heads,
            args.transformer_num_blocks,
            args.transformer_embed_dim,
        )
        self.q_linear = nn.Linear(args.transformer_embed_dim, args.n_actions)

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero initial recurrent state on the model device. Controllers expand its
                leading axis to the rollout batch and agent count.
        """
        return self.transformer.token_embedding.weight.new(
            1, self.args.transformer_embed_dim
        ).zero_()

    def forward(
        self, inputs: Union[Tensor, Sequence[Any]], hidden_state: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Return Q-values from the first observation token and next memory from the last token.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.

        Returns:
            Tuple[Tensor, Tensor]: Per-action outputs and updated recurrent hidden state. Action
                outputs have a final n_actions axis; the hidden state has a final hidden_dim or
                transformer embedding axis.
        """
        if self.is_image:
            # Each token keeps the same agent observation as in the vector implementation.
            inputs = self.cnn(inputs)
        outputs, _ = self.transformer.forward(inputs, hidden_state)

        # Self token (index 0) is enriched via attention over all entity tokens.
        q = self.q_linear(outputs[:, 0, :])  # (batch, n_actions)
        h = outputs[:, -1:, :]  # (batch, 1, emb) — recurrent hidden state

        return q, h


class updetSelfAttention(nn.Module):
    """Multi-head self-attention over observation and recurrent-memory tokens.

    Args:
        emb (int): Width of the hidden or embedding feature dimension.
        heads (int): Number of attention heads; the embedding width must split evenly across
            heads. Defaults to ``8``.
    """

    def __init__(self, emb: int, heads: int = 8) -> None:
        """Construct the layers and configuration for this network.

        Multi-head self-attention over observation and recurrent-memory tokens.

        Args:
            emb (int): Width of the hidden or embedding feature dimension.
            heads (int): Number of attention heads; the embedding width must split evenly across
                heads. Defaults to ``8``.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()
        self.emb = emb
        self.heads = heads
        self.tokeys = nn.Linear(emb, emb * heads, bias=False)
        self.toqueries = nn.Linear(emb, emb * heads, bias=False)
        self.tovalues = nn.Linear(emb, emb * heads, bias=False)
        self.unifyheads = nn.Linear(heads * emb, emb)

    def forward(self, x: Tensor) -> Tensor:
        """Attend over [batch, tokens, embedding] inputs and merge the attention heads.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        b, t, e = x.size()
        h = self.heads
        keys = self.tokeys(x).view(b, t, h, e)
        queries = self.toqueries(x).view(b, t, h, e)
        values = self.tovalues(x).view(b, t, h, e)

        keys = keys.transpose(1, 2).contiguous().view(b * h, t, e)
        queries = queries.transpose(1, 2).contiguous().view(b * h, t, e)
        values = values.transpose(1, 2).contiguous().view(b * h, t, e)

        queries = queries / (e ** (1 / 4))
        keys = keys / (e ** (1 / 4))

        dot = torch.bmm(queries, keys.transpose(1, 2))
        assert dot.size() == (b * h, t, t)

        dot = F.softmax(dot, dim=2)
        out = torch.bmm(dot, values).view(b, h, t, e)
        out = out.transpose(1, 2).contiguous().view(b, t, h * e)
        return self.unifyheads(out)


class updetTransformerBlock(nn.Module):
    """Residual self-attention and feed-forward block with layer normalization.

    Args:
        emb (int): Width of the hidden or embedding feature dimension.
        heads (int): Number of attention heads; the embedding width must split evenly across
            heads.
        ff_hidden_mult (int): Multiplier converting the embedding width to the transformer
            feed-forward hidden width. Defaults to ``4``.
        dropout (float): Probability of dropping an activation or attention weight during
            training. Defaults to ``0.0``.
    """

    def __init__(self, emb: int, heads: int, ff_hidden_mult: int = 4, dropout: float = 0.0) -> None:
        """Construct the layers and configuration for this network.

        Residual self-attention and feed-forward block with layer normalization.

        Args:
            emb (int): Width of the hidden or embedding feature dimension.
            heads (int): Number of attention heads; the embedding width must split evenly across
                heads.
            ff_hidden_mult (int): Multiplier converting the embedding width to the transformer
                feed-forward hidden width. Defaults to ``4``.
            dropout (float): Probability of dropping an activation or attention weight during
                training. Defaults to ``0.0``.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()
        self.attention = updetSelfAttention(emb, heads=heads)
        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)
        self.ff = nn.Sequential(
            nn.Linear(emb, ff_hidden_mult * emb), nn.ReLU(), nn.Linear(ff_hidden_mult * emb, emb)
        )
        self.do = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Apply attention and feed-forward residual updates without changing the token layout.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        attended = self.attention(x)
        x = self.norm1(attended + x)
        x = self.do(x)
        fedforward = self.ff(x)
        x = self.norm2(fedforward + x)
        x = self.do(x)
        return x


class updetTransformer(nn.Module):
    """Token encoder that appends the previous memory and transforms the full sequence.

    Args:
        input_dim (int): Width of the input feature dimension.
        emb (int): Width of the hidden or embedding feature dimension.
        heads (int): Number of attention heads; the embedding width must split evenly across
            heads.
        depth (int): Number of stacked transformation or attention blocks.
        output_dim (int): Width of the output feature dimension.
    """

    def __init__(self, input_dim: int, emb: int, heads: int, depth: int, output_dim: int) -> None:
        """Construct the layers and configuration for this network.

        Token encoder that appends the previous memory and transforms the full sequence.

        Args:
            input_dim (int): Width of the input feature dimension.
            emb (int): Width of the hidden or embedding feature dimension.
            heads (int): Number of attention heads; the embedding width must split evenly across
                heads.
            depth (int): Number of stacked transformation or attention blocks.
            output_dim (int): Width of the output feature dimension.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()
        self.num_tokens = output_dim
        self.token_embedding = nn.Linear(input_dim, emb)
        tblocks = [updetTransformerBlock(emb=emb, heads=heads) for _ in range(depth)]
        self.tblocks = nn.Sequential(*tblocks)
        self.toprobs = nn.Linear(emb, output_dim)

    def forward(self, x: Tensor, h: Tensor) -> Tuple[Tensor, Tensor]:
        """Append hidden token h to embedded observations and return transformed outputs and the
        input tokens.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.
            h (Tensor): Recurrent hidden state carried from the previous step.

        Returns:
            Tuple[Tensor, Tensor]: Transformed token predictions and the embedded input tokens
                (including the appended memory token), in that order.
        """
        tokens = self.token_embedding(x)
        # The final token carries temporal memory; observation tokens provide the
        # current inter-agent context. The controller stores only the new memory token.
        tokens = torch.cat((tokens, h), 1)
        b, t, e = tokens.size()
        x = self.tblocks(tokens)
        x = self.toprobs(x.view(b * t, e)).view(b, t, self.num_tokens)
        return x, tokens
