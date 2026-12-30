from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import validate_transformer_dimensions
from pymarlzooplus.utils.updet.updet_images_utils import VISUAL_ENTITIES
from pymarlzooplus.utils.updet.updet_layouts_utils import vector_layouts
from pymarlzooplus.utils.updet.updet_tokens_utils import ObservationTokens, VectorTokens

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames


class updetAgent(nn.Module):
    """UPDeT action values from the local self, visible entities and private memory.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        UPDeT action values from the local self, visible entities and private memory.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The configured transformer dimensions are invalid.
            ValueError: A known scenario and the observed feature dimensions disagree.
        """
        super(updetAgent, self).__init__()
        validate_transformer_dimensions(args, split_heads=False)
        self.args = args

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        embedding = args.transformer_embed_dim
        layouts = vector_layouts(args, input_shape)
        if layouts:
            self.tokenizer = VectorTokens(layouts, input_shape, embedding)
        else:
            objects = ()
            if args.env == "pettingzoo":
                objects = VISUAL_ENTITIES.get(args.env_args["key"], ())
            self.tokenizer = ObservationTokens(input_shape, embedding, objects)

        self.transformer = updetTransformer(
            args.transformer_embed_dim,
            args.transformer_num_heads,
            args.transformer_num_blocks,
            args.transformer_embed_dim,
        )

        # UPDeT (Hu et al., 2021, Sec. 3.3) pairs action groups with entity tokens.
        # The authors' SMAC agent projects the self token to six basic action values.
        # It reuses that projection on each enemy token and averages its six outputs
        # to score the attack on that enemy. This gives 6 + n_enemies Q-values and
        # lets the same weights serve maps with different numbers of enemy slots.
        #
        # Our environments expose a single action group for the acting agent. For
        # example, LBF accepts one LOAD action even when several foods are visible.
        # A separate output per food would have no corresponding action index. We
        # therefore fix the head width to the environment's action count at construction.
        self.q_linear = nn.Linear(args.transformer_embed_dim, args.n_actions)

    def init_hidden(self) -> Tensor:
        """Return zero recurrent state on the same device and dtype as the network parameters.

        Returns:
            Tensor: Zero initial recurrent state on the model device. Controllers expand its
                leading axis to the rollout batch and agent count.
        """
        return self.q_linear.weight.new_zeros(1, self.args.transformer_embed_dim)

    def forward(
        self,
        inputs: Union[Tensor, IndexedFrames],
        hidden_state: Tensor,
        boxes: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Use a fixed action head on the self token and retain only the last token as memory.

        Args:
            inputs: One local observation or frame coordinate per (batch, agent),
                with a singleton token axis.
            hidden_state: Private memory (batch * agents, 1, embedding).
            boxes: Optional local visual records (batch * agents, slots, 5) from replay.

        Returns:
            Action values (batch * agents, actions) and new memory matching hidden_state.
        """
        if self.is_image:
            inputs = self.cnn(inputs)
        if isinstance(self.tokenizer, VectorTokens):
            tokens, valid = self.tokenizer(inputs)
        else:
            tokens, valid = self.tokenizer(inputs, boxes)
        outputs = self.transformer(tokens, hidden_state, valid)

        # Outputs retain the order [self, entities..., memory]. The self token can
        # attend to visible entities and private memory. Masking a food token removes
        # it as an attention key, which can change Q(LOAD) while its action index stays
        # fixed. Supporting targeted attacks would require a stable mapping from each
        # enemy token to its attack index, even when that attack is unavailable.
        q = self.q_linear(outputs[:, 0, :])  # (batch, n_actions)
        h = outputs[:, -1:, :]  # (batch, 1, emb) — recurrent hidden state

        return q, h


class updetSelfAttention(nn.Module):
    """Multi-head self-attention over observation and recurrent-memory tokens.

    Args:
        emb (int): Width of the hidden or embedding feature dimension.
        heads (int): Number of full-width attention heads. Defaults to ``8``.
    """

    def __init__(self, emb: int, heads: int = 8) -> None:
        """Construct the layers and configuration for this network.

        Multi-head self-attention over observation and recurrent-memory tokens.

        Args:
            emb (int): Width of the hidden or embedding feature dimension.
            heads (int): Number of full-width attention heads. Defaults to ``8``.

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

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        """Attend over [batch, tokens, embedding] inputs and merge the attention heads.

        Args:
            x: Embedded features (batch * agents, tokens, embedding).
            valid: Boolean key mask (batch * agents, tokens), including memory.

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

        # Mask keys in every block. An invalid query is never read out or exposed
        # as a key later. Self and memory always provide finite attention candidates.
        dot = dot.view(b, h, t, t).masked_fill(~valid[:, None, None, :], float("-inf"))
        dot = F.softmax(dot.view(b * h, t, t), dim=2)
        out = torch.bmm(dot, values).view(b, h, t, e)
        out = out.transpose(1, 2).contiguous().view(b, t, h * e)
        return self.unifyheads(out)


class updetTransformerBlock(nn.Module):
    """Residual self-attention and feed-forward block with layer normalization.

    Args:
        emb (int): Width of the hidden or embedding feature dimension.
        heads (int): Number of full-width attention heads.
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
            heads (int): Number of full-width attention heads.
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

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        """Apply attention and feed-forward residual updates without changing the token layout.

        Args:
            x: Embedded features (batch * agents, tokens, embedding).
            valid: Boolean key mask (batch * agents, tokens), including memory.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        attended = self.attention(x, valid)
        x = self.norm1(attended + x)
        x = self.do(x)
        fedforward = self.ff(x)
        x = self.norm2(fedforward + x)
        x = self.do(x)
        return x


class updetTransformer(nn.Module):
    """Transform local entity embeddings with one recurrent token shared across timesteps.

    Args:
        emb: Width of each input and recurrent token.
        heads: Attention heads per block.
        depth: Number of stacked transformer blocks.
        output_dim: Width after the final projection.
    """

    def __init__(self, emb: int, heads: int, depth: int, output_dim: int) -> None:
        """Create attention blocks that all use the same observation visibility mask.

        Args:
            emb: Feature width of each token.
            heads: Number of attention heads.
            depth: Number of residual blocks.
            output_dim: Width of each projected output.
        """
        super().__init__()
        self.tblocks = nn.ModuleList(updetTransformerBlock(emb, heads) for _ in range(depth))
        self.toprobs = nn.Linear(emb, output_dim)

    def forward(self, x: Tensor, h: Tensor, valid: Tensor) -> Tensor:
        """Append private memory and propagate the key mask through every layer.

        Args:
            x: Self and local entity embeddings (batch * agents, slots, embedding).
            h: One recurrent token for the same observer rows.
            valid: Boolean visibility (batch * agents, slots) on the input device.

        Returns:
            Projected tokens in input order followed by the updated memory.
        """
        x = torch.cat((x, h), dim=1)
        valid = F.pad(valid, (0, 1), value=True)
        for block in self.tblocks:
            x = block(x, valid)
        return self.toprobs(x)
