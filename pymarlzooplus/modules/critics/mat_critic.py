from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import torch as th
import torch.nn as nn
from torch.nn import functional as F

from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class matCritic(nn.Module):
    """MAT transformer critic assembling episode inputs for per-agent value prediction.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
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
        """
        super(matCritic, self).__init__()

        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False

        self.input_shape = self._get_input_shape(scheme)
        if self.is_image:
            self.cnn = TrainableImageEncoder(self.input_shape, args)
            self.input_shape = self.cnn.features_dim + self.input_shape[1]

        self.encoder = matEncoder(
            self.input_shape,
            args.transformer_num_blocks,
            args.transformer_embed_dim,
            args.transformer_num_heads,
            self.n_agents,
        )

    def forward(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tensor:
        """Assemble batch inputs and return per-agent values from the transformer encoder.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Episode fields or prepared on-policy
                minibatch, including the batch_size and max_seq_length metadata required by the
                input builder.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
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
        self, batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tuple[Union[Tensor, List[Tensor]], int, int]:
        """Combine observations, other agents' current actions, and configured auxiliary features.

        The focal agent's current action is masked, and previous actions are shifted with zero
        initialization at t=0. Return inputs and the selected batch/time dimensions.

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
        inputs = []
        # observations
        inputs.append(batch["obs"][:, ts])

        # observation
        if self.args.obs_individual_obs and not self.is_image:
            inputs.append(batch["obs"][:, ts])

        # actions (masked out by agent)
        actions = (
            batch["actions_onehot"][:, ts].view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1)
        )
        agent_mask = 1 - th.eye(self.n_agents, device=batch["device"])
        agent_mask = agent_mask.view(-1, 1).repeat(1, self.n_actions).view(self.n_agents, -1)
        inputs.append(actions * agent_mask.unsqueeze(0).unsqueeze(0))

        # last actions
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(
                    th.zeros_like(batch["actions_onehot"][:, 0:1])
                    .view(bs, max_t, 1, -1)
                    .repeat(1, 1, self.n_agents, 1)
                )
            elif isinstance(t, int):
                inputs.append(
                    batch["actions_onehot"][:, slice(t - 1, t)]
                    .view(bs, max_t, 1, -1)
                    .repeat(1, 1, self.n_agents, 1)
                )
            else:
                last_actions = th.cat(
                    [
                        th.zeros_like(batch["actions_onehot"][:, 0:1]),
                        batch["actions_onehot"][:, :-1],
                    ],
                    dim=1,
                )
                last_actions = last_actions.view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1)
                inputs.append(last_actions)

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
            inputs[1] = th.cat(
                [x.reshape(bs, max_t, self.n_agents, -1) for x in inputs[1:]], dim=-1
            )
            del inputs[2:]
            assert len(inputs) == 2, "length of inputs: {}".format(len(inputs))
        return inputs, bs, max_t

    def _get_input_shape(self, scheme: Dict[str, Dict[str, Any]]) -> Union[int, Tuple[Any, ...]]:
        """Derive network input dimensions from the batch scheme and enabled auxiliary features.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            Union[int, Tuple[Any, ...]]: Flat critic feature width, or image shapes and
                auxiliary-feature widths for the image-capable path.
        """
        # state
        input_shape = scheme["obs"]["vshape"]
        if isinstance(input_shape, int):
            # observation
            if self.args.obs_individual_obs:
                input_shape += scheme["obs"]["vshape"]
            # actions
            input_shape += scheme["actions_onehot"]["vshape"][0] * self.n_agents
            # last action
            if self.args.obs_last_action:
                input_shape += scheme["actions_onehot"]["vshape"][0] * self.n_agents
            # agent id
            if self.args.obs_agent_id:
                input_shape += self.n_agents
        elif isinstance(input_shape, tuple):
            self.is_image = True
            input_shape = [input_shape, 0]
            if self.args.obs_individual_obs:
                input_shape[1] += self.args.cnn_features_dim
            input_shape[1] += scheme["actions_onehot"]["vshape"][0] * self.n_agents
            if self.args.obs_last_action:
                input_shape[1] += scheme["actions_onehot"]["vshape"][0] * self.n_agents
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
            nn.LayerNorm(obs_dim), init_(nn.Linear(obs_dim, n_embd), activate=True), nn.GELU()
        )

        self.ln = nn.LayerNorm(n_embd)
        self.blocks = nn.Sequential(
            *[matEncoderBlock(n_embd, n_head, n_agent) for _ in range(n_block)]
        )
        self.head = nn.Sequential(
            init_(nn.Linear(n_embd, n_embd), activate=True),
            nn.GELU(),
            nn.LayerNorm(n_embd),
            init_(nn.Linear(n_embd, 1)),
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
            init_(nn.Linear(n_embd, 1 * n_embd), activate=True),
            nn.GELU(),
            init_(nn.Linear(1 * n_embd, n_embd)),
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
        self.key = init_(nn.Linear(n_embd, n_embd))
        self.query = init_(nn.Linear(n_embd, n_embd))
        self.value = init_(nn.Linear(n_embd, n_embd))
        # output projection
        self.proj = init_(nn.Linear(n_embd, n_embd))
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
        att = F.softmax(att, dim=-1)

        y = att @ v  # (B, nh, L, L) x (B, nh, L, hs) -> (B, nh, L, hs)
        y = (
            y.transpose(1, 2).contiguous().view(B, L, D)
        )  # re-assemble all head outputs side by side

        # output projection
        y = self.proj(y)
        return y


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


def init_(m: Module, gain: float = 0.01, activate: bool = False) -> Module:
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
    return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain=gain)
