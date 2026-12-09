from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


class magicAgent(nn.Module):
    """MAGIC recurrent policy with learned communication graphs and graph-attention messages.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        MAGIC recurrent policy with learned communication graphs and graph-attention messages.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(magicAgent, self).__init__()
        self.args = args
        self.algo_name = args.name
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.hidden_dim = args.hidden_dim
        self.input_shape = input_shape

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        assert self.is_image is False, "MAGIC does not support image obs for the time being!"

        if not isinstance(input_shape, int):
            raise ValueError(
                "MAGIC currently supports vector observations only in this integration."
            )

        gat_hidden_dim = args.gat_hidden_dim
        gat_num_heads = args.gat_num_heads
        gat_num_heads_out = args.gat_num_heads_out

        self.obs_encoder = nn.Linear(input_shape, self.hidden_dim)
        self.lstm_cell = nn.LSTMCell(self.hidden_dim, self.hidden_dim)

        self.sub_processor1 = magicGraphAttention(
            self.hidden_dim,
            gat_hidden_dim,
            num_heads=gat_num_heads,
            self_loop_type=2,
            average=False,
        )
        self.sub_processor2 = magicGraphAttention(
            gat_hidden_dim * gat_num_heads,
            self.hidden_dim,
            num_heads=gat_num_heads_out,
            self_loop_type=2,
            average=True,
        )

        gat_encoder_out_dim = args.graph_encoder_output_dim
        self.gat_encoder = magicGraphAttention(
            self.hidden_dim,
            gat_encoder_out_dim,
            num_heads=args.graph_encoder_num_heads,
            self_loop_type=1,
            average=True,
        )
        self.sub_scheduler_mlp1 = self._build_scheduler(gat_encoder_out_dim)
        self.sub_scheduler_mlp2 = self._build_scheduler(gat_encoder_out_dim)
        self.message_encoder = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.message_decoder = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.action_head = nn.Linear(2 * self.hidden_dim, self.n_actions)
        self._zero_init_communication()

    def _build_scheduler(self, input_dim: int) -> Module:
        """Build a pairwise network producing two logits for whether agents communicate.

        Args:
            input_dim (int): Width of the input feature dimension.

        Returns:
            Module: Pairwise-edge scoring network mapping concatenated agent features to two
                edge logits.
        """
        hidden_dim = max(input_dim // 2, 1)
        return nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def _zero_init_communication(self) -> None:
        """Zero-initialize the communication modules selected by this configuration.

        Returns:
            None: No value is returned.
        """
        nn.init.zeros_(self.message_encoder.weight)
        nn.init.zeros_(self.message_decoder.weight)
        self.sub_scheduler_mlp1.apply(self._zero_init_linear)
        self.sub_scheduler_mlp2.apply(self._zero_init_linear)

    @staticmethod
    def _zero_init_linear(module: Module) -> None:
        """Set linear-layer weights and biases to zero when visiting communication modules.

        Args:
            module (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.

        Returns:
            None: No value is returned.
        """
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def init_hidden(self) -> Tuple[Tensor, Tensor]:
        """Return separate zero hidden and cell states for the LSTM observation encoder.

        Returns:
            Tuple[Tensor, Tensor]: Zero LSTM hidden and cell states, each shaped (1,
                hidden_dim), on the model device.
        """
        return (
            self.obs_encoder.weight.new(1, self.hidden_dim).zero_(),
            self.obs_encoder.weight.new(1, self.hidden_dim).zero_(),
        )

    def forward(
        self, inputs: Union[Tensor, Sequence[Any]], hidden_state: Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor], Tuple[Tensor, Tensor]]:
        """Return policy logits, updated LSTM state, and features for the MAGIC critic.

        Communication operates independently within each environment sample. The critic receives
        both recurrent state and the messages produced by graph attention.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            hidden_state (Tuple[Tensor, Tensor]): LSTM hidden and cell states, each with a final
                hidden-feature axis.

        Returns:
            Tuple[Tensor, Tuple[Tensor, Tensor], Tuple[Tensor, Tensor]]: Action logits, updated
                LSTM hidden/cell states, and a pair containing the recurrent features and
                communicated messages consumed by the critic.
        """
        batch_size = hidden_state[0].shape[0]
        if inputs.dim() == 2:
            inputs = inputs.view(batch_size, self.n_agents, -1)
        _, n_agents, _ = inputs.shape
        assert n_agents == self.n_agents, f"'n_agents': {n_agents}"

        encoded_obs = self.obs_encoder(inputs).reshape(batch_size * n_agents, self.hidden_dim)
        h, c = hidden_state
        h = h.reshape(batch_size * n_agents, self.hidden_dim)
        c = c.reshape(batch_size * n_agents, self.hidden_dim)
        h, c = self.lstm_cell(encoded_obs, (h, c))

        h_batched = h.view(batch_size, n_agents, self.hidden_dim)
        comm_outputs = []
        for batch_idx in range(batch_size):
            comm_outputs.append(self._communicate(h_batched[batch_idx]))
        comm = th.stack(comm_outputs, dim=0)

        features = th.cat([h_batched, comm], dim=-1)
        logits = self.action_head(features)
        hidden_state = (
            h.view(batch_size, n_agents, self.hidden_dim),
            c.view(batch_size, n_agents, self.hidden_dim),
        )
        critic_inputs = (hidden_state[0], comm)

        return logits.view(batch_size * n_agents, -1), hidden_state, critic_inputs

    def _communicate(self, hidden_state: Tensor) -> Tensor:
        """Encode messages, apply the configured graph-attention communication rounds, and decode
        the result.

        Args:
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.

        Returns:
            Tensor: Projected features, communication messages, or selected adjacency values on
                the input device, with the dimensions specified by the projection or graph
                operation.
        """
        agent_mask = hidden_state.new_ones(self.n_agents, 1)

        comm = self.message_encoder(hidden_state)
        comm = comm * agent_mask

        encoded_state = self.gat_encoder(comm, self._complete_graph(agent_mask))
        adj1 = self._sub_scheduler(self.sub_scheduler_mlp1, encoded_state, agent_mask)

        comm = F.elu(self.sub_processor1(comm, adj1))
        adj2 = self._sub_scheduler(self.sub_scheduler_mlp2, encoded_state, agent_mask)

        comm = self.sub_processor2(comm, adj2)
        comm = comm * agent_mask
        return self.message_decoder(comm)

    def _sub_scheduler(self, scheduler: Module, hidden_state: Tensor, agent_mask: Tensor) -> Tensor:
        """Sample a differentiable pairwise communication graph and apply the active-agent mask.

        Args:
            scheduler (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.
            agent_mask (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.

        Returns:
            Tensor: Projected features, communication messages, or selected adjacency values on
                the input device, with the dimensions specified by the projection or graph
                operation.
        """
        n_agents = self.n_agents
        hidden_dim = hidden_state.size(-1)
        pair_inputs = th.cat(
            [
                hidden_state.repeat(1, n_agents).view(n_agents * n_agents, -1),
                hidden_state.repeat(n_agents, 1),
            ],
            dim=1,
        ).view(n_agents, n_agents, 2 * hidden_dim)

        hard_attention = F.gumbel_softmax(scheduler(pair_inputs), hard=True, dim=-1)

        adj = hard_attention[:, :, 1]
        agent_mask = agent_mask.expand(n_agents, n_agents)
        return adj * agent_mask * agent_mask.transpose(0, 1)

    def _complete_graph(self, agent_mask: Tensor) -> Tensor:
        """Construct the complete communication adjacency matrix restricted to active agents.

        Args:
            agent_mask (Tensor): Communication adjacency, pairwise relation features, or
                visibility mask aligned with sender and receiver agent axes.

        Returns:
            Tensor: Projected features, communication messages, or selected adjacency values on
                the input device, with the dimensions specified by the projection or graph
                operation.
        """
        n_agents = self.n_agents
        adj = agent_mask.new_ones(n_agents, n_agents)
        agent_mask = agent_mask.expand(n_agents, n_agents)
        return adj * agent_mask * agent_mask.transpose(0, 1)


class magicGraphAttention(nn.Module):
    """Multi-head graph attention with configurable self-loops and head aggregation.

    Args:
        in_features (int): Width of the input feature dimension.
        out_features (int): Width of the output feature dimension.
        num_heads (int): Number of attention heads; the embedding width must split evenly
            across heads. Defaults to ``1``.
        self_loop_type (int): Configured self-edge handling rule for the graph-attention
            layer. Defaults to ``2``.
        average (bool): Whether to average attention heads instead of concatenating their
            outputs. Defaults to ``False``.
        dropout (float): Probability of dropping an activation or attention weight during
            training. Defaults to ``0.0``.
        negative_slope (float): Leaky-ReLU slope for negative attention scores. Defaults to
            ``0.2``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 1,
        self_loop_type: int = 2,
        average: bool = False,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ) -> None:
        """Construct the layers and configuration for this network.

        Multi-head graph attention with configurable self-loops and head aggregation.

        Args:
            in_features (int): Width of the input feature dimension.
            out_features (int): Width of the output feature dimension.
            num_heads (int): Number of attention heads; the embedding width must split evenly
                across heads. Defaults to ``1``.
            self_loop_type (int): Configured self-edge handling rule for the graph-attention
                layer. Defaults to ``2``.
            average (bool): Whether to average attention heads instead of concatenating their
                outputs. Defaults to ``False``.
            dropout (float): Probability of dropping an activation or attention weight during
                training. Defaults to ``0.0``.
            negative_slope (float): Leaky-ReLU slope for negative attention scores. Defaults to
                ``0.2``.

        Returns:
            None: Initializes the instance in place.
        """
        super(magicGraphAttention, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.self_loop_type = self_loop_type
        self.average = average
        self.dropout = dropout

        self.W = nn.Parameter(th.zeros(in_features, num_heads * out_features))
        self.a_i = nn.Parameter(th.zeros(num_heads, out_features, 1))
        self.a_j = nn.Parameter(th.zeros(num_heads, out_features, 1))
        bias_dim = out_features if average else num_heads * out_features
        self.bias = nn.Parameter(th.zeros(bias_dim))
        self.leakyrelu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the layer's learnable projections with its configured weight and bias
        initialization.

        Returns:
            None: No value is returned.
        """
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.W.data, gain=gain)
        nn.init.xavier_normal_(self.a_i.data, gain=gain)
        nn.init.xavier_normal_(self.a_j.data, gain=gain)
        nn.init.zeros_(self.bias.data)

    def forward(self, inputs: Union[Tensor, Sequence[Any]], adj: Tensor) -> Tensor:
        """Aggregate neighbor features using normalized attention restricted by adj.

        Self-loop settings modify the graph before attention; output heads are averaged or
        concatenated according to the layer configuration.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            adj (Tensor): Communication adjacency, pairwise relation features, or visibility
                mask aligned with sender and receiver agent axes.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """
        h = th.mm(inputs, self.W).view(-1, self.num_heads, self.out_features)
        n_agents = h.size(0)
        device = inputs.device
        dtype = inputs.dtype

        eye = th.eye(n_agents, device=device, dtype=dtype)
        ones = th.ones(n_agents, n_agents, device=device, dtype=dtype)
        adj = adj.to(device=device, dtype=dtype)
        if self.self_loop_type == 0:
            adj = adj * (ones - eye)
        elif self.self_loop_type == 1:
            adj = eye + adj * (ones - eye)

        coeffs = []
        for head in range(self.num_heads):
            coeff_i = th.mm(h[:, head, :], self.a_i[head])
            coeff_j = th.mm(h[:, head, :], self.a_j[head])
            coeffs.append(
                (
                    coeff_i.expand(n_agents, n_agents)
                    + coeff_j.transpose(0, 1).expand(n_agents, n_agents)
                ).unsqueeze(-1)
            )
        e = self.leakyrelu(th.cat(coeffs, dim=-1))

        adj = adj.unsqueeze(-1).expand(n_agents, n_agents, self.num_heads)
        attention = F.softmax(e * adj, dim=1) * adj
        denom = attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        attention = attention / denom
        attention = attention * adj
        attention = F.dropout(attention, self.dropout, training=self.training)

        outputs = []
        for head in range(self.num_heads):
            outputs.append(th.matmul(attention[:, :, head], h[:, head, :]))
        if self.average:
            output = th.mean(th.stack(outputs, dim=-1), dim=-1)
        else:
            output = th.cat(outputs, dim=-1)

        output = output + self.bias
        return output
