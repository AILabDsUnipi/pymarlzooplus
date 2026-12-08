"""MAGIC recurrent policy with learned communication graphs and graph-attention messages.

Multi-head graph attention with configurable self-loops and head aggregation.
"""

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder


class magicAgent(nn.Module):
    """MAGIC recurrent policy with learned communication graphs and graph-attention messages."""

    def __init__(self, input_shape, args):
        """Construct the layers and configuration for this network.

        MAGIC recurrent policy with learned communication graphs and graph-attention messages.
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

    def _build_scheduler(self, input_dim):
        """Build a pairwise network producing two logits for whether agents communicate."""
        hidden_dim = max(input_dim // 2, 1)
        return nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def _zero_init_communication(self):
        """Zero-initialize the communication modules selected by this configuration."""
        nn.init.zeros_(self.message_encoder.weight)
        nn.init.zeros_(self.message_decoder.weight)
        self.sub_scheduler_mlp1.apply(self._zero_init_linear)
        self.sub_scheduler_mlp2.apply(self._zero_init_linear)

    @staticmethod
    def _zero_init_linear(module):
        """Set linear-layer weights and biases to zero when visiting communication modules."""
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def init_hidden(self):
        """Return separate zero hidden and cell states for the LSTM observation encoder."""
        return (
            self.obs_encoder.weight.new(1, self.hidden_dim).zero_(),
            self.obs_encoder.weight.new(1, self.hidden_dim).zero_(),
        )

    def forward(self, inputs, hidden_state):
        """Return policy logits, updated LSTM state, and features for the MAGIC critic.

        Communication operates independently within each environment sample. The critic receives
        both recurrent state and the messages produced by graph attention.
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

    def _communicate(self, hidden_state):
        """Encode messages, apply the configured graph-attention communication rounds, and decode
        the result.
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

    def _sub_scheduler(self, scheduler, hidden_state, agent_mask):
        """Sample a differentiable pairwise communication graph and apply the active-agent mask."""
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

    def _complete_graph(self, agent_mask):
        """Construct the complete communication adjacency matrix restricted to active agents."""
        n_agents = self.n_agents
        adj = agent_mask.new_ones(n_agents, n_agents)
        agent_mask = agent_mask.expand(n_agents, n_agents)
        return adj * agent_mask * agent_mask.transpose(0, 1)


class magicGraphAttention(nn.Module):
    """Multi-head graph attention with configurable self-loops and head aggregation."""

    def __init__(
        self,
        in_features,
        out_features,
        num_heads=1,
        self_loop_type=2,
        average=False,
        dropout=0.0,
        negative_slope=0.2,
    ):
        """Construct the layers and configuration for this network.

        Multi-head graph attention with configurable self-loops and head aggregation.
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

    def reset_parameters(self):
        """Initialize the layer's learnable projections with its configured weight and bias
        initialization.
        """
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.W.data, gain=gain)
        nn.init.xavier_normal_(self.a_i.data, gain=gain)
        nn.init.xavier_normal_(self.a_j.data, gain=gain)
        nn.init.zeros_(self.bias.data)

    def forward(self, inputs, adj):
        """Aggregate neighbor features using normalized attention restricted by adj.

        Self-loop settings modify the graph before attention; output heads are averaged or
        concatenated according to the layer configuration.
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
