from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageEncoder,
    encode_image_inputs,
)
from pymarlzooplus.utils.runtime.config_utils import validate_magic_networks

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


class magicAgent(nn.Module):
    """Recurrent MAGIC policy with two rounds of graph-attention messages.

    The communication graph chooses which edges are present in each round.
    Each round has its own message processor even when both use the same edges.
    The optional message encoder and decoder project the features entering
    and leaving these rounds. The recurrent state itself stays unchanged.
    The controller independently chooses how to recover outputs for learning.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        Only active schedulers and message projections contribute parameters
        to the optimizer and checkpoint. Bypassed projections are identities.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Invalid graph mode, scheduler input, message switch or dimension.
        """
        super(magicAgent, self).__init__()
        validate_magic_networks(args)
        self.args = args
        self.algo_name = args.name
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.hidden_dim = args.hidden_dim
        self.communication_graph_mode: str = args.communication_graph_mode
        self.second_scheduler_input: Optional[str] = None
        self.input_shape = input_shape

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        gat_hidden_dim = args.gat_hidden_dim
        gat_num_heads = args.gat_num_heads
        gat_num_heads_out = args.gat_num_heads_out

        self.obs_encoder = nn.Linear(input_shape, self.hidden_dim)
        self.lstm_cell = nn.LSTMCell(self.hidden_dim, self.hidden_dim)

        # Both processors normalize over the sampled links in the authors'
        # Predator-Prey and Football runs. Traffic Junction and the scheduler's
        # own graph encoder use complete graphs, so softmax already does this.
        learned_graph = self.communication_graph_mode != "complete"
        self.sub_processor1 = magicGraphAttention(
            self.hidden_dim,
            gat_hidden_dim,
            num_heads=gat_num_heads,
            self_loop_type=2,
            average=False,
            normalize=learned_graph,
        )
        self.sub_processor2 = magicGraphAttention(
            gat_hidden_dim * gat_num_heads,
            self.hidden_dim,
            num_heads=gat_num_heads_out,
            self_loop_type=2,
            average=True,
            normalize=learned_graph,
        )

        self.gat_encoder: Optional[magicGraphAttention] = None
        self.sub_scheduler_mlp1: Optional[Module] = None
        self.sub_scheduler_mlp2: Optional[Module] = None
        if self.communication_graph_mode != "complete":
            # The released train_pp_medium.sh enables two independent graphs
            # and overrides main.py's encoder defaults (CORE-Robotics-Lab/MAGIC
            # at 0ad3a61). Its eight 32-wide heads each attend over all agents.
            # The mean gives 32 features per agent, hence 64 per ordered pair.
            # Four 64-wide heads have the same projection matrix size but
            # compute different attention scores and double the pair width.
            gat_encoder_out_dim = args.graph_encoder_output_dim
            self.gat_encoder = magicGraphAttention(
                self.hidden_dim,
                gat_encoder_out_dim,
                num_heads=args.graph_encoder_num_heads,
                self_loop_type=1,
                average=True,
                normalize=False,
            )
            self.sub_scheduler_mlp1 = self._build_scheduler(gat_encoder_out_dim)
            if self.communication_graph_mode == "independent":
                self.second_scheduler_input = args.second_scheduler_input
                # The graph encoder averages its heads, while the first
                # processor concatenates its heads. _build_scheduler takes
                # the width of one agent and pairs receiver and sender itself.
                second_width = (
                    gat_encoder_out_dim
                    if self.second_scheduler_input == "initial_encoding"
                    else gat_hidden_dim * gat_num_heads
                )
                self.sub_scheduler_mlp2 = self._build_scheduler(second_width)

        # Section 4.1 of MAGIC maps the LSTM state to a round-zero message
        # and maps the last round's output back to a feature for both heads.
        # The authors' magic.py at 0ad3a61 gates each map independently.
        # Predator-Prey Hard and Football both reuse one graph, for example,
        # yet only Football projects the initial message. The GAT encoder
        # above scores links and remains active even with message_encoder off.
        # Identity keeps gradients to the preceding layer without adding
        # weights, changing hidden_dim or consuming initialization draws.
        self.message_encoder: Module = (
            nn.Linear(self.hidden_dim, self.hidden_dim) if args.message_encoder else nn.Identity()
        )
        self.message_decoder: Module = (
            nn.Linear(self.hidden_dim, self.hidden_dim) if args.message_decoder else nn.Identity()
        )

        self.action_head = nn.Linear(2 * self.hidden_dim, self.n_actions)
        # The authors' default comm_init="uniform" leaves nn.Linear's initialization
        # intact in both graph reuse modes. Zeroing every scheduler layer would leave
        # its ReLU features at zero and allow only the final biases to learn.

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
        self,
        inputs: Union[Tensor, Sequence[Any]],
        hidden_state: Tuple[Tensor, Tensor],
        graph_noise: Optional[Tensor],
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor], Tuple[Tensor, Tensor]]:
        """Return policy logits, updated LSTM state, and features for the MAGIC critic.

        Communication operates independently within each environment sample. The critic receives
        both recurrent state and the messages produced by graph attention.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            hidden_state (Tuple[Tensor, Tensor]): LSTM hidden and cell states, each with a final
                hidden-feature axis.
            graph_noise: Detached Gumbel draws on the model device with axes
                (batch, scheduler, receiver, sender, edge class). Complete graphs
                supply None. Independent and shared graphs use two and one draws
                respectively for every ordered pair of agents.

        Returns:
            Tuple[Tensor, Tuple[Tensor, Tensor], Tuple[Tensor, Tensor]]: Action logits, updated
                LSTM hidden/cell states, and a pair containing the recurrent features and
                communicated messages consumed by the critic.
        """
        if self.is_image:
            inputs = encode_image_inputs(self.cnn, inputs)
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
            noise = None if graph_noise is None else graph_noise[batch_idx]
            comm_outputs.append(self._communicate(h_batched[batch_idx], noise))
        comm = th.stack(comm_outputs, dim=0)

        features = th.cat([h_batched, comm], dim=-1)
        logits = self.action_head(features)
        hidden_state = (
            h.view(batch_size, n_agents, self.hidden_dim),
            c.view(batch_size, n_agents, self.hidden_dim),
        )
        critic_inputs = (hidden_state[0], comm)

        return logits.view(batch_size * n_agents, -1), hidden_state, critic_inputs

    def _communicate(self, hidden_state: Tensor, graph_noise: Optional[Tensor]) -> Tensor:
        """Run both communication rounds for one environment.

        The first processor and graph encoder receive the same round-zero
        messages, either projected or raw LSTM features. Independent graphs
        use separate MLPs and Gumbel draws. The second MLP sees either the
        shared initial encoding or the first round's aggregated messages.
        In shared mode the exact first adjacency enters both processors. Keeping
        its straight-through derivative lets both rounds train one scheduler.
        Complete mode skips scheduling. Both attention processors still learn
        how strongly to weight each sender, including the receiving agent itself.

        Args:
            hidden_state: Per-agent recurrent features, shaped (agents, hidden).
            graph_noise: Draws shaped (schedulers, agents, agents, 2), or None.

        Returns:
            Tensor: Differentiable final messages shaped (agents, hidden),
            optionally decoded before concatenation with the original LSTM
            features in the action and value heads.

        Raises:
            ValueError: A learned scheduler has no saved Gumbel draws.
        """
        agent_mask = hidden_state.new_ones(self.n_agents, 1)

        comm = self.message_encoder(hidden_state)
        comm = comm * agent_mask

        complete = self._complete_graph(agent_mask)
        if self.communication_graph_mode == "complete":
            adj1 = complete
        else:
            if graph_noise is None:
                raise ValueError("MAGIC learned communication graphs require magic_noise")
            encoded_state = self.gat_encoder(comm, complete)
            adj1 = self._sub_scheduler(
                self.sub_scheduler_mlp1,
                encoded_state,
                agent_mask,
                graph_noise[0],
            )

        comm = F.elu(self.sub_processor1(comm, adj1))
        if self.communication_graph_mode == "independent":
            # MAGIC's descriptions differ here. Equation 4 and Algorithm 1
            # specify all graphs from the initial messages. In the released
            # magic.py at 0ad3a61, encoded_state2 = encoded_state1 even though
            # processor one has already run. Its output affects processor
            # two, but cannot influence the second graph in this default mode.
            #
            # Section 4.1 instead sends m^(1) to BOTH the next scheduler and
            # processor. Feed that post-ELU tensor directly into the pairwise
            # MLP. A second graph encoder would mix the agents again. Keeping
            # m^(1) attached lets the second link decisions train processor
            # one and the first scheduler via its straight-through adjacency.
            # Both modes replay exactly the same two stored noise tensors.
            second_input = (
                encoded_state if self.second_scheduler_input == "initial_encoding" else comm
            )
            adj2 = self._sub_scheduler(
                self.sub_scheduler_mlp2,
                second_input,
                agent_mask,
                graph_noise[1],
            )
        else:
            adj2 = adj1
        comm = self.sub_processor2(comm, adj2)
        comm = comm * agent_mask
        return self.message_decoder(comm)

    def _sub_scheduler(
        self, scheduler: Module, hidden_state: Tensor, agent_mask: Tensor, noise: Tensor
    ) -> Tensor:
        """Reconstruct hard binary edges with a straight-through softmax gradient.

        Args:
            scheduler: Network scoring each ordered pair of agents.
            hidden_state: Per-agent graph encodings or first-round messages
                shaped (N, features), with one row per receiver or sender.
            agent_mask: Active-agent flags shaped (N, 1).
            noise: Stored standard Gumbel samples of shape (N, N, 2).

        Returns:
            Tensor: Masked (N, N) adjacency, differentiable through the soft logits.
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

        # In original mode this computation remains live from action selection to
        # backward(). In replay_noise mode the learner rebuilds it with the same
        # Gumbel draws. The forward value is binary while the backward pass uses
        # the soft probabilities. A detached adjacency alone would lose this path.
        soft = (scheduler(pair_inputs) + noise).softmax(dim=-1)
        hard = th.zeros_like(soft).scatter_(-1, soft.argmax(dim=-1, keepdim=True), 1.0)
        hard_attention = hard - soft.detach() + soft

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
        num_heads (int): Number of independent projections. Defaults to ``1``.
        self_loop_type (int): Configured self-edge handling rule for the graph-attention
            layer. Defaults to ``2``.
        average (bool): Whether to average attention heads instead of concatenating their
            outputs. Defaults to ``False``.
        dropout (float): Probability of dropping an activation or attention weight during
            training. Defaults to ``0.0``.
        negative_slope (float): Leaky-ReLU slope for negative attention scores. Defaults to
            ``0.2``.
        normalize (bool): Renormalize attention after applying learned edges.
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
        normalize: bool = True,
    ) -> None:
        """Construct the layers and configuration for this network.

        Multi-head graph attention with configurable self-loops and head aggregation.

        Args:
            in_features (int): Width of the input feature dimension.
            out_features (int): Width of the output feature dimension.
            num_heads (int): Number of independent projections. Defaults to ``1``.
            self_loop_type (int): Configured self-edge handling rule for the graph-attention
                layer. Defaults to ``2``.
            average (bool): Whether to average attention heads instead of concatenating their
                outputs. Defaults to ``False``.
            dropout (float): Probability of dropping an activation or attention weight during
                training. Defaults to ``0.0``.
            negative_slope (float): Leaky-ReLU slope for negative attention scores. Defaults to
                ``0.2``.
            normalize (bool): Renormalize over sampled edges. Complete graphs use False.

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
        self.normalize = normalize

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
        if self.normalize:
            # Equation 8 leaves a receiver with no senders at 0/0. Follow
            # CORE-Robotics-Lab/MAGIC at 0ad3a61 (gnn_layers.py, GraphAttention).
            # Add epsilon to EACH masked weight before the sum. An empty row
            # now has equal weights 1/N just before the final edge mask. The
            # forward message is still zero, but differentiating that last
            # multiplication sends 1/N of each projected feature back to the
            # corresponding edge. Clamping only the denominator gives zero
            # gradient for every edge of that receiver, starving the scheduler.
            # FP16 rounds 1e-15 to zero, so do this small reduction in FP32.
            weights = attention.float() if attention.dtype == th.float16 else attention
            weights = weights + 1e-15
            weights = weights / weights.sum(dim=1, keepdim=True)
            attention = (weights * adj).to(dtype=attention.dtype)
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
