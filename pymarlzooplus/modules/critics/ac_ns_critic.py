"""Independent local value networks, one per agent."""

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from pymarlzooplus.modules.critics.mlp_critic import mlpCritic


class acNonSharedCritic(nn.Module):
    """Independent local value networks, one per agent."""

    def __init__(self, scheme, args):
        """Construct the layers and configuration for this network.

        Independent local value networks, one per agent.
        """
        super(acNonSharedCritic, self).__init__()

        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        input_shape = self._get_input_shape(scheme)
        self.output_type = "v"

        # Set up network layers
        self.critics = [mlpCritic(input_shape, args, 1) for _ in range(self.n_agents)]

    def forward(self, batch, t=None):
        """Return per-agent scalar value estimates for one timestep or the full episode batch.

        A supplied t retains a singleton time dimension; t=None evaluates all stored timesteps,
        including the final bootstrap slot.
        """
        inputs, bs, max_t = self._build_inputs(batch, t=t)
        qs = []
        for i in range(self.n_agents):
            if self.is_image:
                agent_inputs = [inputs[:, :, i].view(bs, max_t, 1, *inputs.shape[3:])]
            else:
                agent_inputs = inputs[:, :, i]

            q = self.critics[i](agent_inputs)
            qs.append(q.view(bs, max_t, 1, -1))

        q = th.cat(qs, dim=2)

        return q

    def _build_inputs(self, batch, t=None):
        """Assemble local observations for one timestep or the full episode.

        Keep batch and time axes and return (inputs, batch_size, selected_timesteps). Image
        features remain separate until the forward pass encodes them.
        """
        bs = batch.batch_size
        max_t = batch.max_seq_length if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)
        inputs = batch["obs"][:, ts]

        return inputs, bs, max_t

    def _get_input_shape(self, scheme):
        """Derive network input dimensions from the batch scheme and enabled auxiliary features."""
        # observations
        input_shape = scheme["obs"]["vshape"]

        if isinstance(input_shape, tuple):  # image input
            # Change the number of agents to 1 for compatibility with the way that CNN infer the input shape
            input_shape = ([1, *input_shape],)
            self.is_image = True

        return input_shape

    def parameters(self):
        """Return parameters from every independent critic for joint optimizer construction."""
        params = list(self.critics[0].parameters())
        for i in range(1, self.n_agents):
            params += list(self.critics[i].parameters())
        return params

    def state_dict(self):
        """Return one state dictionary per independent critic, preserving agent order."""
        return [a.state_dict() for a in self.critics]

    def load_state_dict(self, state_dict):
        """Restore each independent critic from the corresponding state dictionary."""
        for i, a in enumerate(self.critics):
            a.load_state_dict(state_dict[i])

    def cuda(self):
        """Move each independently stored network to the requested CUDA device."""
        for c in self.critics:
            c.cuda()
