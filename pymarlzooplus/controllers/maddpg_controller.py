"""Discrete MADDPG controller using Gumbel-Softmax actions and greedy target actions."""

import torch as th
from torch.autograd import Variable
import torch.nn.functional as F

from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY


# This multi-agent controller shares parameters between agents
class maddpgController:
    """Discrete MADDPG controller using Gumbel-Softmax actions and greedy target actions.

    The runner calls select_actions during collection; learners call forward or evaluate_actions
    on stored batches. Controller state belongs to the current rollout or recurrent unroll and
    must be initialized at its start.
    """

    def __init__(self, scheme, groups, args):
        """Build the controller from the batch scheme, agent groups, and merged configuration.

        The scheme describes stored tensor shapes; args selects the agent implementation and its
        action-selection behavior.
        """
        self.n_agents = args.n_agents
        self.args = args
        self.is_image = False  # Image input
        input_shape = self._get_input_shape(scheme)
        self._build_agents(input_shape)
        self.agent_output_type = args.agent_output_type

        self.action_selector = None
        self.hidden_states = None

    def select_actions(self, ep_batch, t_ep, t_env=0, test_mode=False):
        """Sample hard Gumbel-Softmax actions and return their indices with empty runner metadata.

        The current implementation uses this sampling path in both training and evaluation.
        """

        # Just for compatibility
        extra_returns = {}

        # Only select actions for the selected batch elements in bs
        agent_outputs = self.forward(ep_batch, t_ep)
        chosen_actions = gumbel_softmax(agent_outputs, hard=True).argmax(dim=-1)
        return chosen_actions, extra_returns

    def target_actions(self, ep_batch, t_ep):
        """Return greedy one-hot action indicators for target-critic bootstrapping."""
        agent_outputs = self.forward(ep_batch, t_ep)
        return onehot_from_logits(agent_outputs)

    def forward(self, ep_batch, t):
        """Return [batch, agents, actions] policy logits with unavailable actions set to a large
        negative value.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        avail_actions = ep_batch["avail_actions"][:, t]
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)
        agent_outs = agent_outs.view(ep_batch.batch_size, self.n_agents, -1)
        agent_outs[avail_actions == 0] = -1e10
        return agent_outs

    def init_hidden(self, batch_size):
        """Initialize recurrent state for a new batch of episodes before stepping through time."""
        self.hidden_states = (
            self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)
        )  # bav

    def init_hidden_one_agent(self, batch_size):
        """Initialize a single agent's recurrent state for the requested batch size."""
        self.hidden_states = self.agent.init_hidden().unsqueeze(0).expand(batch_size, -1)  # bav

    def parameters(self):
        """Return agent parameters optimized by the learner."""
        return self.agent.parameters()

    def load_state(self, other_mac):
        """Copy agent weights from another controller, as required by target-network updates."""
        self.agent.load_state_dict(other_mac.agent.state_dict())

    def cuda(self):
        """Move the controller's agent network to CUDA."""
        self.agent.cuda()

    def save_models(self, path):
        """Write the agent state dictionary to agent.th in the checkpoint directory."""
        th.save(self.agent.state_dict(), "{}/agent.th".format(path))

    def load_models(self, path):
        """Restore agent weights from agent.th, initially mapping tensors to CPU storage."""
        self.agent.load_state_dict(
            th.load("{}/agent.th".format(path), map_location=lambda storage, loc: storage)
        )

    def _build_agents(self, input_shape):
        """Instantiate the configured agent class with the assembled observation input shape."""
        self.agent = agent_REGISTRY[self.args.agent](input_shape, self.args)

    def _build_inputs(self, batch, t):
        """Assemble per-agent inputs at episode timestep t.

        Optional previous actions are zero at t=0; optional agent IDs distinguish agents sharing
        parameters. Vector observations are concatenated with these features, while
        image-capable paths retain a separate image tensor.
        """
        # Assumes homogenous agents with flat observations.
        # Other MACs might want to, e.g., delegate building inputs to each agent
        bs = batch.batch_size
        inputs = [batch["obs"][:, t]]  # b1av
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])
        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1)
            )

        if self.is_image is False:
            inputs = th.cat([x.reshape(bs * self.n_agents, -1) for x in inputs], dim=1)
        else:
            img_ch, img_h, img_w = inputs[0].shape[2:]
            inputs = [
                inputs[0].reshape(bs * self.n_agents, img_ch, img_h, img_w),
                []
                if len(inputs) == 1
                else th.cat([x.reshape(bs * self.n_agents, -1) for x in inputs[1:]], dim=1),
            ]

        return inputs

    def _get_input_shape(self, scheme):
        """Compute the agent input specification from observations and optional previous actions
        and IDs.

        Vector inputs use a single feature count. Image inputs retain their spatial shape and a
        separate count for additional vector features.
        """
        input_shape = scheme["obs"]["vshape"]
        if isinstance(input_shape, int):  # vector input
            if self.args.obs_last_action:
                input_shape += scheme["actions_onehot"]["vshape"][0]
            if self.args.obs_agent_id:
                input_shape += self.n_agents
        elif isinstance(input_shape, tuple):  # image input
            self.is_image = True
            input_shape = [input_shape, 0]
            if self.args.obs_last_action:
                input_shape[1] += scheme["actions_onehot"]["vshape"][0]
            if self.args.obs_agent_id:
                input_shape[1] += self.n_agents
            input_shape = tuple(input_shape)  # list to tuple

        return input_shape


def onehot_from_logits(logits, eps=0.0):
    """Mark every maximal logit with one and all other entries with zero.

    Tied maxima produce multiple ones. The eps argument is retained by the existing interface
    but is not used.
    """
    # get best (according to current policy) actions in one-hot form
    argmax_acs = (logits == logits.max(-1, keepdim=True)[0]).float()
    return argmax_acs


def sample_gumbel(shape, eps=1e-20, tens_type=th.FloatTensor):
    """Sample from Gumbel(0, 1)"""
    U = Variable(tens_type(*shape).uniform_(), requires_grad=False)
    return -th.log(-th.log(U + eps) + eps)


# modified for PyTorch from https://github.com/ericjang/gumbel-softmax/blob/master/Categorical%20VAE.ipynb
def gumbel_softmax_sample(logits, temperature):
    """Draw a sample from the Gumbel-Softmax distribution"""
    y = logits + sample_gumbel(logits.shape, tens_type=type(logits.data)).to(logits.device)
    return F.softmax(y / temperature, dim=-1)


# modified for PyTorch from https://github.com/ericjang/gumbel-softmax/blob/master/Categorical%20VAE.ipynb
def gumbel_softmax(logits, temperature=1.0, hard=False):
    """Sample from the Gumbel-Softmax distribution and optionally discretize.
    Args:
      logits: [batch_size, n_class] unnormalized log-probs
      temperature: non-negative scalar
      hard: if True, take argmax, but differentiate w.r.t. soft sample y
    Returns:
      [batch_size, n_class] sample from the Gumbel-Softmax distribution.
      If hard=True, then the returned sample will be one-hot, otherwise it will
      be a probability distribution that sums to 1 across classes
    """

    y = gumbel_softmax_sample(logits, temperature)
    if hard:
        y_hard = onehot_from_logits(y)
        # Use discrete actions in the forward pass while backpropagating through the
        # continuous Gumbel-Softmax sample (the straight-through estimator).
        y = (y_hard - y).detach() + y
    return y
