"""ICES controller maintaining separate extrinsic and intrinsic recurrent action-value networks."""

import torch as th
import numpy as np

from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY
from .basic_controller import basicController


# This multi-agent controller shares parameters between agents
class icesController(basicController):
    """ICES controller maintaining separate extrinsic and intrinsic recurrent action-value
    networks.

    The runner calls select_actions during collection; learners call forward or evaluate_actions
    on stored batches. Controller state belongs to the current rollout or recurrent unroll and
    must be initialized at its start.
    """

    def __init__(self, scheme, groups, args):
        """Build the controller from the batch scheme, agent groups, and merged configuration.

        The scheme describes stored tensor shapes; args selects the agent implementation and its
        action-selection behavior.
        """
        super(icesController, self).__init__(scheme, groups, args)

        self.t_max = args.t_max
        self.int_ratio = args.intrinsic_action_prob_start
        self.int_finish = args.intrinsic_action_prob_finish

    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
        """Mix extrinsic action selection with the scheduled intrinsic exploration policy.

        Evaluation sets the intrinsic mixing ratio to zero. Return actions and training
        diagnostics, including intrinsic entropy and the current mixing ratio.
        """
        # Only select actions for the selected batch elements in bs
        avail_actions = ep_batch["avail_actions"][:, t_ep]
        qvals = self.forward(ep_batch, t_ep, test_mode=test_mode)
        int_qvals = self.int_forward(ep_batch, t_ep, test_mode=test_mode)

        if test_mode:
            # Evaluation disables the learned intrinsic exploration mixture; the
            # action selector still applies its own configured evaluation behavior.
            int_ratio = 0.0
            log_info = {}
        else:
            int_ratio = self.int_ratio * (1.0 - t_env / self.t_max)
            int_ratio = max(int_ratio, self.int_finish)

        chosen_actions, int_entropy = self.action_selector.select_action(
            qvals[bs],
            avail_actions[bs],
            t_env,
            test_mode=test_mode,
            int_agent_inputs=int_qvals[bs],
            int_ratio=int_ratio,
        )
        if not test_mode:
            log_info = {
                "ext_value_estimation_m": qvals.detach().mean().item(),
                "ext_value_estimation_v": qvals.detach().var().item(),
                "int_entropy": int_entropy.detach().mean().item(),
                "int_ratio": int_ratio,
            }
        return chosen_actions, log_info

    def forward(self, ep_batch, t, test_mode=False):
        """Return extrinsic action values [batch, agents, actions] and retain extrinsic recurrent
        state.
        """
        if test_mode:
            self.agent.eval()

        agent_inputs = self._build_inputs(ep_batch, t)
        agent_inputs = agent_inputs.reshape(ep_batch.batch_size * self.n_agents, -1)
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)
        self.hidden_states = self.hidden_states.reshape(ep_batch.batch_size, self.n_agents, -1)

        return agent_outs.reshape(ep_batch.batch_size, self.n_agents, -1)

    def int_forward(self, ep_batch, t, test_mode=False):
        """Return intrinsic action values [batch, agents, actions] using a separate recurrent
        state.

        Intrinsic inputs additionally contain the global state for the exploration policy.
        """
        if test_mode:
            self.int_agent.eval()

        agent_inputs = self._build_int_inputs(ep_batch, t)
        agent_inputs = agent_inputs.reshape(ep_batch.batch_size * self.n_agents, -1)
        int_agent_outs, self.int_hidden_states = self.int_agent(
            agent_inputs, self.int_hidden_states
        )
        self.int_hidden_states = self.int_hidden_states.reshape(
            ep_batch.batch_size, self.n_agents, -1
        )

        return int_agent_outs.reshape(ep_batch.batch_size, self.n_agents, -1)

    def init_hidden(self, batch_size):
        """Initialize recurrent state for a new batch of episodes before stepping through time."""
        self.hidden_states = self.agent.init_hidden()
        self.int_hidden_states = self.int_agent.init_hidden()
        if self.hidden_states is not None:
            self.hidden_states = self.hidden_states.unsqueeze(0).expand(
                batch_size, self.n_agents, -1
            )  # bav
        if self.int_hidden_states is not None:
            self.int_hidden_states = self.int_hidden_states.unsqueeze(0).expand(
                batch_size, self.n_agents, -1
            )  # bav

    def int_parameters(self):
        """Return only the intrinsic agent parameters for its separate optimizer."""
        return self.int_agent.parameters()

    def load_state(self, other_mac):
        """Copy both extrinsic and intrinsic agent weights from another ICES controller."""
        self.agent.load_state_dict(other_mac.agent.state_dict())
        self.int_agent.load_state_dict(other_mac.int_agent.state_dict())

    def cuda(self):
        """Move both extrinsic and intrinsic agents to CUDA."""
        self.agent.cuda()
        self.int_agent.cuda()

    def save_models(self, path):
        """Save the extrinsic and intrinsic state dictionaries as agent.th and int_agent.th."""
        th.save(self.agent.state_dict(), "{}/agent.th".format(path))
        th.save(self.int_agent.state_dict(), "{}/int_agent.th".format(path))

    def load_models(self, path):
        """Restore both extrinsic and intrinsic agent state dictionaries from the checkpoint."""
        self.agent.load_state_dict(
            th.load("{}/agent.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.int_agent.load_state_dict(
            th.load(
                "{}/int_agent.th".format(path),
                map_location=lambda storage, loc: storage,
            )
        )

    def _build_agents(self, input_shape):
        """Build extrinsic and intrinsic agents; append global-state features to the intrinsic
        input width.
        """
        self.agent = agent_REGISTRY[self.args.agent](input_shape, self.args)
        self.int_agent = agent_REGISTRY[self.args.agent](
            input_shape + int(np.prod(self.args.state_shape)), self.args
        )

    def _build_int_inputs(self, batch, t):
        """Concatenate local observations, repeated global state, and optional previous actions and
        IDs.
        """
        # Assumes homogenous agents with flat observations.
        # Other MACs might want to e.g. delegate building inputs to each agent
        bs = batch.batch_size
        inputs = []
        inputs.append(batch["obs"][:, t])  # b1av
        inputs.append(batch["state"][:, t][:, None, :].expand(-1, self.n_agents, -1))
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])
        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1)
            )

        inputs = th.cat([x.reshape(bs, self.n_agents, -1) for x in inputs], dim=-1)
        return inputs

    def _build_inputs(self, batch, t):
        """Assemble per-agent inputs at episode timestep t.

        Optional previous actions are zero at t=0; optional agent IDs distinguish agents sharing
        parameters. Vector observations are concatenated with these features, while
        image-capable paths retain a separate image tensor.
        """

        bs = batch.batch_size
        inputs = []

        # 1. Append raw observations
        inputs.append(batch["obs"][:, t])

        # 2. Append agent actions history
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])

        # 3. Append Agent ID
        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1)
            )

        inputs = th.cat([x.reshape(bs, self.n_agents, -1) for x in inputs], dim=-1)
        return inputs
