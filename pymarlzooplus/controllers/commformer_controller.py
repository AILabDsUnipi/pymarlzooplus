"""CommFormer controller adapting communication-transformer actions and values to the runner."""

from .basic_controller import basicController


class commformerController(basicController):
    """CommFormer controller adapting communication-transformer actions and values to the runner.

    The runner calls select_actions during collection; learners call forward or evaluate_actions
    on stored batches. Controller state belongs to the current rollout or recurrent unroll and
    must be initialized at its start.
    """

    def __init__(self, scheme, groups, args):
        """Build the controller from the batch scheme, agent groups, and merged configuration.

        The scheme describes stored tensor shapes; args selects the agent implementation and its
        action-selection behavior.
        """

        super().__init__(scheme, groups, args)

        assert not self.args.obs_agent_id, "obs_agent_id must be False for CommFormer"
        assert not self.args.obs_last_action, "obs_last_action must be False for CommFormer"
        assert self.agent_output_type == "pi_logits"
        assert args.action_selector == "soft_policies"

        self.n_agents = args.n_agents
        self.input_shape = self.agent.input_shape
        self.n_actions = args.n_actions
        self.n_embd = args.transformer_embed_dim

    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
        """Return sampled actions and detached behavior log probabilities and values for active
        batch entries.

        ParallelRunner stores the statistics beside the actions so PPO-style updates can compare
        the current policy with the collection policy.
        """
        extra_returns = {}
        values, actions, action_log_probs = self.forward(ep_batch, t_ep, test_mode=test_mode)
        values, actions, action_log_probs = values[bs], actions[bs], action_log_probs[bs]
        extra_returns.update(
            {"log_probs": action_log_probs.clone().detach(), "values": values.clone().detach()}
        )
        return actions, extra_returns

    def forward(self, ep_batch, t, test_mode=False):
        """Build timestep inputs and return (values, actions, action_log_probs) from the
        transformer.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        avail_actions = ep_batch["avail_actions"][:, t]
        values, actions, action_log_probs = self.get_actions(
            ep_batch, t, agent_inputs, avail_actions, test_mode
        )
        return values, actions, action_log_probs

    def get_actions(self, ep_batch, t, obs, available_actions=None, deterministic=False):
        """Reshape inputs to [batch, agents, features] and obtain autoregressive joint actions.

        The agent returns actions first; this controller reorders the result to (values,
        actions, action_log_probs). deterministic selects modal actions instead of sampling.
        """
        obs = obs.reshape(-1, self.n_agents, self.input_shape)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.n_agents, self.n_actions)
        # Keep the agent API intact and reorder its result for the runner-facing
        # controller contract below.
        actions, action_log_probs, values = self.agent.get_actions(
            ep_batch, t, obs, available_actions, deterministic
        )
        return values, actions, action_log_probs

    def get_values(self, obs, available_actions=None):
        """Return critic estimates flattened to [batch * agents, 1] for the supplied observations."""
        obs = obs.reshape(-1, self.n_agents, self.input_shape)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.n_agents, self.n_actions)
        values = self.agent.get_values(obs)
        values = values.view(-1, 1)
        return values

    def evaluate_actions(self, ep_batch, t, steps=0, total_step=0):
        """Evaluate stored actions, flatten both agent outputs, and average their entropy.

        The current agent returns (action_log_probs, values, entropy). This controller preserves
        that positional order despite the local variable names.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        actions = ep_batch["actions"][:, t]
        available_actions = ep_batch["avail_actions"][:, t]
        agent_inputs = agent_inputs.reshape(-1, self.n_agents, self.input_shape)
        actions = actions.reshape(-1, self.n_agents, 1)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.n_agents, self.n_actions)
        values, action_log_probs, entropy = self.agent.evaluate_actions(
            ep_batch, t, agent_inputs, actions, available_actions, steps, total_step
        )
        action_log_probs = action_log_probs.view(-1, 1)
        values = values.view(-1, 1)
        entropy = entropy.view(-1, 1)
        entropy = entropy.mean()
        return values, action_log_probs, entropy

    def init_hidden(self, batch_size):
        """Satisfy the controller interface; this transformer maintains no rollout recurrent state."""
        return
