"""UPDeT controller converting observations to agent-relative transformer tokens."""

import torch as th
from pymarlzooplus.controllers.basic_controller import basicController


class updetController(basicController):
    """UPDeT controller converting observations to agent-relative transformer tokens.

    The runner calls select_actions during collection; learners call forward or evaluate_actions
    on stored batches. Controller state belongs to the current rollout or recurrent unroll and
    must be initialized at its start.
    """

    def __init__(self, scheme, groups, args):
        """Build the controller from the batch scheme, agent groups, and merged configuration.

        The scheme describes stored tensor shapes; args selects the agent implementation and its
        action-selection behavior.
        """
        assert not args.obs_agent_id, "UPDeTMAC does not support obs_agent_id"
        assert not args.obs_last_action, "UPDeTMAC does not support obs_last_action"
        assert not args.obs_individual_obs, "UPDeTMAC does not support obs_individual_obs"
        super().__init__(scheme, groups, args)

    def forward(self, ep_batch, t, test_mode=False):
        """Evaluate agent-relative observation tokens and retain the transformer memory token.

        Return action values reshaped to [batch, agents, actions].
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        agent_outs, self.hidden_states = self.agent(
            agent_inputs, self.hidden_states.reshape(-1, 1, self.args.transformer_embed_dim)
        )
        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def init_hidden(self, batch_size):
        """Initialize recurrent state for a new batch of episodes before stepping through time."""
        # shape: (batch, n_agents, 1, emb)
        self.hidden_states = (
            self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, 1, -1).clone()
        )

    def _build_inputs(self, batch, t):
        """Create one token sequence per agent, placing its own observation first.

        The remaining agents follow in circular order. Return [batch * agents, agents,
        observation_features].
        """
        bs = batch.batch_size
        n = self.n_agents
        raw_obs = batch["obs"][:, t]  # (bs, n_agents, obs_dim)
        obs_dim = raw_obs.shape[-1]

        # Token = each agent's full observation. For agent i, own obs is placed at index 0
        # (the self-token); other agents fill indices 1..n-1 in circular order.
        agent_idx = th.arange(n, device=raw_obs.device)
        idx = (agent_idx.unsqueeze(1) + agent_idx.unsqueeze(0)) % n  # (n_agents, n_agents)
        return raw_obs[:, idx, :].reshape(bs * n, n, obs_dim)
