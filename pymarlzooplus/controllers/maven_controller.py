# Code based on: https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/controllers/noise_controller.py

"""MAVEN controller conditioning recurrent policies on an episode-level latent variable."""

from pymarlzooplus.controllers.basic_controller import basicController
import torch as th


# This multi-agent controller shares parameters between agents
class mavenController(basicController):
    """MAVEN controller conditioning recurrent policies on an episode-level latent variable.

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

    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
        """Select available actions for batch indices bs at episode timestep t_ep.

        The selector uses t_env for exploration scheduling. Return (actions, extra_returns); the
        empty metadata dictionary preserves the runner interface when no behavior-policy
        statistics are needed.
        """
        extra_returns = {}

        # Only select actions for the selected batch elements in bs
        avail_actions = ep_batch["avail_actions"][:, t_ep]
        agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode)
        chosen_actions = self.action_selector.select_action(
            agent_outputs[bs], avail_actions[bs], t_env, test_mode=test_mode
        )

        return chosen_actions, extra_returns

    def forward(self, ep_batch, t, test_mode=False):
        """Evaluate agent outputs conditioned on the latent noise stored at the episode's first
        timestep.

        The same latent is reused through the episode to preserve temporally coherent
        exploration. Policy-logit paths also apply the configured training epsilon floor.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        avail_actions = ep_batch["avail_actions"][:, t]
        noise_vector = ep_batch["noise"][:, 0]
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states, noise_vector)

        # Softmax the agent outputs if they're policy logits
        if self.agent_output_type == "pi_logits":
            if self.mask_before_softmax is True:
                # Make the logits for unavailable actions very negative to minimise their effect on the softmax
                reshaped_avail_actions = avail_actions.reshape(
                    ep_batch.batch_size * self.n_agents, -1
                )
                agent_outs[reshaped_avail_actions == 0] = -1e10
            agent_outs = th.nn.functional.softmax(agent_outs, dim=-1)

            if not test_mode:
                # Epsilon floor
                epsilon_action_num = agent_outs.size(-1)
                if self.mask_before_softmax is True:
                    # With probability epsilon, we will pick an available action uniformly
                    epsilon_action_num = reshaped_avail_actions.sum(dim=1, keepdim=True).float()
                agent_outs = (1 - self.action_selector.epsilon) * agent_outs + th.ones_like(
                    agent_outs
                ) * self.action_selector.epsilon / epsilon_action_num
                if self.mask_before_softmax is True:
                    # Zero out the unavailable actions
                    agent_outs[reshaped_avail_actions == 0] = 0.0

        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def init_hidden(self, batch_size):
        """Initialize recurrent state for a new batch of episodes before stepping through time."""
        self.hidden_states = (
            self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)
        )
