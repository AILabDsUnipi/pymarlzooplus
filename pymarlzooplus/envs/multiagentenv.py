"""Abstract environment interface consumed by episode and parallel runners."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


class MultiAgentEnv(object):
    """Common environment contract for PyMARL runners.

    Implementations expose per-agent observations, centralized state, available-action masks,
    and a team-reward step result. get_env_info supplies the dimensions used to allocate
    EpisodeBatch tensors.
    """

    def __init__(self):
        """Initialize the abstract interface; concrete environments own their runtime state."""
        self.episode_limit = None
        self.n_agents = None

    def step(self, actions):
        """Advance one joint action and return (team_reward, terminated, info).

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_obs(self):
        """Return the current observations in the environment's agent order.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_obs_agent(self, agent_id):
        """Return the current observation for the selected agent.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_obs_size(self):
        """Return the observation feature dimension or image shape advertised to the runner.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_state(self):
        """Return the centralized state used by value mixers and centralized critics.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_state_size(self):
        """Return the centralized state dimensions used when allocating episode batches.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_avail_actions(self):
        """Return action-availability masks for all agents in their established order.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_avail_agent_actions(self, agent_id):
        """Return a binary mask of actions supported by the selected agent.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_total_actions(self):
        """Return the common action-space width exposed to the controller.

        The base interface raises NotImplementedError.
        """
        # TODO: This is only suitable for a discrete 1 dimensional action space for each agent
        raise NotImplementedError

    def reset(self):
        """Start a new episode and return initial observations and centralized state.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def render(self):
        """Render the current environment state through the underlying environment.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def close(self):
        """Release the underlying environment and any rendering resources.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def seed(self):
        """Provide the concrete environment's seeding interface.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def save_replay(self):
        """Satisfy the runner replay interface; this adapter does not write a replay.

        The base interface raises NotImplementedError.
        """
        raise NotImplementedError

    def get_env_info(self):
        """Collect observation/state shapes, action count, agent count, and episode limit for batch
        setup.
        """
        env_info = {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": self.get_total_actions(),
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
        }
        return env_info
