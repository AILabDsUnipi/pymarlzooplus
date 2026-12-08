"""Register and adapt cooperative Box Pushing environments to PyMARL runners."""

import random
from typing import Tuple, Any, Dict, List
import os

import gymnasium as gym
from gymnasium.utils.step_api_compatibility import step_api_compatibility
from gymnasium.wrappers import TimeLimit as GymTimeLimit
from gymnasium import register
import numpy as np

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv


class TimeLimitBP(GymTimeLimit):
    """Box Pushing time-limit adapter for legacy Gym step results."""

    def __init__(self, env, max_episode_steps=None):
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Box Pushing time-limit adapter for legacy Gym step results.
        """
        super().__init__(env, max_episode_steps=max_episode_steps)

        assert max_episode_steps is not None, "'max_episode_steps' is None!"
        self._max_episode_steps = max_episode_steps
        self._elapsed_steps = None

    def step(self, actions) -> Tuple[Any, List[float], bool, Dict[str, Any]]:
        """Advance the underlying environment and end the episode when its step budget is
        exhausted.

        Normalize the legacy Gym step result while retaining this adapter's existing termination
        and information conventions.
        """
        assert self._elapsed_steps is not None, "Cannot call env.step() before calling reset()"

        observations, rewards, done, info = step_api_compatibility(
            self.env.step(actions), output_truncation_bool=False
        )

        # Fix done
        if isinstance(done, (list, tuple)):
            done = all(done)
        else:
            assert isinstance(done, (bool, int))
            if isinstance(done, int):
                done = bool(done)  # From int to bool

        self._elapsed_steps += 1
        info = {"TimeLimit.truncated": False}

        if self._elapsed_steps >= self._max_episode_steps:
            done = True

        return observations, rewards, done, info


class _BoxPushingWrapper(MultiAgentEnv):
    """PyMARL adapter for cooperative Box Pushing with concatenated observation state."""

    def __init__(self, key, seed=1, time_limit=500, render=False, **kwargs):
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        PyMARL adapter for cooperative Box Pushing with concatenated observation state.
        """

        super().__init__()

        # Check time_limit validity
        assert isinstance(time_limit, int), (
            f"Invalid time_limit type: {type(time_limit)}, 'time_limit': {time_limit}, is not 'int'!"
        )

        # Fix kwargs, since the environment defines this arg as 'terminate_step'
        kwargs["terminate_step"] = time_limit

        self.key = key
        self._seed = seed
        self.render_bool = render

        # Gymnasium registration
        self.gym_registration()

        # Keep the original environment
        self.original_env = gym.make(f"{key}", **kwargs)

        # Set the seed
        if hasattr(self.original_env.unwrapped, "seed"):
            self._seed = self.original_env.unwrapped.seed(self._seed)
        else:
            raise AttributeError(
                f"'seed' attribute not found in the Box Pushing environment with key: {key}"
            )

        # Get the timelimit
        if hasattr(self.original_env.unwrapped, "terminate_step"):
            self.episode_limit = self.original_env.unwrapped.terminate_step
        else:
            raise AttributeError(
                f"'terminate_step' attribute not found in the Box Pushing environment with key: {key}"
            )

        # TimeLimit wrapper
        self._env = TimeLimitBP(self.original_env, max_episode_steps=self.episode_limit)

        # Get the number of agents
        if hasattr(self.original_env.unwrapped, "n_agent"):
            self.n_agents = self.original_env.unwrapped.n_agent
            # Check if there are only 2 agents
            assert self.n_agents == 2
        else:
            raise AttributeError(
                f"'n_agents' attribute not found in the Box Pushing environment with key: {key}"
            )

        # Define the observation space
        if hasattr(self._env.observation_space, "n"):
            self._obs_size = self._env.observation_space.n
        else:
            raise AttributeError(
                f"'n' attribute not found in the observation space of the Box Pushing environment with key: {key}"
            )

        # Define the action space
        if hasattr(self._env.action_space, "n"):
            self.action_space = self._env.action_space.n
        else:
            raise AttributeError(
                f"'n' attribute not found in the action space of the Box Pushing environment with key: {key}"
            )

        # Placeholders
        self._obs = None
        self._info = {"TimeLimit.truncated": False}
        self.internal_print_info = None

        # Check the consistency between the 'render_bool' and the display capabilities of the machine
        self.render_capable = True
        if self.render_bool is True and "DISPLAY" not in os.environ:
            self.render_bool = False
            self.internal_print_info = (
                "\n\n###########################################################"
                "\nThe 'render' is set to 'False' due to the lack of display capabilities!"
                "\n###########################################################\n"
            )
            self.render_capable = False

        # Check if obs_size is the same for every agent
        if hasattr(self.original_env.unwrapped, "obs_size"):
            assert all(
                [self._obs_size == obs_size for obs_size in self.original_env.unwrapped.obs_size]
            )
        else:
            raise AttributeError(
                f"'obs_size' attribute not found in the Box Pushing environment with key: {key}"
            )
        if hasattr(self.original_env.unwrapped, "n_action"):
            # Check if n_action is the same for every agent
            assert all(
                [self.action_space == n_action for n_action in self.original_env.unwrapped.n_action]
            )
        else:
            raise AttributeError(
                f"'n_action' attribute not found in the Box Pushing environment with key: {key}"
            )

    @staticmethod
    def gym_registration():
        """Register the supported size/observation variants with Gym before constructing an
        environment.
        """
        register(
            id="BoxPushing-6x6-2a-v0",
            entry_point="pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py.environment:BoxPushing",
            kwargs={"n_agent": 2, "grid_dim": [6, 6]},
        )

    def get_print_info(self):
        """Return the environment description used in experiment logging."""
        print_info = self.internal_print_info

        # Clear the internal print info
        self.internal_print_info = None

        return print_info

    def step(self, actions):
        """Apply joint actions and return (team_reward, done, info).

        Refresh cached observations for subsequent get_obs/get_state calls. Rewards are
        converted to the cooperative scalar interface expected by PyMARL runners.
        """

        if self.render_bool is True:
            self.render()

        # From torch.tensor to int
        actions = [int(a) for a in actions]

        # Make the environment step
        self._obs, rewards, done, info = self._env.step(actions)
        # From numpy to tuple
        self._obs = tuple(self._obs)

        # Add all rewards together. 'rewards' is a list
        rewards = sum(rewards)

        return float(rewards), done, {}

    def get_obs(self):
        """Return the current observations in the environment's agent order."""
        return self._obs

    def get_obs_agent(self, agent_id):
        """Return the current observation for the selected agent."""
        raise self._obs[agent_id]

    def get_obs_size(self):
        """Return the observation feature dimension or image shape advertised to the runner."""
        return self._obs_size

    def get_state(self):
        """Concatenate current agent observations into the centralized float32 state vector."""
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self):
        """Return the centralized state dimensions used when allocating episode batches."""
        return self.n_agents * self._obs_size

    def get_avail_actions(self):
        """Return action-availability masks for all agents in their established order."""
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)
        return avail_actions

    def get_avail_agent_actions(self, agent_id):
        """Return a binary mask of actions supported by the selected agent."""
        return self.action_space * [1]  # 1 indicates availability of actions

    def get_total_actions(self):
        """Return the common action-space width exposed to the controller."""
        return int(self.action_space)

    def sample_actions(self):
        """Sample an action for each agent using this adapter's action representation."""
        return random.choices(range(0, self.get_total_actions()), k=self.n_agents)

    def reset(self, seed=None):
        """Reset the underlying environment and refresh cached observations.

        Return (observations, centralized_state), applying the adapter's existing seed handling
        when seed is supplied.
        """

        # Control seed
        if seed is not None:
            if hasattr(self.original_env.unwrapped, "seed"):
                self._seed = self.original_env.unwrapped.seed(seed)
            else:
                raise AttributeError(
                    f"'seed' attribute not found in the Box Pushing environment with key: {self.key}"
                )

        self._obs, _ = self._env.reset()
        # From numpy to tuple
        self._obs = tuple(self._obs)

        return self.get_obs(), self.get_state()

    def get_info(self):
        """Return information retained from the latest environment interaction."""
        return self._info

    def get_n_agents(self):
        """Return the number of agents exposed by this environment."""
        return self.n_agents

    def render(self):
        """Render the current environment state through the underlying environment."""
        if self.render_capable is True:
            try:
                self._env.render()
            except (Exception, SystemExit) as e:
                self.internal_print_info = (
                    "\n\n###########################################################"
                    f"\nError during rendering: \n\n{e}"
                    f"\n\nRendering will be disabled to continue the training."
                    "\n###########################################################\n"
                )
                self.render_capable = False

    def close(self):
        """Release the underlying environment and any rendering resources."""
        self._env.close()

    def seed(self):
        """Call the underlying seed method without an explicit seed, or raise if it is unavailable."""
        if hasattr(self.original_env.unwrapped, "seed"):
            return self.original_env.unwrapped.seed()
        else:
            raise AttributeError(
                f"'seed' attribute not found in the Box Pushing environment with key: {self.key}"
            )

    def save_replay(self):
        """Satisfy the runner replay interface; this adapter does not write a replay."""
        pass

    @staticmethod
    def get_stats():
        """Return environment-specific episode statistics; these adapters expose an empty
        dictionary.
        """
        return {}
