"""Adapt Pressure Plate joint rewards and episode termination to PyMARL runners."""

import random
import os
from typing import Tuple, Any, Dict, List

import numpy as np
import gymnasium as gym
from gymnasium.utils.step_api_compatibility import step_api_compatibility
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv


class TimeLimitPressurePlate(GymTimeLimit):
    """Pressure Plate time limit ending all agents when the step budget is reached."""

    def __init__(self, env, max_episode_steps=None):
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Pressure Plate time limit ending all agents when the step budget is reached.
        """
        super().__init__(env, max_episode_steps=max_episode_steps)

        assert max_episode_steps is not None, "'max_episode_steps' is None!"
        self._max_episode_steps = max_episode_steps
        self._elapsed_steps = None

    def step(self, action) -> Tuple[Any, List[float], List[bool], Dict[str, Any]]:
        """Advance the underlying environment and end the episode when its step budget is
        exhausted.

        Normalize the legacy Gym step result while retaining this adapter's existing termination
        and information conventions.
        """
        assert self._elapsed_steps is not None, "Cannot call env.step() before calling reset()"
        observations, rewards, terminations, infos = step_api_compatibility(
            self.env.step(action), output_truncation_bool=False
        )

        self._elapsed_steps += 1
        infos["TimeLimit.truncated"] = False  # fake var, there is no truncation in PressurePlate
        if self._elapsed_steps >= self._max_episode_steps:
            terminations = [True] * len(terminations)

        return observations, rewards, terminations, infos


PRESSUREPLATE_KEY_CHOICES = [
    "pressureplate-linear-4p-v0",
    "pressureplate-linear-5p-v0",
    "pressureplate-linear-6p-v0",
]

PRESSUREPLATE_N_AGENTS_CHOICES = [4, 5, 6]


class _PressurePlateWrapper(MultiAgentEnv):
    """PyMARL adapter summing agent rewards and requiring joint completion."""

    def __init__(self, key, seed=1, time_limit=500, render=False):
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        PyMARL adapter summing agent rewards and requiring joint completion.
        """

        super().__init__()

        # Check key validity
        assert key in PRESSUREPLATE_KEY_CHOICES, (
            f"Invalid 'key': {key}! \nChoose one of the following: \n{PRESSUREPLATE_KEY_CHOICES}"
        )
        # Check time_limit validity
        assert isinstance(time_limit, int), (
            f"Invalid time_limit type: {type(time_limit)}, 'time_limit': {time_limit}, is not 'int'!"
        )

        self.key = key
        self._seed = seed
        self.render_bool = render

        # Placeholders
        self.original_env = None
        self.episode_limit = None
        self._env = None
        self._obs = None
        self._info = None
        self.observation_space = None
        self.action_space = None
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

        ## We import the environment to do the "gymnasium make" base env sourced by gym.make with all its args
        from pymarlzooplus.envs.pressureplate_ai.pressureplate.environment import PressurePlate

        self.original_env = gym.make(f"{key}")
        if hasattr(self.original_env.unwrapped, "seed"):
            self._seed = self.original_env.unwrapped.seed(self._seed)
        else:
            raise AttributeError(
                f"'seed' attribute not found in the Pressure Plate environment with key: {key}"
            )

        # Get the number of agents
        if hasattr(self.original_env.unwrapped, "n_agents"):
            self.n_agents = self.original_env.unwrapped.n_agents
        else:
            raise AttributeError(
                f"'n_agents' attribute not found in the Pressure Plate environment with key: {key}"
            )

        # Use the TimiLimit wrapper for handling the time limit properly.
        self.episode_limit = time_limit
        self._env = TimeLimitPressurePlate(self.original_env, max_episode_steps=self.episode_limit)

        # Define the observation space
        if hasattr(self._env.observation_space, "spaces"):
            self.observation_space = self._env.observation_space.spaces[0].shape
        else:
            raise AttributeError(
                f"'spaces' attribute not found in the observation space of the Pressure Plate environment with key: {key}"
            )
        # Define the action space
        if hasattr(self._env.action_space, "spaces"):
            self.action_space = self._env.action_space.spaces[0].n
        else:
            raise AttributeError(
                f"'spaces' attribute not found in the action space of the Pressure Plate environment with key: {key}"
            )
        # Placeholders
        self._obs = None
        self._info = None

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
        self._obs, rewards, terminations, self._info = self._env.step(actions)

        # Add all rewards together. 'rewards' is a list
        reward = sum(rewards)

        # Keep only 'TimeLimit.truncated' in 'self._info'
        self._info = {"TimeLimit.truncated": self._info["TimeLimit.truncated"]}

        # The episode ends when all agents have reached their positions ("terminations" are all True) or
        # "self._elapsed_steps >= self._max_episode_steps" is True
        done = all(terminations)

        return float(reward), done, {}

    def get_obs(self):
        """Return the current observations in the environment's agent order."""
        return self._obs

    def get_obs_agent(self, agent_id):
        """Return the current observation for the selected agent."""
        raise self._obs[agent_id]

    def get_obs_size(self):
        """Return the observation feature dimension or image shape advertised to the runner."""
        return self.observation_space[0]

    def get_state(self):
        """Concatenate current agent observations into the centralized float32 state vector."""
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self):
        """Return the centralized state dimensions used when allocating episode batches."""

        assert len(self.observation_space) == 1, (
            f"'self.observation_space' has not only one dimension! \n'self.observation_space': {self.observation_space}"
        )

        return self.n_agents * self.observation_space[0]

    def get_avail_actions(self):
        """Return action-availability masks for all agents in their established order."""
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)

        return avail_actions

    def get_avail_agent_actions(self, agent_id):
        """Return a binary mask of actions supported by the selected agent."""
        return self.action_space * [1]  # 1 indicates availability of action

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
        # NOTE: Pressure Plate is not affected by the randomness of the seed
        if seed is not None:
            if hasattr(self.original_env.unwrapped, "seed"):
                self._seed = self.original_env.unwrapped.seed(seed)
            else:
                raise AttributeError(
                    f"'seed' attribute not found in the Pressure Plate environment with key: {self.key}"
                )

        self._obs, _ = self._env.reset()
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
        """Return the seed currently stored by this adapter."""
        return self._seed

    def save_replay(self):
        """Satisfy the runner replay interface; this adapter does not write a replay."""
        pass

    @staticmethod
    def get_stats():
        """Return environment-specific episode statistics; these adapters expose an empty
        dictionary.
        """
        return {}
