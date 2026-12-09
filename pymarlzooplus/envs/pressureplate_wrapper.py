from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium.utils.step_api_compatibility import step_api_compatibility
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv

if TYPE_CHECKING:
    from gymnasium import Env
    from numpy import ndarray


class TimeLimitPressurePlate(GymTimeLimit):
    """Pressure Plate time limit ending all agents when the step budget is reached.

    Args:
        env (Env): Underlying environment whose transition state, spaces, and rendering data
            are used by this wrapper or helper.
        max_episode_steps (Optional[int]): Maximum number of environment transitions before
            the episode is truncated. Defaults to ``None``.
    """

    def __init__(self, env: Env, max_episode_steps: Optional[int] = None) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Pressure Plate time limit ending all agents when the step budget is reached.

        Args:
            env (Env): Underlying environment whose transition state, spaces, and rendering data
                are used by this wrapper or helper.
            max_episode_steps (Optional[int]): Maximum number of environment transitions before
                the episode is truncated. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(env, max_episode_steps=max_episode_steps)

        assert max_episode_steps is not None, "'max_episode_steps' is None!"
        self._max_episode_steps = max_episode_steps
        self._elapsed_steps = None

    def step(
        self, action: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Any, List[float], List[bool], Dict[str, Any]]:
        """Advance the underlying environment and end the episode when its step budget is
        exhausted.

        Normalize the legacy Gym step result while retaining this adapter's existing termination
        and information conventions.

        Args:
            action (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Any, List[float], List[bool], Dict[str, Any]]: Tuple containing
                ``observations``, ``rewards``, ``terminations``, ``infos`` in that order.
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
    """PyMARL adapter summing agent rewards and requiring joint completion.

    Args:
        key (str): Registered environment identifier or HUD field name selected by this
            operation.
        seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
            selection to the underlying environment or generator. Defaults to ``1``.
        time_limit (int): Maximum number of environment transitions before the episode is
            truncated. Defaults to ``500``.
        render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior. Defaults to ``False``.
    """

    def __init__(
        self, key: str, seed: Optional[int] = 1, time_limit: int = 500, render: bool = False
    ) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        PyMARL adapter summing agent rewards and requiring joint completion.

        Args:
            key (str): Registered environment identifier or HUD field name selected by this
                operation.
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``1``.
            time_limit (int): Maximum number of environment transitions before the episode is
                truncated. Defaults to ``500``.
            render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            None: Initializes the instance in place.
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
        from pymarlzooplus.envs.pressureplate_ai.pressureplate.environment import (
            PressurePlate,
        )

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

    def get_print_info(self) -> Optional[str]:
        """Return the environment description used in experiment logging.

        Returns:
            Optional[str]: Pending environment diagnostic text, or None when no message is
                queued. Reading clears the stored message.
        """
        print_info = self.internal_print_info

        # Clear the internal print info
        self.internal_print_info = None

        return print_info

    def step(
        self, actions: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Union[float, Sequence[float]], Union[bool, Sequence[bool]], Dict[str, Any]]:
        """Apply joint actions and return (team_reward, done, info).

        Refresh cached observations for subsequent get_obs/get_state calls. Rewards are
        converted to the cooperative scalar interface expected by PyMARL runners.

        Args:
            actions (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Union[float, Sequence[float]], Union[bool, Sequence[bool]], Dict[str, Any]]: Team
                reward and terminal flag in cooperative mode, or per-agent rewards/flags where
                supported, followed by environment diagnostics.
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

    def get_obs(self) -> Union[ndarray, Sequence[ndarray]]:
        """Return the current observations in the environment's agent order.

        Returns:
            Union[ndarray, Sequence[ndarray]]: One observation per agent, in the ordering used
                by EpisodeBatch.
        """
        return self._obs

    def get_obs_agent(self, agent_id: int) -> ndarray:
        """Return the current observation for the selected agent.

        Args:
            agent_id (int): Zero-based index identifying the selected agent or player.

        Returns:
            ndarray: Selected agent observation; adapters without this accessor raise
                NotImplementedError.
        """
        raise self._obs[agent_id]

    def get_obs_size(self) -> Union[int, Tuple[int, ...]]:
        """Return the observation feature dimension or image shape advertised to the runner.

        Returns:
            Union[int, Tuple[int, ...]]: Flat observation width or image dimensions, excluding
                the agent axis.
        """
        return self.observation_space[0]

    def get_state(self) -> ndarray:
        """Concatenate current agent observations into the centralized float32 state vector.

        Returns:
            ndarray: Centralized state features or image channels used by critics and mixers.
        """
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self) -> Union[int, Tuple[int, ...]]:
        """Return the centralized state dimensions used when allocating episode batches.

        Returns:
            Union[int, Tuple[int, ...]]: Centralized state width or image dimensions, excluding
                the batch axis.
        """

        assert len(self.observation_space) == 1, (
            f"'self.observation_space' has not only one dimension! \n'self.observation_space': {self.observation_space}"
        )

        return self.n_agents * self.observation_space[0]

    def get_avail_actions(self) -> Sequence[Sequence[int]]:
        """Return action-availability masks for all agents in their established order.

        Returns:
            Sequence[Sequence[int]]: Binary legal-action masks, with an outer entry for each
                agent.
        """
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)

        return avail_actions

    def get_avail_agent_actions(self, agent_id: int) -> Sequence[int]:
        """Return a binary mask of actions supported by the selected agent.

        Args:
            agent_id (int): Zero-based index identifying the selected agent or player. Accepted
                for interface compatibility; this implementation does not read it directly.

        Returns:
            Sequence[int]: Binary legal-action mask of length n_actions for the selected agent.
        """
        return self.action_space * [1]  # 1 indicates availability of action

    def get_total_actions(self) -> int:
        """Return the common action-space width exposed to the controller.

        Returns:
            int: Number of discrete action slots in the controller output.
        """
        return int(self.action_space)

    def sample_actions(self) -> Sequence[int]:
        """Sample an action for each agent using this adapter's action representation.

        Returns:
            Sequence[int]: One sampled discrete action index per agent.
        """
        return random.choices(range(0, self.get_total_actions()), k=self.n_agents)

    def reset(
        self, seed: Optional[int] = None
    ) -> Tuple[Union[ndarray, Sequence[ndarray]], ndarray]:
        """Reset the underlying environment and refresh cached observations.

        Return (observations, centralized_state), applying the adapter's existing seed handling
        when seed is supplied.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``None``.

        Returns:
            Tuple[Union[ndarray, Sequence[ndarray]], ndarray]: Initial per-agent observations
                and centralized state, in that order.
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

    def get_info(self) -> Optional[Dict[str, Any]]:
        """Return information retained from the latest environment interaction.

        Returns:
            Optional[Dict[str, Any]]: Most recent environment information dictionary, or None
                before one has been recorded.
        """
        return self._info

    def get_n_agents(self) -> int:
        """Return the number of agents exposed by this environment.

        Returns:
            int: the number of agents exposed by this environment.
        """
        return self.n_agents

    def render(self) -> None:
        """Render the current environment state through the underlying environment.

        Returns:
            None: No value is returned.
        """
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

    def close(self) -> None:
        """Release the underlying environment and any rendering resources.

        Returns:
            None: Closes the wrapped environment or rendering resources.
        """
        self._env.close()

    def seed(self) -> Optional[int]:
        """Return the seed currently stored by this adapter.

        Returns:
            Optional[int]: Stored seed used for environment initialization; None permits random
                seed selection.
        """
        return self._seed

    def save_replay(self) -> None:
        """Satisfy the runner replay interface; this adapter does not write a replay.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        pass

    @staticmethod
    def get_stats() -> Dict[str, Any]:
        """Return environment-specific episode statistics; these adapters expose an empty
        dictionary.

        Returns:
            Dict[str, Any]: environment-specific episode statistics; these adapters expose an
                empty dictionary.
        """
        return {}
