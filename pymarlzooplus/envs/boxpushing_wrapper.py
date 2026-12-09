from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import register
from gymnasium.utils.step_api_compatibility import step_api_compatibility
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv

if TYPE_CHECKING:
    from gymnasium import Env
    from numpy import ndarray


class TimeLimitBP(GymTimeLimit):
    """Box Pushing time-limit adapter for legacy Gym step results.

    Args:
        env (Env): Underlying environment whose transition state, spaces, and rendering data
            are used by this wrapper or helper.
        max_episode_steps (Optional[int]): Maximum number of environment transitions before
            the episode is truncated. Defaults to ``None``.
    """

    def __init__(self, env: Env, max_episode_steps: Optional[int] = None) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Box Pushing time-limit adapter for legacy Gym step results.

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
        self, actions: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Any, List[float], bool, Dict[str, Any]]:
        """Advance the underlying environment and end the episode when its step budget is
        exhausted.

        Normalize the legacy Gym step result while retaining this adapter's existing termination
        and information conventions.

        Args:
            actions (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Any, List[float], bool, Dict[str, Any]]: Tuple containing ``observations``,
                ``rewards``, ``done``, ``info`` in that order.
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
    """PyMARL adapter for cooperative Box Pushing with concatenated observation state.

    Args:
        key (str): Registered environment identifier or HUD field name selected by this
            operation.
        seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
            selection to the underlying environment or generator. Defaults to ``1``.
        time_limit (int): Maximum number of environment transitions before the episode is
            truncated. Defaults to ``500``.
        render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior. Defaults to ``False``.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.
    """

    def __init__(
        self,
        key: str,
        seed: Optional[int] = 1,
        time_limit: int = 500,
        render: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        PyMARL adapter for cooperative Box Pushing with concatenated observation state.

        Args:
            key (str): Registered environment identifier or HUD field name selected by this
                operation.
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``1``.
            time_limit (int): Maximum number of environment transitions before the episode is
                truncated. Defaults to ``500``.
            render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: Initializes the instance in place.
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
    def gym_registration() -> None:
        """Register the supported size/observation variants with Gym before constructing an
        environment.

        Returns:
            None: No value is returned.
        """
        register(
            id="BoxPushing-6x6-2a-v0",
            entry_point="pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py.environment:BoxPushing",
            kwargs={"n_agent": 2, "grid_dim": [6, 6]},
        )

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
        self._obs, rewards, done, info = self._env.step(actions)
        # From numpy to tuple
        self._obs = tuple(self._obs)

        # Add all rewards together. 'rewards' is a list
        rewards = sum(rewards)

        return float(rewards), done, {}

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
        return self._obs_size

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
        return self.n_agents * self._obs_size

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
        return self.action_space * [1]  # 1 indicates availability of actions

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

    def seed(self) -> Any:
        """Call the underlying seed method without an explicit seed, or raise if it is unavailable.

        Returns:
            Any: Return value of the underlying environment seed method, whose concrete API is
                environment-specific.
        """
        if hasattr(self.original_env.unwrapped, "seed"):
            return self.original_env.unwrapped.seed()
        else:
            raise AttributeError(
                f"'seed' attribute not found in the Box Pushing environment with key: {self.key}"
            )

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
