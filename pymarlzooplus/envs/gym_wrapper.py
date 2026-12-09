from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import ObservationWrapper, spaces
from gymnasium.spaces import flatdim
from gymnasium.utils.step_api_compatibility import step_api_compatibility
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv

if TYPE_CHECKING:
    from gymnasium import Env
    from numpy import ndarray


class TimeLimit(GymTimeLimit):
    """Time-limit adapter normalizing legacy Gym step results.

    Args:
        env (Env): Underlying environment whose transition state, spaces, and rendering data
            are used by this wrapper or helper.
        max_episode_steps (Optional[int]): Maximum number of environment transitions before
            the episode is truncated. Defaults to ``None``.
    """

    def __init__(self, env: Env, max_episode_steps: Optional[int] = None) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Time-limit adapter normalizing legacy Gym step results.

        Args:
            env (Env): Underlying environment whose transition state, spaces, and rendering data
                are used by this wrapper or helper.
            max_episode_steps (Optional[int]): Maximum number of environment transitions before
                the episode is truncated. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(env, max_episode_steps=max_episode_steps)

        self._max_episode_steps = max_episode_steps
        self._elapsed_steps = None

    def timelimit_step(
        self, action: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Any, float, bool, Dict[str, Any]]:
        """Normalize a Gym step result and mark time-limit truncation when the configured horizon
        is reached.

        Args:
            action (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Any, float, bool, Dict[str, Any]]: Tuple containing ``observation``,
                ``reward``, ``done``, ``info`` in that order.
        """
        assert self._elapsed_steps is not None, "Cannot call env.step() before calling reset()"
        observation, reward, done, info = step_api_compatibility(
            self.env.step(action), output_truncation_bool=False
        )

        # Add 'TimeLimit.truncated' in 'info' if it doesn't contain it
        if "TimeLimit.truncated" not in info:
            info["TimeLimit.truncated"] = False

        self._elapsed_steps += 1
        if self._elapsed_steps >= self._max_episode_steps:
            info["TimeLimit.truncated"] = not all(done) if type(done) is list else not done
            done = len(observation) * [True]

        return observation, reward, done, info


class FlattenObservation(ObservationWrapper):
    """Flatten heterogeneous Gym observation spaces independently for each agent.

    Args:
        env (Env): Underlying environment whose transition state, spaces, and rendering data
            are used by this wrapper or helper.
    """

    def __init__(self, env: Env) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Flatten heterogeneous Gym observation spaces independently for each agent.

        Args:
            env (Env): Underlying environment whose transition state, spaces, and rendering data
                are used by this wrapper or helper.

        Returns:
            None: Initializes the instance in place.
        """
        super(FlattenObservation, self).__init__(env)

        # Keep the wrapped env to use its step method
        self.timelimit_env = env

        # Define the observation space
        if hasattr(env.observation_space, "spaces"):
            env_observation_spaces = env.observation_space.spaces
        else:
            raise AttributeError(
                f"'spaces' attribute not found in observation space in the environment"
            )
        ma_spaces = []
        for sa_obs in env_observation_spaces:
            flatted_dim = spaces.flatdim(sa_obs)
            ma_spaces += [
                spaces.Box(
                    low=-float("inf"),
                    high=float("inf"),
                    shape=(flatted_dim,),
                    dtype=np.float32,
                )
            ]
        self.observation_space = spaces.Tuple(tuple(ma_spaces))
        if hasattr(self.observation_space, "spaces"):
            self.env_observation_spaces = self.observation_space.spaces
        else:
            raise AttributeError(
                f"'spaces' attribute not found in observation space in the environment"
            )

    def observation(self, observation: tuple) -> tuple:
        """Flatten each observation with its corresponding Gym space and retain tuple agent
        ordering.

        Args:
            observation (tuple): Observation/state representation supplied by the underlying
                environment or wrapper.

        Returns:
            tuple: Flatten each observation with its corresponding Gym space and retain tuple
                agent ordering.
        """

        return tuple(
            [
                spaces.flatten(obs_space, obs)
                for obs_space, obs in zip(self.env_observation_spaces, observation)
            ]
        )

    def step(
        self, action: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Any, float, bool, Dict[str, Any]]:
        """Step through the time-limit adapter and flatten only the observation component of its
        result.

        Args:
            action (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Any, float, bool, Dict[str, Any]]: Tuple containing
                ``self.observation(observation)``, ``reward``, ``done``, ``info`` in that order.
        """

        if hasattr(self.timelimit_env, "timelimit_step"):
            observation, reward, done, info = self.timelimit_env.timelimit_step(action)
            return self.observation(observation), reward, done, info
        else:
            raise AttributeError(
                "The 'timelimit_step' method is not implemented in the 'FlattenObservation'"
            )


class _GymmaWrapper(MultiAgentEnv):
    """PyMARL adapter padding heterogeneous observations and action spaces to common dimensions.

    Args:
        key (str): Registered environment identifier or HUD field name selected by this
            operation.
        time_limit (Optional[int]): Maximum number of environment transitions before the
            episode is truncated. Defaults to ``None``.
        seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
            selection to the underlying environment or generator. Defaults to ``1``.
        render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior. Defaults to ``False``.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.
    """

    def __init__(
        self,
        key: str,
        time_limit: Optional[int] = None,
        seed: Optional[int] = 1,
        render: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        PyMARL adapter padding heterogeneous observations and action spaces to common
        dimensions.

        Args:
            key (str): Registered environment identifier or HUD field name selected by this
                operation.
            time_limit (Optional[int]): Maximum number of environment transitions before the
                episode is truncated. Defaults to ``None``.
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``1``.
            render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: Initializes the instance in place.
        """

        super().__init__()

        # Check time_limit consistency
        if "lbforaging" in key:
            if time_limit is None:
                time_limit = 50
            assert time_limit <= 50, "LBF environments should have <=50 time_limit!"
        elif "rware" in key:
            if time_limit is None:
                time_limit = 500
            assert time_limit <= 500, "RWARE environments should have <=500 time_limit!"
        elif "mpe" in key:
            if time_limit is None:
                time_limit = 25
        else:
            raise ValueError(f"key: {key}")

        # Fix rware v1 key
        if "rware" in key and "v1" in key:
            assert ":" in key, f"key: {key}"
            key = "pymarlzooplus.envs.robotics_warehouse_v1.rware_v1:" + key.split(":")[1]

        # Fix lbforaging v2 key
        if "lbforaging" in key and "v2" in key:
            assert ":" in key, f"key: {key}"
            key = "pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2:" + key.split(":")[1]

        # Fix mpe key
        if "mpe" in key:
            assert ":" in key, f"key: {key}"
            key = "pymarlzooplus.envs.multiagent_particle_envs.mpe:" + key.split(":")[1]

        self.key = key
        self.episode_limit = time_limit
        self.render_bool = render

        # Check the consistency between the 'render_bool' and the display capabilities of the machine
        self.internal_print_info = None
        self.render_capable = True
        if self.render_bool is True and "DISPLAY" not in os.environ:
            self.render_bool = False
            self.internal_print_info = (
                "\n\n###########################################################"
                "\nThe 'render' is set to 'False' due to the lack of display capabilities!"
                "\n###########################################################\n"
            )
            self.render_capable = False

        # Wrappers
        self.original_env = gym.make(f"{key}", **kwargs)
        self.timelimit_env = TimeLimit(self.original_env, max_episode_steps=time_limit)
        self._env = FlattenObservation(self.timelimit_env)

        # Define the number of agents
        if hasattr(self._env.unwrapped, "n_agents"):
            self.n_agents = self._env.unwrapped.n_agents
        else:
            raise AttributeError(f"'n_agents' attribute not found in environment with key: {key}")

        # Placeholders
        self._obs = None
        self._info = None

        # Common observation and action spaces for different agent types
        if hasattr(self._env.action_space, "spaces"):
            self.longest_action_space = max(self._env.action_space.spaces, key=lambda x: x.n)
        else:
            raise AttributeError(
                f"'spaces' attribute not found in action space in environment with key: {key}"
            )
        if hasattr(self._env.observation_space, "spaces"):
            self.longest_observation_space = max(
                self._env.observation_space.spaces, key=lambda x: x.shape
            )
        else:
            raise AttributeError(
                f"'spaces' attribute not found in observation space in environment with key: {key}"
            )

        # Set seed
        self._seed = seed
        if hasattr(self._env.unwrapped, "seed"):
            self._env.unwrapped.seed(self._seed)
        else:
            raise AttributeError(f"'seed' attribute not found in environment with key: {key}")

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

        actions = [int(a) for a in actions]
        actions = self.filter_actions(actions)

        self._obs, reward, done, self._info = self._env.step(actions)
        # Pad observations to a shared width so one controller can batch agents
        # with different native observation dimensions.
        self._obs = tuple(
            np.pad(
                o,
                (0, self.longest_observation_space.shape[0] - len(o)),
                "constant",
                constant_values=0,
            )
            for o in self._obs
        )

        if isinstance(reward, (list, tuple)):
            reward = sum(reward)
        else:
            assert isinstance(reward, (int, float)), f"type(reward): {type(reward)}"
        if isinstance(done, (list, tuple)):
            done = all(done)
            assert isinstance(done, bool), f"type(done): {type(done)}"

        return float(reward), done, {}

    def filter_actions(
        self, actions: Union[int, Sequence[int], ndarray]
    ) -> Union[int, Sequence[int], ndarray]:
        """Replace each unavailable action with that agent's first available action, mutating the
        supplied collection.

        A shared controller emits indices in the common action space; agents with smaller native
        spaces need this fallback before the environment step.

        Args:
            actions (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Union[int, Sequence[int], ndarray]: Replace each unavailable action with that
                agent's first available action, mutating the supplied collection.
        """
        for agent_idx in range(self.n_agents):
            agent_avail_actions = self.get_avail_agent_actions(agent_idx)
            if not agent_avail_actions[actions[agent_idx]]:
                # Choose the first available action
                first_avail_action = agent_avail_actions.index(1)
                actions[agent_idx] = first_avail_action

        return actions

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
        return flatdim(self.longest_observation_space)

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
        if hasattr(self.original_env, "state_size"):
            return self.original_env.state_size

        return self.n_agents * flatdim(self.longest_observation_space)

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
            agent_id (int): Zero-based index identifying the selected agent or player.

        Returns:
            Sequence[int]: Binary legal-action mask of length n_actions for the selected agent.
        """
        valid = flatdim(self._env.action_space[agent_id]) * [1]
        invalid = [0] * (self.longest_action_space.n - len(valid))

        return valid + invalid

    def get_total_actions(self) -> int:
        """Return the common action-space width exposed to the controller.

        Returns:
            int: Number of discrete action slots in the controller output.
        """
        return flatdim(self.longest_action_space)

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

        if seed is not None:
            self._seed = seed
            if hasattr(self._env.unwrapped, "seed"):
                self._env.unwrapped.seed(self._seed)
            else:
                raise AttributeError(
                    f"'seed' attribute not found in environment with key: {self.key}"
                )

        self._obs, _ = self._env.reset()
        self._obs = tuple(
            np.pad(
                o,
                (0, self.longest_observation_space.shape[0] - len(o)),
                "constant",
                constant_values=0,
            )
            for o in self._obs
        )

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

    def seed(self) -> Callable[..., Any]:
        """Return the underlying environment's seed method, or raise if it is unavailable.

        Returns:
            Callable[..., Any]: The wrapped environment seed method itself; this adapter does
                not invoke it.
        """
        if hasattr(self._env.unwrapped, "seed"):
            return self._env.unwrapped.seed
        else:
            raise AttributeError(f"'seed' attribute not found in environment with key: {self.key}")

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
