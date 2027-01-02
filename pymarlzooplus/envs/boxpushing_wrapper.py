from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.gym_registration import ensure_grid_registration, make_gym_env
from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.utils.environments.episode_utils import (
    apply_time_limit,
    checked_time_limit,
    episode_end_info,
    shared_team_score,
)
from pymarlzooplus.utils.media.rendering_utils import display_available

if TYPE_CHECKING:
    from gymnasium import Env
    from numpy import ndarray
    from torch import Tensor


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
        self,
        actions: Union[int, Sequence[int], ndarray],
    ) -> Tuple[Any, Any, Union[bool, List[bool]], Dict[str, Any]]:
        """Advance the backend and preserve terminal versus external-limit endings.

        Args:
            actions: Discrete action or joint actions in the backend's agent order.

        Returns:
            Tuple: Final observations and rewards, scalar or per-agent stop flags,
            and copied backend diagnostics. ``TimeLimit.truncated`` identifies a
            truncation-only team ending; native terminal states take precedence.
            Observations retain their original shapes and remain available for
            bootstrapping even when the external step budget has been exhausted.
        """
        assert self._elapsed_steps is not None, "Cannot call env.step() before calling reset()"
        result = self.env.step(actions)
        self._elapsed_steps += 1
        return apply_time_limit(result, self._elapsed_steps >= self._max_episode_steps)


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
        kwargs: Simulator options including random_init, avoid_initial_overlap,
            observe_initial_cell and simultaneous_moves.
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
            kwargs: Simulator options. On random starts, avoid_initial_overlap
                redraws overlapping layouts independently of observe_initial_cell.
                Set simultaneous_moves to resolve both actions against the box
                positions at the start of each step.

        Returns:
            None. Owns the Gymnasium environment until close. If setup fails,
            the backend is closed before the original exception propagates.

        Raises:
            ValueError: The episode budget, reset or movement setting is
                invalid, or the task ID is registered with different settings.
            RuntimeError: No clear initial layout was drawn in 64 attempts.
        """

        super().__init__(seed=seed)

        time_limit = checked_time_limit(time_limit)

        # Fix kwargs, since the environment defines this arg as 'terminate_step'
        kwargs["terminate_step"] = time_limit

        self.key = key
        self._seed = seed
        self.render_bool = render

        # Gymnasium registration
        self.gym_registration()

        with make_gym_env(key, **kwargs) as self.original_env:
            self._seed = self.original_env.unwrapped.seed(self._seed)

            # Get the timelimit
            self.episode_limit = self.original_env.unwrapped.terminate_step

            # TimeLimit wrapper
            self._env = TimeLimitBP(self.original_env, max_episode_steps=self.episode_limit)

            # Get the number of agents
            self.n_agents = self.original_env.unwrapped.n_agent
            # Check if there are only 2 agents
            assert self.n_agents == 2

            # Define the observation space
            self._obs_size = self.original_env.unwrapped.obs_size[0]

            # Define the action space
            self.action_space = self.original_env.unwrapped.n_action[0]

            # Placeholders
            self._obs = None
            self._info = {"TimeLimit.truncated": False}
            self.internal_print_info = None

            # A headless machine can still collect episodes.
            self.render_capable = True
            if self.render_bool is True and not display_available():
                self.render_bool = False
                self.internal_print_info = (
                    "\n\n###########################################################"
                    "\nThe 'render' is set to 'False' due to the lack of display capabilities!"
                    "\n###########################################################\n"
                )
                self.render_capable = False

            # Check if obs_size is the same for every agent
            assert all(
                [self._obs_size == obs_size for obs_size in self.original_env.unwrapped.obs_size]
            )
            # Check if n_action is the same for every agent
            assert all(
                [self.action_space == n_action for n_action in self.original_env.unwrapped.n_action]
            )

    @staticmethod
    def gym_registration() -> None:
        """Register the bundled Box Pushing task once per process.

        Returns:
            None. Reuses an existing matching registration.

        Raises:
            ValueError: Another specification already owns the task ID.
        """
        ensure_grid_registration(
            task_id="BoxPushing-6x6-2a-v0",
            entry_point=(
                "pymarlzooplus.envs.box_pushing.src."
                "box_pushing_ai_py.environment:BoxPushing"
            ),
            options={"n_agent": 2, "grid_dim": [6, 6]},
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
        self,
        actions: Union[int, Sequence[int], ndarray, Tensor],
    ) -> Tuple[float, bool, Dict[str, bool]]:
        """Advance both agents and count the box delivery score once.

        The simulator gives each agent a copy of the complete team score.
        Cache the resulting observations for get_obs and get_state.

        Args:
            actions: One discrete index per agent in policy order. A trailing
                singleton action axis is allowed.

        Returns:
            The team earns delivery points less the step cost and action penalties.
            The stop flag includes timeouts. ``episode_limit`` is true only
            for a timeout without task completion.

        Raises:
            ValueError: An action is invalid or the backend reward copies disagree
                in number or value.
        """

        if self.render_bool is True:
            self.render()

        actions = self._discrete_actions(actions)

        self._obs, rewards, done, info = self._env.step(actions)
        self._obs = tuple(self._obs)
        reward = shared_team_score(rewards, self.n_agents)

        done = all(done) if isinstance(done, (list, tuple)) else bool(done)
        # Truncations stop collection while preserving the learner bootstrap value.
        truncated = info["TimeLimit.truncated"]
        self._info = info
        return reward, done, episode_end_info(done and not truncated, truncated)

    def get_obs(self) -> Union[ndarray, Sequence[ndarray]]:
        """Return the current observations in the environment's agent order.

        Returns:
            Union[ndarray, Sequence[ndarray]]: One observation per agent, in the ordering used
                by EpisodeBatch.
        """
        return self._obs

    def get_obs_agent(self, agent_id: int) -> ndarray:
        """Return one agent's cached observation after reset or step.

        Args:
            agent_id (int): Zero-based position in the joint-action and observation order.

        Returns:
            ndarray: The same array as ``get_obs()[agent_id]``, with its existing
                feature shape and dtype. No preprocessing or copy is performed;
                callers must treat the returned cache as read-only.
        """
        return self._obs[agent_id]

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

        Raises:
            RuntimeError: All 64 candidate layouts overlap when avoidance is enabled.
        """

        # Control seed
        if seed is not None:
            self._seed_actions(seed)
            self._seed = self.original_env.unwrapped.seed(seed)

        self._info = {"TimeLimit.truncated": False}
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
        return self.original_env.unwrapped.seed()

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
