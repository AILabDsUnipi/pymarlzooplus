from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.gym_registration import make_gym_env
from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.utils.environments.episode_utils import (
    apply_time_limit,
    checked_time_limit,
    episode_end_info,
)
from pymarlzooplus.utils.media.rendering_utils import display_available

if TYPE_CHECKING:
    from gymnasium import Env
    from numpy import ndarray
    from torch import Tensor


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
        self,
        action: Union[int, Sequence[int], ndarray],
    ) -> Tuple[Any, Any, Union[bool, List[bool]], Dict[str, Any]]:
        """Advance the backend and preserve terminal versus external-limit endings.

        Args:
            action: Discrete action or joint actions in the backend's agent order.

        Returns:
            Tuple: Final observations and rewards, scalar or per-agent stop flags,
            and copied backend diagnostics. ``TimeLimit.truncated`` identifies a
            truncation-only team ending; native terminal states take precedence.
            Observations retain their original shapes and remain available for
            bootstrapping even when the external step budget has been exhausted.
        """
        assert self._elapsed_steps is not None, "Cannot call env.step() before calling reset()"
        result = self.env.step(action)
        self._elapsed_steps += 1
        return apply_time_limit(result, self._elapsed_steps >= self._max_episode_steps)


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
        self,
        key: str,
        seed: Optional[int] = 1,
        time_limit: int = 500,
        render: bool = False,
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
            None. Owns the Gymnasium environment until close. If setup fails,
            the backend is closed before the original exception propagates.

        Raises:
            ValueError: The layout key or episode budget is invalid.
        """

        super().__init__(seed=seed)

        if key not in PRESSUREPLATE_KEY_CHOICES:
            raise ValueError(
                f"Unknown Pressure Plate key {key!r}. Choose from {PRESSUREPLATE_KEY_CHOICES}"
            )
        time_limit = checked_time_limit(time_limit)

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
        if self.render_bool is True and not display_available():
            self.render_bool = False
            self.internal_print_info = (
                "\n\n###########################################################"
                "\nThe 'render' is set to 'False' due to the lack of display capabilities!"
                "\n###########################################################\n"
            )
            self.render_capable = False

        # Importing this package registers the three layouts with Gymnasium.
        # Let gym.make resolve the environment class for the selected layout.
        import pymarlzooplus.envs.pressureplate_ai.pressureplate  # noqa: F401

        with make_gym_env(key) as self.original_env:
            self._seed = self.original_env.unwrapped.seed(self._seed)

            # Get the number of agents
            self.n_agents = self.original_env.unwrapped.n_agents

            # Apply the configured collection limit.
            self.episode_limit = time_limit
            self._env = TimeLimitPressurePlate(
                self.original_env,
                max_episode_steps=self.episode_limit,
            )

            # Define the observation space
            self.observation_space = self._env.observation_space.spaces[0].shape
            # Define the action space
            self.action_space = self._env.action_space.spaces[0].n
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
        self,
        actions: Union[int, Sequence[int], ndarray, Tensor],
    ) -> Tuple[Union[float, Sequence[float]], Union[bool, Sequence[bool]], Dict[str, Any]]:
        """Apply joint actions and return (team_reward, done, info).

        Refresh cached observations for subsequent get_obs/get_state calls. Rewards are
        converted to the cooperative scalar interface expected by PyMARL runners.

        Args:
            actions: One discrete index per agent in policy order. A trailing
                singleton action axis is allowed.

        Returns:
            Tuple[Union[float, Sequence[float]], Union[bool, Sequence[bool]], Dict[str, Any]]: Team
                reward and terminal flag in cooperative mode, or per-agent rewards/flags where
                supported, followed by ``episode_limit`` metadata for truncation-only endings.

        Raises:
            ValueError: The joint action has the wrong size or an invalid index.
        """

        if self.render_bool is True:
            self.render()

        actions = self._discrete_actions(actions)

        # Make the environment step
        self._obs, rewards, terminations, self._info = self._env.step(actions)

        # Add all rewards together. 'rewards' is a list
        reward = sum(rewards)

        # Keep only 'TimeLimit.truncated' in 'self._info'
        self._info = {"TimeLimit.truncated": self._info["TimeLimit.truncated"]}

        # The episode ends when all agents have reached their positions ("terminations" are all True) or
        # "self._elapsed_steps >= self._max_episode_steps" is True
        done = all(terminations)

        # Truncations stop collection while preserving the learner bootstrap value.
        truncated = self._info["TimeLimit.truncated"]
        return float(reward), bool(done), episode_end_info(done and not truncated, truncated)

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
            self._seed_actions(seed)
            self._seed = self.original_env.unwrapped.seed(seed)

        self._info = {"TimeLimit.truncated": False}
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
