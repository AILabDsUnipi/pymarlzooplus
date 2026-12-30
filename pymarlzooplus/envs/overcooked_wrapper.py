from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from gymnasium import ObservationWrapper
from gymnasium.utils import seeding
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.gym_registration import make_gym_env
from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.utils.environments.episode_utils import (
    apply_time_limit,
    checked_time_limit,
    episode_end_info,
)
from pymarlzooplus.utils.media.rendering_utils import RGBFrameViewer, display_available

if TYPE_CHECKING:
    from gymnasium import Env
    from numpy import ndarray
    from torch import Tensor


class TimeLimitOvercooked(GymTimeLimit):
    """Overcooked time-limit adapter tracking underlying environment steps.

    Args:
        env (Env): Underlying environment whose transition state, spaces, and rendering data
            are used by this wrapper or helper.
        max_episode_steps (Optional[int]): Maximum number of environment transitions before
            the episode is truncated. Defaults to ``None``.
    """

    def __init__(self, env: Env, max_episode_steps: Optional[int] = None) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Overcooked time-limit adapter tracking underlying environment steps.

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

    def timelimit_step(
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

    def get_elapsed_steps(self) -> Optional[int]:
        """Return the number of underlying steps since the last reset.

        Returns:
            Optional[int]: Number of steps since the last reset; None before initialization.
        """
        return self._elapsed_steps


class ObservationOvercooked(ObservationWrapper):
    """Observation adapter restoring stable policy-agent and partner ordering.

    Args:
        env (Env): Underlying environment whose transition state, spaces, and rendering data
            are used by this wrapper or helper.
    """

    def __init__(self, env: Env) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Observation adapter restoring stable policy-agent and partner ordering.

        Args:
            env (Env): Underlying environment whose transition state, spaces, and rendering data
                are used by this wrapper or helper.

        Returns:
            None: Initializes the instance in place.
        """
        super(ObservationOvercooked, self).__init__(env)

        # The adapter returns only the player rows. The raw simulator state
        # and assignment remain available in the native Gym dictionary.
        self.observation_space = env.observation_space["both_agent_obs"]
        self.timelimit_env = env
        self.other_agent_idx = None
        self.agent_policy_idx = None

    def observation(
        self, observation: Union[ndarray, Sequence[ndarray], Dict[str, Any]]
    ) -> Tuple[Any, Any]:
        """Reorder observations so the policy agent always occupies index zero.

        At reset, record the randomized environment player indices; subsequent observations must
        keep the same assignment for the episode.

        Args:
            observation (Union[ndarray, Sequence[ndarray], Dict[str, Any]]): Observation/state
                representation supplied by the underlying environment or wrapper.

        Returns:
            Tuple[Any, Any]: Reorder observations so the policy agent always occupies index
                zero.
        """

        if self.timelimit_env.get_elapsed_steps() == 0:  # Called from reset()
            # Get agents' ids to fix their observations and actions' order
            self.other_agent_idx = observation["other_agent_env_idx"]
            self.agent_policy_idx = 1 - self.other_agent_idx

        # Fix the order of observations, 'policy_agent_idx' always corresponds to agent 0
        assert self.agent_policy_idx == 1 - self.other_agent_idx
        assert self.other_agent_idx == observation["other_agent_env_idx"]
        observation = (
            observation["both_agent_obs"][self.agent_policy_idx],
            observation["both_agent_obs"][self.other_agent_idx],
        )

        return observation

    def step(
        self, action: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Any, float, bool, Dict[str, Any]]:
        """Apply a time-limited environment step and restore the adapter's stable observation
        ordering.

        Args:
            action (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Any, float, bool, Dict[str, Any]]: Tuple containing
                ``self.observation(observation)``, ``reward``, ``done``, ``info`` in that order.
        """
        observation, reward, done, info = self.timelimit_env.timelimit_step(action)

        return self.observation(observation), reward, done, info


OVERCOOKED_KEY_CHOICES = [
    "random3",
    "random0",
    "unident",
    "soup_coordination",
    "small_corridor",
    "simple_tomato",
    "simple_o_t",
    "simple_o",
    "schelling_s",
    "schelling",
    "m_shaped_s",
    "long_cook_time",
    "large_room",
    "forced_coordination_tomato",
    "forced_coordination",
    "cramped_room_tomato",
    "cramped_room_o_3orders",
    "cramped_room",
    "cramped_corridor",
    "counter_circuit_o_1order",
    "counter_circuit",
    "corridor",
    "coordination_ring",
    "centre_objects",
    "centre_pots",
    "asymmetric_advantages",
    "asymmetric_advantages_tomato",
    "bottleneck",
]
OVERCOOKED_REWARD_TYPE_CHOICES = ["shaped", "sparse"]


class _OvercookedWrapper(MultiAgentEnv):
    """PyMARL adapter exposing sparse or shaped team rewards with stable player ordering.

    Args:
        key (str): Registered environment identifier or HUD field name selected by this
            operation.
        time_limit (int): Maximum number of environment transitions before the episode is
            truncated. Defaults to ``500``.
        seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
            selection to the underlying environment or generator. Defaults to ``1``.
        reward_type (str): Reward variant selected for the environment, including any
            configured shaping. Defaults to ``'sparse'``.
        render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior. Defaults to ``False``.
    """

    def __init__(
        self,
        key: str,
        time_limit: int = 500,
        seed: Optional[int] = 1,
        reward_type: str = "sparse",
        render: bool = False,
    ) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        PyMARL adapter exposing sparse or shaped team rewards with stable player ordering.

        Args:
            key (str): Registered environment identifier or HUD field name selected by this
                operation.
            time_limit (int): Maximum number of environment transitions before the episode is
                truncated. Defaults to ``500``.
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``1``.
            reward_type (str): Reward variant selected for the environment, including any
                configured shaping. Defaults to ``'sparse'``.
            render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            None. Owns the Gymnasium environment until close. If setup fails,
            the backend is closed before the original exception propagates.

        Raises:
            ValueError: An unknown layout, invalid horizon or unsupported reward
                mode would make the experiment configuration ambiguous.
        """

        super().__init__(seed=seed)

        if key not in OVERCOOKED_KEY_CHOICES:
            raise ValueError(
                f"Unknown Overcooked key {key!r}. Choose from {OVERCOOKED_KEY_CHOICES}"
            )
        time_limit = checked_time_limit(time_limit)
        # step() uses the native sparse reward unless shaping was requested.
        # A misspelling or an unset preset must never fall through to sparse.
        if reward_type not in OVERCOOKED_REWARD_TYPE_CHOICES:
            raise ValueError(
                f"Invalid reward_type {reward_type!r}. Choose from {OVERCOOKED_REWARD_TYPE_CHOICES}"
            )

        self.key = key
        self._seed = seed
        self.reward_type = reward_type
        self.render_bool = render

        # Placeholders
        self._obs = None
        self._info = None
        self.internal_print_info = None
        self._frame_viewer: Optional[RGBFrameViewer] = None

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

        # Gymnasium make
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnv,
        )
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
            OvercookedGridworld,
        )

        mdp = OvercookedGridworld.from_layout_name(self.key)
        base_env = OvercookedEnv.from_mdp(mdp, horizon=time_limit)
        with make_gym_env(
            "Overcooked-v0",
            base_env=base_env,
            featurize_fn=base_env.featurize_state_mdp,
        ) as self.original_env:
            # The native constructor performs a private reset. Start the experiment
            # stream here so the first public reset matches reset(seed=seed). A
            # resumed runner can replace this state before collection starts.
            self.original_env.unwrapped.np_random, _ = seeding.np_random(seed)

            # Apply the time limit before converting player observations.
            self.episode_limit = time_limit
            self.n_agents = 2  # Always 2 agents
            self.timelimit_env = TimeLimitOvercooked(
                self.original_env,
                max_episode_steps=self.episode_limit,
            )
            self._env = ObservationOvercooked(self.timelimit_env)

            # PyMARL allocates one feature vector per agent and builds the
            # centralized state from both rows, independently of the raw state.
            self.observation_space: tuple = self._env.observation_space[0].shape

            # Gym exposes a pair of Discrete spaces. PyMARL's controller uses
            # the common per-player width and supplies a separate agent axis.
            self.action_space = int(self._env.action_space[0].n)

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
        """Map controller actions to environment player order and return the configured team
        reward.

        Sparse reward is used by default; shaped mode sums the environment's per-agent shaped
        rewards. Cached observations retain policy-agent-first ordering.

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
        # The observation adapter fixes policy-agent order; reverse actions here
        # when the underlying environment assigned that agent to player one.
        if self._env.agent_policy_idx == 1:
            actions = actions[::-1]  # reverse the order

        # Make the environment step
        self._obs, reward, done, self._info = self._env.step(actions)

        if self.reward_type == "shaped":
            assert type(self._info["shaped_r_by_agent"]) is list, (
                "'self._info['shaped_r_by_agent']' is not a list! "
                + f"'self._info['shaped_r_by_agent']': {self._info['shaped_r_by_agent']}"
            )
            reward = sum(self._info["shaped_r_by_agent"])
        # else: the other option is the sum of sparse rewards which is the default 'reward'

        # Keep only 'TimeLimit.truncated' in 'self._info'
        self._info = {"TimeLimit.truncated": self._info["TimeLimit.truncated"]}

        # Handle different cases of 'done'
        if isinstance(done, (list, tuple)):
            done = all(done)
        else:
            done = bool(done)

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
        self,
        seed: Optional[int] = None,
    ) -> Tuple[Union[ndarray, Sequence[ndarray]], ndarray]:
        """Reset the underlying environment and refresh cached observations.

        The layout is fixed but the native player's index is randomized. Both
        observations and actions are mapped back to stable controller order.

        Args:
            seed: Restart player assignment or continue the current stream when omitted.

        Returns:
            Tuple[Union[ndarray, Sequence[ndarray]], ndarray]: Initial per-agent observations
                and centralized state, in that order.
        """

        if seed is not None:
            self._seed_actions(seed)
            self._seed = seed

        self._info = {"TimeLimit.truncated": False}
        self._obs, _ = self._env.reset(seed=seed)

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
        """Display the backend's RGB frame in this wrapper's lazily owned SDL window.

        The frame is already RGB with shape (height, width, 3). Displaying it does
        not change policy observations or require an OpenCV GUI build. User closure
        disables further display, and backend failures retain the existing diagnostic.

        Returns:
            None: No value is returned.
        """
        if self.render_capable is True:
            try:
                image = self._env.render()
                if self._frame_viewer is None:
                    self._frame_viewer = RGBFrameViewer("Overcooked")
                self.render_capable = self._frame_viewer.show(image)
            except (Exception, SystemExit) as e:
                self.internal_print_info = (
                    "\n\n###########################################################"
                    f"\nError during rendering: \n\n{e}"
                    f"\n\nRendering will be disabled to continue the training."
                    "\n###########################################################\n"
                )
                self.render_capable = False

    def close(self) -> None:
        """Release the wrapper window before the backend can shut down its graphics.

        Returns:
            None: Repeatedly safe viewer cleanup followed by backend cleanup, even
                if releasing the viewer raises an exception.
        """
        try:
            if self._frame_viewer is not None:
                self._frame_viewer.close()
        finally:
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
