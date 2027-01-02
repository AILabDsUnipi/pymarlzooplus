from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from gymnasium import ActionWrapper, ObservationWrapper, spaces
from gymnasium.spaces import flatdim
from gymnasium.wrappers import TimeLimit as GymTimeLimit

from pymarlzooplus.envs.gym_registration import (
    LBF_V3_ENTRY,
    LBF_V3_GRID_ENTRY,
    LBF_V3_RECT_ENTRY,
    RWARE_V2_DICT_ENTRY,
    RWARE_V2_ENTRY,
    RWARE_V2_IMAGE_ENTRY,
    ensure_gym_registration,
    make_gym_env,
)
from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.utils.environments.episode_utils import (
    apply_time_limit,
    checked_time_limit,
    episode_end_info,
)
from pymarlzooplus.utils.environments.foraging import (
    foraging_moves,
    limit_foraging_sight,
    validate_food_capacity,
)
from pymarlzooplus.utils.environments.task_settings import (
    mpe_scenario,
    mpe_scenario_options,
    mpe_team_score_units,
    validate_gymma_msg_bits,
    validate_gymma_reward_scalarisation,
    validate_lbf_action_mask,
    validate_lbf_food_placement,
    validate_lbf_v3_loading,
    validate_rware_request_replacement,
)
from pymarlzooplus.utils.environments.warehouse import OffGoalRequests, validate_request_capacity
from pymarlzooplus.utils.media.rendering_utils import display_available

if TYPE_CHECKING:
    from numbers import Real

    from gymnasium import Env
    from numpy import ndarray
    from torch import Tensor


# Bound the cost of rejection sampling on unusually dense custom tasks.
_LBF_RESET_ATTEMPTS = 256


class _ForagingV3Actions(ActionWrapper):
    """Keep simultaneous movement collision-free in the installed LBF v3.

    Args:
        env: Owned lbforaging backend with one discrete action per player.
    """

    def action(self, action: Sequence[int]) -> List[int]:
        """Cancel moves that would place two players in the same cell.

        Args:
            action: One native integer per player, in simulator order.

        Returns:
            Fresh native indices. Only attempted moves that cannot succeed
            become NONE. LOAD still reaches the simulator for its normal
            reward and penalty calculation. Replay retains policy choices.
        """
        # Import this optional simulator only after selecting an LBF v3 task.
        from lbforaging.foraging.environment import Action

        native = self.env.unwrapped
        # Match the release's legality filter before resolving a joint move.
        # A player attempting to leave the field or enter food stays in place,
        # so the players following it must not enter its cell either.
        choices = [
            Action(index) if Action(index) in native._valid_actions[player] else Action.NONE
            for player, index in zip(native.players, action)
        ]
        # lbforaging 2.0.0 only rejects competing proposals to the same target.
        # If B cannot move into C, its old cell is still occupied when A tries
        # to move into B. Resolve the whole chain before the native step.
        moves = foraging_moves([player.position for player in native.players], choices)
        return [
            choice.value if index in moves or choice == Action.LOAD else Action.NONE.value
            for index, choice in enumerate(choices)
        ]


class _JointForagingV3Actions(_ForagingV3Actions):
    """Apply the bundled v2 minimum team size to cooperative LBF v3.

    Args:
        env: Owned v3 simulator with cooperative spawning enabled. The native
            action space, availability, reward normalization and time budget
            stay in effect. Only a successful solo pickup can change.
    """

    def step(
        self,
        action: Sequence[int],
    ) -> Tuple[Tuple[ndarray, ...], List[float], bool, bool, Dict[str, Any]]:
        """Resolve simultaneous loaders before allowing the simulator to remove food.

        Args:
            action: One discrete command per player. Replay keeps these choices.

        Returns:
            Local observations, per-player rewards, termination, truncation
            and diagnostics. Rejected loaders receive the native failure
            penalty in both their immediate rewards and cumulative scores.
        """
        from lbforaging.foraging.environment import Action

        native = self.env.unwrapped
        # Reuse the collision and legality checks. An invalid LOAD already
        # became NONE and carries no penalty. Legal loaders stand still.
        # The spacing rule separates foods by at least three cells, so no
        # loader can be adjacent to two targets. Count commands per food
        # before movement, excluding players who only stand nearby.
        commands = self.action(action)
        loaders: Dict[Tuple[int, int], List[int]] = {}
        for index, command in enumerate(commands):
            if command == Action.LOAD.value:
                target = native.adjacent_food_location(*native.players[index].position)
                loaders.setdefault(target, []).append(index)

        # Released force_coop sets food strength when spawning. It never
        # checks team size during pickup. With custom levels a lone player
        # may meet the threshold. NONE occupies exactly the same cell as
        # LOAD, so blocking just those pickups preserves all movement and
        # lets the simulator resolve weak attempts and groups normally.
        blocked = []
        for target, team in loaders.items():
            if len(team) == 1 and native.players[team[0]].level >= native.field[target]:
                blocked.append(team[0])
                commands[team[0]] = Action.NONE.value

        obs, rewards, terminated, truncated, info = self.env.step(commands)
        # The native wait scored zero. Failed loads use the flat penalty
        # even with reward normalization enabled. Neither grid nor vector
        # observations contain reward or score, so no redraw is needed.
        for index in blocked:
            player = native.players[index]
            player.reward = -native.penalty
            player.score += player.reward
            rewards[index] = player.reward
        return obs, rewards, terminated, truncated, info


class _ForagingV3Sight(ObservationWrapper):
    """Apply the configured LBF radius to teammates on both reset and step.

    Args:
        env: Owned LBF v3 backend with partial vector observations. Grid
            observations already use a centered crop and bypass this wrapper.
    """

    def observation(self, observation: Sequence[ndarray]) -> Tuple[ndarray, ...]:
        """Filter each local observation before flattening and state construction.

        Args:
            observation: Native float32 player vectors in observer order.

        Returns:
            One fixed-width vector per observer. Each filter uses only that
            observer's own records and the task dimensions.
        """
        native = self.env.unwrapped
        return tuple(
            limit_foraging_sight(
                vector,
                max_num_food=native.max_num_food,
                n_agents=native.n_agents,
                sight=native.sight,
            )
            for vector in observation
        )


class TimeLimit(GymTimeLimit):
    """Adapt native Gymma episode boundaries to the rollout's collection budget.

    Args:
        env (Env): Underlying environment whose transition state, spaces, and rendering data
            are used by this wrapper or helper.
        max_episode_steps (Optional[int]): Maximum number of environment transitions before
            the episode is truncated. Defaults to ``None``.
        joint_loading: Require two loaders per food in cooperative LBF v3.

    Attributes:
        _rware_v2: The installed warehouse uses a single flag for both budgets.
        _lbf_v3: The installed foraging task reuses players at reset and combines
            its budget and food exhaustion at the end of each episode.
    """

    def __init__(
        self,
        env: Env,
        max_episode_steps: Optional[int] = None,
        *,
        joint_loading: bool = False,
    ) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Identify the two external backends once, using the native registration
        even when an action adapter sits between this wrapper and the simulator.

        Args:
            env (Env): Underlying environment whose transition state, spaces, and rendering data
                are used by this wrapper or helper.
            max_episode_steps (Optional[int]): Maximum number of environment transitions before
                the episode is truncated. Defaults to ``None``.
            joint_loading: Apply the optional minimum team size to v3 pickups.

        Returns:
            None: Initializes the instance in place.

        Raises:
            ValueError: The actual backend cannot support joint loading.
        """
        spec = env.unwrapped.spec
        foraging_v3 = (
            spec is not None
            and spec.entry_point in (LBF_V3_ENTRY, LBF_V3_GRID_ENTRY, LBF_V3_RECT_ENTRY)
            and spec.id.endswith("-v3")
        )
        if joint_loading and not (
            foraging_v3 and env.unwrapped.force_coop and env.unwrapped.n_agents >= 2
        ):
            raise ValueError(
                "env_args.lbf_v3_loading='joint' requires cooperative LBF v3 with two "
                "or more players"
            )
        if foraging_v3:
            env = _JointForagingV3Actions(env) if joint_loading else _ForagingV3Actions(env)
            native = env.unwrapped
            if not native._grid_observation and native.sight < max(native.field_size) - 1:
                env = _ForagingV3Sight(env)
        super().__init__(env, max_episode_steps=max_episode_steps)

        self._max_episode_steps = max_episode_steps
        self._elapsed_steps = None
        self._lbf_v3: bool = foraging_v3
        self._rware_v2: bool = (
            spec is not None
            and spec.entry_point in (RWARE_V2_ENTRY, RWARE_V2_DICT_ENTRY, RWARE_V2_IMAGE_ENTRY)
            and spec.id.endswith("-v2")
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Start a new budget and prevent old LBF v3 positions from blocking spawns.

        Args:
            seed: Optional Gymnasium seed. None continues the simulator's stream.
            options: Optional native reset settings, forwarded without modification.

        Returns:
            The simulator's initial observations and diagnostics. The same player
            objects and any attached controllers survive the reset.
        """
        if self._lbf_v3:
            # lbforaging 2.0.0 clears food but checks all player positions in
            # _is_empty_location before placing even the first player. Replaying
            # the same seed then rejects the previous first spawn and consumes
            # different random draws. Clear occupancy before every spawn, just
            # as in bundled v2. An unseeded reset after checkpoint restoration
            # must depend only on the restored generator, never the old board.
            for player in self.env.unwrapped.players:
                player.position = None
        return super().reset(seed=seed, options=options)

    def _native_timeout(self) -> bool:
        """Check the cause of an external RWARE or LBF terminal flag after stepping.

        Returns:
            True for a collection cutoff with a valid continuation. Both 2.0.0
            packages set terminated=True and truncated=False at their native
            limits. Use their actual post-step counters, which can reach a limit
            before Gymma's cap. A coincident outer cap alone proves nothing.
        """
        native = self.env.unwrapped
        if self._rware_v2:
            # Requests are replenished after delivery. Both the step and
            # inactivity limits pause a continuing task, just as in RWARE v1.
            return bool(
                (native.max_steps and native._cur_steps >= native.max_steps)
                or (
                    native.max_inactivity_steps
                    and native._cur_inactive_steps >= native.max_inactivity_steps
                )
            )
        # LBF removes collected food before setting its combined game-over
        # flag. The last pickup is terminal even on the last allowed step.
        # Match bundled LBF v2 and inspect the field only at a native ending.
        return bool(
            self._lbf_v3
            and native.current_step >= native._max_episode_steps
            and native.field.any()
        )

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
        # Correct only these two scalar Gymnasium APIs before combining flags.
        # Keep the original reward, observation and diagnostics. Both runners
        # stop on truncation but leave the replay terminal mask clear so the
        # learner can bootstrap from that final observation.
        if (self._rware_v2 or self._lbf_v3) and len(result) == 5:
            observation, reward, terminated, _, info = result
            if isinstance(terminated, (bool, np.bool_)) and terminated and self._native_timeout():
                result = observation, reward, False, True, info
        return apply_time_limit(result, self._elapsed_steps >= self._max_episode_steps)


class FlattenObservation(ObservationWrapper):
    """Encode each agent's native observation as a flat float32 vector.

    Args:
        env: Time-limit adapter exposing a Tuple of fixed-size, flattenable agent spaces.

    Attributes:
        timelimit_env: Owned wrapped adapter used for normalized four-item step results.
        env_observation_spaces: Original per-agent spaces retained for categorical encoding
            and nested structure traversal. The wrapper does not mutate these spaces.
        observation_space: Tuple of unbounded float32 Boxes describing the output vectors;
            each width is the original agent space's flatdim. Gymma pads agents afterward.
    """

    def __init__(self, env: TimeLimit) -> None:
        """Retain native encoding spaces and declare the flattened per-agent outputs.

        Args:
            env: Adapter whose observation space is a Tuple in joint-action agent order.
                Each member must have a finite flatdim, including nested Dict/Tuple spaces.

        Returns:
            None: Stores references to the original spaces and creates new output Boxes.
            Closing this observation wrapper closes its owned time-limit adapter/backend.
        """
        super(FlattenObservation, self).__init__(env)

        # Keep the wrapped env to use its step method
        self.timelimit_env: TimeLimit = env

        # Flatten must see the native space: a replacement Box loses categorical one-hot
        # rules and the structure/order of nested observations. Output metadata is separate.
        self.env_observation_spaces: Tuple[spaces.Space, ...] = tuple(env.observation_space.spaces)
        ma_spaces: List[spaces.Box] = []
        for sa_obs in self.env_observation_spaces:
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

    def observation(self, observation: Sequence[Any]) -> Tuple[ndarray, ...]:
        """Flatten native values with their original spaces and preserve the float32 contract.

        Args:
            observation: One native value per agent, in the backend's Tuple-space order.
                Values may be categorical scalars, arrays, or nested tuples/dictionaries;
                Any is limited to this heterogeneous Gym observation boundary.

        Returns:
            Tuple[ndarray, ...]: One flat float32 array per agent, without inter-agent padding.
            Discrete and MultiDiscrete values use Gym's one-hot encodings; nested values use
            their declared space order. Source observations and spaces remain unchanged.
        """

        return tuple(
            # Native categorical/structured flattening may yield int64 or float64. Cast
            # explicitly to the declared Box dtype, as the previous Box-based path did.
            spaces.flatten(obs_space, obs).astype(np.float32, copy=False)
            for obs_space, obs in zip(self.env_observation_spaces, observation)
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

        observation, reward, done, info = self.timelimit_env.timelimit_step(action)
        return self.observation(observation), reward, done, info


class _WarehouseMessageActions(ActionWrapper):
    """Expose one discrete choice per robot for RWARE's command and binary message.

    Args:
        env: RWARE v1 or v2 with a native MultiDiscrete space per robot.
        msg_bits: Validated positive number of communication bits per robot.

    Attributes:
        action_space: Discrete policy spaces used by Gymma's masks and replay.
        message_count: Number of possible messages for each physical command.
    """

    def __init__(self, env: Env, msg_bits: int) -> None:
        """Check the native channel and advertise the Cartesian product to PyMARL.

        Args:
            env: Gymnasium backend with local robot messages in its sensors.
            msg_bits: Number of binary fields after the physical action.

        Returns:
            None. Owns the wrapped environment after successful setup.

        Raises:
            ValueError: The observation omits messages or the native action
                factors differ from the requested five-command RWARE layout.
        """
        super().__init__(env)
        # A custom registration can supply defaults the preflight cannot
        # infer from the ID. Check the actual backend before wrapping actions.
        if env.unwrapped.image_obs or env.unwrapped.image_dict_obs:
            raise ValueError("env_args.msg_bits requires RWARE vector or dictionary observations")

        expected = [5] + [2] * msg_bits
        for space in env.action_space.spaces:
            if not isinstance(space, spaces.MultiDiscrete) or space.nvec.tolist() != expected:
                raise ValueError(f"Expected RWARE action factors {expected}, got {space}")

        self.msg_bits: int = msg_bits
        self.message_count: int = 1 << msg_bits
        # flatdim(MultiDiscrete) sums the one-hot widths. A single categorical
        # policy needs their product so it can select any command/message pair.
        self.action_space = spaces.Tuple(
            tuple(spaces.Discrete(5 * self.message_count) for _ in env.action_space.spaces)
        )

    def action(self, action: Sequence[int]) -> List[List[int]]:
        """Decode policy indices immediately before the single native step.

        Args:
            action: One range-checked integer per robot in the simulator's order.

        Returns:
            A fresh list of [command, bit_0, ..., bit_k] rows. Bits are most
            significant first, so index 5 with two bits becomes [1, 0, 1].
            The controller, previous-action features and replay keep index 5.
        """
        # RWARE applies movement and sends the bits on the same step. It
        # exposes them to nearby robots in their next observations. Leave
        # delivery, visibility and rewards entirely to the native simulator.
        # Decode only the selected rows, never a table of 5 * 2**msg_bits choices.
        commands: List[List[int]] = []
        for index in action:
            command, message = divmod(index, self.message_count)
            bits = [(message >> shift) & 1 for shift in range(self.msg_bits - 1, -1, -1)]
            commands.append([command, *bits])
        return commands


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
        reward_scalarisation: Sum or average rewards over agents, or over pairs
            for the built-in MultiSpeakerListener reward.
        msg_bits: Number of binary digits sent per robot per step in RWARE.
            Zero preserves the native discrete action space.
        lbf_action_mask: "all" follows EPyMARL. "native" offers only commands
            currently valid for each LBF v2 or v3 player.
        rware_request_replacement: "off_goal" keeps parked shelves out of
            new requests. "original" follows RWARE's released replacement rule.
        lbf_food_placement: "native" accepts LBF's first board and warns
            once on a shortfall. "exact" accepts only the full food count.
        lbf_v3_loading: "native" uses the released v3 strength check. "joint"
            additionally requires at least two loaders on the same food.
        mpe_spread_exclude_self_collisions: Count only other agents in SimpleSpread.
        mpe_world_comm_food_proximity: Reward prey for approaching food in SimpleWorldComm.
        mpe_multi_speaker_listener_linear_cutoff: Apply the goal bonus within
            1.5 times the combined listener and target radii.
        mpe_climbing_spread_require_overlap: Require agent and landmark
            disks to overlap for ClimbingSpread rewards.
        mpe_double_spread_unique_agents: Balance DoubleSpread occupancy
            with each agent counted on at most one landmark.
        mpe_predator_prey_avoid_initial_capture: Redraw already-captured starts in
            CooperativePredatorPrey.
        mpe_climbing_spread_prefer_shared: Prioritize the best landmark occupied
            by both ClimbingSpread agents.
        mpe_multi_speaker_listener_avoid_initial_bonus: Redraw MultiSpeakerListener
            layouts with a listener already in bonus range.
        mpe_double_spread_avoid_positive_start:
            Redraw positive DoubleSpread occupancy scores.
        mpe_climbing_spread_avoid_positive_start:
            Redraw positive ClimbingSpread team totals.
        mpe_simple_adversary_avoid_positive_start:
            Redraw positive combined SimpleAdversary scores.
        mpe_simple_tag_avoid_positive_start:
            Redraw positive combined SimpleTag scores.
        mpe_world_comm_avoid_positive_start:
            Redraw positive combined SimpleWorldComm scores.
        mpe_sparse_predator_prey_avoid_initial_capture:
            Redraw already-captured SparsePredatorPrey starts.
        **kwargs: Additional simulator-specific options passed to Gymnasium.
    """

    def __init__(
        self,
        key: str,
        time_limit: Optional[int] = None,
        seed: Optional[int] = 1,
        render: bool = False,
        reward_scalarisation: str = "sum",
        msg_bits: int = 0,
        lbf_action_mask: str = "all",
        rware_request_replacement: str = "off_goal",
        lbf_food_placement: str = "native",
        lbf_v3_loading: str = "native",
        mpe_spread_exclude_self_collisions: bool = False,
        mpe_world_comm_food_proximity: bool = False,
        mpe_multi_speaker_listener_linear_cutoff: bool = False,
        mpe_climbing_spread_require_overlap: bool = False,
        mpe_double_spread_unique_agents: bool = False,
        mpe_predator_prey_avoid_initial_capture: bool = False,
        mpe_climbing_spread_prefer_shared: bool = False,
        mpe_multi_speaker_listener_avoid_initial_bonus: bool = False,
        mpe_double_spread_avoid_positive_start: bool = False,
        mpe_climbing_spread_avoid_positive_start: bool = False,
        mpe_simple_adversary_avoid_positive_start: bool = False,
        mpe_simple_tag_avoid_positive_start: bool = False,
        mpe_world_comm_avoid_positive_start: bool = False,
        mpe_sparse_predator_prey_avoid_initial_capture: bool = False,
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
            reward_scalarisation: Sum rewards by default, or use their arithmetic
                mean. MultiSpeakerListener contributes one score per pair. This
                wrapper consumes the option before gym.make.
            msg_bits: RWARE communication width. With positive widths each
                robot chooses one of 5 * 2**msg_bits command/message pairs.
            lbf_action_mask: Availability mode used for sampling and rollout
                masks, including evaluation and the last bootstrap observation.
            rware_request_replacement: Rule applied to replacement requests
                in RWARE v1 and v2. Initial request sampling stays native.
            lbf_food_placement: How LBF v2/v3 handles incomplete food placement.
            lbf_v3_loading: Loading rule for cooperative LBF v3 tasks.
            mpe_spread_exclude_self_collisions: Exclude self from SimpleSpread
                collision penalties and benchmark counts. Defaults to False.
            mpe_world_comm_food_proximity: Reverse the prey food-distance term
                in SimpleWorldComm. Defaults to False.
            mpe_multi_speaker_listener_linear_cutoff: Compare distance with the
                pair's goal radius in MultiSpeakerListener. Defaults to False.
            mpe_climbing_spread_require_overlap: Use the sum of the radii
                for ClimbingSpread occupancy. Defaults to False.
            mpe_double_spread_unique_agents: Assign each DoubleSpread agent
                to at most one reachable landmark. Defaults to False.
            mpe_predator_prey_avoid_initial_capture: Require CooperativePredatorPrey to
                start with at most one predator in capture range. Defaults to False.
            mpe_climbing_spread_prefer_shared: Reward both agents for their best
                shared ClimbingSpread landmark when available. Defaults to False.
            mpe_multi_speaker_listener_avoid_initial_bonus: Require every listener
                to start outside its assigned bonus region under the selected
                MultiSpeakerListener cutoff. Defaults to False.
            mpe_double_spread_avoid_positive_start:
                Redraw positive DoubleSpread occupancy scores.
            mpe_climbing_spread_avoid_positive_start:
                Redraw positive ClimbingSpread team totals.
            mpe_simple_adversary_avoid_positive_start:
                Redraw positive combined SimpleAdversary scores.
            mpe_simple_tag_avoid_positive_start:
                Redraw positive combined SimpleTag scores.
            mpe_world_comm_avoid_positive_start:
                Redraw positive combined SimpleWorldComm scores.
            mpe_sparse_predator_prey_avoid_initial_capture:
                Redraw already-captured SparsePredatorPrey starts.
            **kwargs: Additional simulator-specific options passed to Gymnasium.

        Returns:
            None. Owns the Gymnasium environment until close. If setup fails,
            the backend is closed before the original exception propagates.

        Raises:
            ValueError: Invalid task, budget, reward, communication or LBF setting.
            RuntimeError: A particle scenario exhausted its starting layout draws.
        """

        super().__init__(seed=seed)

        # Resolve defaults before registration and before opening a simulator.
        validate_gymma_reward_scalarisation(reward_scalarisation)
        scenario = mpe_scenario(key, kwargs)
        if "scenario_name" in kwargs and scenario != mpe_scenario(key, {}):
            # Gymnasium merges constructor arguments one key at a time.
            # A different scenario must not inherit the numbered team's
            # n_agents_landmarks or N. Preserve caller-supplied options.
            kwargs.setdefault("world_options", None)
        kwargs.update(
            mpe_scenario_options(
                scenario,
                mpe_spread_exclude_self_collisions,
                mpe_world_comm_food_proximity,
                mpe_multi_speaker_listener_linear_cutoff,
                mpe_climbing_spread_require_overlap,
                mpe_double_spread_unique_agents,
                mpe_predator_prey_avoid_initial_capture,
                prefer_shared=mpe_climbing_spread_prefer_shared,
                avoid_initial_bonus=mpe_multi_speaker_listener_avoid_initial_bonus,
                double_start=mpe_double_spread_avoid_positive_start,
                climbing_start=mpe_climbing_spread_avoid_positive_start,
                adversary_start=mpe_simple_adversary_avoid_positive_start,
                tag_start=mpe_simple_tag_avoid_positive_start,
                world_comm_start=mpe_world_comm_avoid_positive_start,
                sparse_capture=mpe_sparse_predator_prey_avoid_initial_capture,
            )
        )
        validate_gymma_msg_bits(key, msg_bits, kwargs)
        validate_lbf_action_mask(key, lbf_action_mask)
        validate_lbf_food_placement(key, lbf_food_placement, kwargs)
        validate_lbf_v3_loading(key, lbf_v3_loading, kwargs)
        validate_rware_request_replacement(key, rware_request_replacement)
        self.reward_scalarisation: str = reward_scalarisation
        self.lbf_action_mask: str = lbf_action_mask
        self.lbf_food_placement: Optional[str] = lbf_food_placement if "lbforaging" in key else None
        self._warned_food_shortfall: bool = False
        self._off_goal_requests: bool = "rware" in key and rware_request_replacement == "off_goal"
        if "lbforaging" in key:
            time_limit = checked_time_limit(50 if time_limit is None else time_limit, maximum=50)
        elif "rware" in key:
            time_limit = checked_time_limit(500 if time_limit is None else time_limit, maximum=500)
            kwargs["msg_bits"] = msg_bits
        elif "mpe" in key:
            time_limit = checked_time_limit(25 if time_limit is None else time_limit)
        else:
            raise ValueError(f"key: {key}")

        ensure_gym_registration(key)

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
        if self.render_bool is True and not display_available():
            self.render_bool = False
            self.internal_print_info = (
                "\n\n###########################################################"
                "\nThe 'render' is set to 'False' due to the lack of display capabilities!"
                "\n###########################################################\n"
            )
            self.render_capable = False

        # Wrappers
        with make_gym_env(key, **kwargs) as self.original_env:
            backend = self.original_env
            team_units = mpe_team_score_units(scenario, kwargs)
            self._speaker_indices: Tuple[int, ...] = ()
            if team_units == "pair":
                # Partner assignments shuffle on reset, but each speaker keeps
                # its policy slot and represents exactly one current pair.
                self._speaker_indices = tuple(
                    i for i, agent in enumerate(backend.unwrapped.agents) if not agent.listener
                )
            elif team_units == "team_total":
                # Keep every agent's contribution but skip MPE's broadcast.
                backend.unwrapped.return_team_total = True
            elif team_units is not None:
                # The callback itself already scores the whole team.
                backend.unwrapped.reward_is_global = True
            if "rware" in key:
                validate_request_capacity(backend.unwrapped, rware_request_replacement)
            if self.lbf_food_placement == "exact":
                native = backend.unwrapped
                validate_food_capacity(native.field_size, native.n_agents, native.max_num_food)
            if msg_bits:
                backend = _WarehouseMessageActions(backend, msg_bits)
            self.timelimit_env = TimeLimit(
                backend,
                max_episode_steps=time_limit,
                joint_loading=lbf_v3_loading == "joint",
            )
            self._env = FlattenObservation(self.timelimit_env)

            # Define the number of agents
            self.n_agents = self._env.unwrapped.n_agents

            # Placeholders
            self._obs = None
            self._info = None

            # Common observation and action spaces for different agent types
            self.longest_action_space = max(self._env.action_space.spaces, key=lambda x: x.n)
            self.longest_observation_space = max(
                self._env.observation_space.spaces,
                key=lambda x: x.shape,
            )

            # Set seed
            self._seed = seed
            self._env.unwrapped.seed(self._seed)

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

    def _team_reward(self, reward: Union[Real, Sequence[Real], ndarray]) -> float:
        """Convert the simulator reward into the scalar stored by both runners.

        EPyMARL's Gymma wrapper sums per-agent rewards by default and offers
        their arithmetic mean. Built-in collaborative MPE tasks supply a
        scalar from either a global callback or a sum of individual payoffs.
        MultiSpeakerListener gives each pair's score to both members. Reduce
        just the speaker entries so distinct pairs with equal scores still
        contribute independently. Custom callbacks keep every agent's entry.

        Args:
            reward: A real team scalar, including a zero-dimensional NumPy
                array, or a vector with one real value per agent in agent order.

        Returns:
            Python float in raw task units before any learner normalization.
            Scalar rewards pass through unchanged. Input storage is never mutated.

        Raises:
            ValueError: A reward vector has the wrong length or extra axes.
            TypeError: The reward is not real-valued.
        """
        if isinstance(reward, np.ndarray):
            if reward.shape not in ((), (self.n_agents,)):
                raise ValueError(f"Unexpected Gymma reward shape {reward.shape}")
            reward = reward.tolist()
        if isinstance(reward, (list, tuple)):
            count = len(reward)
            if not count or count != self.n_agents:
                raise ValueError(f"Unexpected Gymma reward shape ({count},)")
            if self._speaker_indices:
                reward = [reward[i] for i in self._speaker_indices]
                count = len(reward)
            # Match ndarray.tolist() for lists of NumPy scalars. In particular,
            # adding two int8 rewards in their original dtype can wrap around.
            reward = sum(
                value.item() if isinstance(value, np.generic) else value for value in reward
            )
            if self.reward_scalarisation == "mean":
                reward /= count
        if not isinstance(reward, (int, float, np.integer, np.floating)):
            raise TypeError(f"Expected a real Gymma reward, got {type(reward).__name__}")
        return float(reward)

    def step(
        self,
        actions: Union[int, Sequence[int], ndarray, Tensor],
    ) -> Tuple[float, bool, Dict[str, Any]]:
        """Map controller indices to native actions and advance one joint step.

        Refresh the cached padded observations for get_obs and get_state.

        Args:
            actions: One zero-based policy index per agent, or an integer for a
                single agent. A trailing singleton action axis is allowed.
                The controller's storage remains unchanged.

        Returns:
            Team reward, stop flag and episode_limit metadata for truncation-only
            endings. The configured sum or mean applies to individual agents
            or speaker-listener pairs. Scalar scores pass through unchanged.

        Raises:
            ValueError: Invalid joint action or a reward with the wrong shape.
            TypeError: The backend returned a nonnumeric reward.
            RuntimeError: Native LBF masking requires a reset before stepping.
        """

        if self.render_bool is True:
            self.render()

        indices = self._discrete_actions(actions)
        self.filter_actions(indices)
        # Masks and replay use slots 0..n-1. Apply each Discrete offset only
        # after replacing padded slots, so the fallback maps to the native start.
        native = [
            index + int(space.start)
            for index, space in zip(indices, self._env.action_space.spaces)
        ]
        self._obs, reward, done, self._info = self._env.step(native)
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

        team_reward = self._team_reward(reward)
        if isinstance(done, (list, tuple)):
            done = all(done)
            assert isinstance(done, bool), f"type(done): {type(done)}"

        # Truncations stop collection while preserving the learner bootstrap value.
        truncated = self._info["TimeLimit.truncated"]
        return team_reward, bool(done), episode_end_info(done and not truncated, truncated)

    def filter_actions(self, actions: Union[List[int], ndarray]) -> Union[List[int], ndarray]:
        """Repair padded slots and masked LBF choices before native conversion.

        Args:
            actions: Mutable zero-based indices in agent order.

        Returns:
            The same collection with unavailable slots replaced in place by
            each affected agent's first available index.

        Raises:
            ValueError: Missing or extra actions, or an index outside the
                shared controller width. Negative indices cannot wrap around.
            RuntimeError: Native LBF masking requires a reset before filtering.
        """
        if len(actions) != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} actions, got {len(actions)}")
        # Each native Discrete space occupies the initial slots. Comparing
        # widths avoids building a second full mask for every robot on step,
        # especially when messages multiply the number of choices.
        width = self.get_total_actions()
        for agent_idx, space in enumerate(self._env.action_space.spaces):
            if not 0 <= actions[agent_idx] < width:
                raise ValueError(f"Invalid action index for agent {agent_idx}")
            if actions[agent_idx] >= space.n or (
                self.lbf_action_mask == "native"
                and not self.get_avail_agent_actions(agent_idx)[actions[agent_idx]]
            ):
                # LBF always permits NONE at index zero. A direct caller can
                # still submit an illegal command, which LBF treats as NONE.
                actions[agent_idx] = 0

        return actions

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

    def get_obs_size(self) -> int:
        """Return the width after flattening and padding one agent's observation.

        Returns:
            int: Shared vector width used at reset and every subsequent step.
        """
        return int(flatdim(self.longest_observation_space))

    def get_state(self) -> ndarray:
        """Concatenate current agent observations into the centralized float32 state vector.

        Returns:
            ndarray: Centralized state features or image channels used by critics and mixers.
        """
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self) -> int:
        """Report the width of the exact vector returned by get_state.

        A backend can advertise a separate native state. Gymma constructs its
        own by concatenating the padded agent vectors. The runner allocates
        storage before reset, so use the same common width for every agent.

        Returns:
            int: Total flattened features across all agents, including padding.
        """
        return int(self.n_agents) * self.get_obs_size()

    def get_avail_actions(self) -> Sequence[Sequence[int]]:
        """Return action-availability masks for all agents in their established order.

        Returns:
            Sequence[Sequence[int]]: Binary legal-action masks, with an outer entry for each
                agent.

        Raises:
            RuntimeError: Native LBF availability was requested before reset.
        """
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)

        return avail_actions

    def get_avail_agent_actions(self, agent_id: int) -> Sequence[int]:
        """Return the current mask in the controller's fixed action order.

        Args:
            agent_id (int): Zero-based index identifying the selected agent or player.

        Returns:
            A fresh binary list of length n_actions. EPyMARL's default masks
            only padding. Native LBF additionally masks commands the simulator
            would replace with NONE before resolving simultaneous moves.

        Raises:
            RuntimeError: Native LBF availability was requested before reset.
        """
        if self.lbf_action_mask == "native":
            if self._obs is None:
                raise RuntimeError("Reset LBF before requesting native action masks")
            native = self.original_env.unwrapped
            # Both versions regenerate this mapping after reset and every
            # transition, including a time limit. Read it for the observation
            # being stored, so replay can bootstrap with the final legal set.
            # The enum values remain the six original policy indices.
            # Do not predict joint collisions or whether enough players will
            # load together. Both depend on other players' simultaneous choices.
            mask = [0] * self.get_total_actions()
            for action in native._valid_actions[native.players[agent_id]]:
                mask[action.value] = 1
            return mask

        # EPyMARL exposes all six LBF commands and lets the backend turn
        # illegal attempts into waits. The native mask can reveal a hidden
        # boundary when two clipped observation vectors are identical.
        valid = flatdim(self._env.action_space[agent_id]) * [1]
        invalid = [0] * (self.longest_action_space.n - len(valid))

        return valid + invalid

    def get_total_actions(self) -> int:
        """Return the common action-space width exposed to the controller.

        Returns:
            int: Number of discrete action slots in the controller output.
        """
        return flatdim(self.longest_action_space)

    def _reset_observations(self) -> Tuple[ndarray, ...]:
        """Accept a complete reset under the configured LBF placement rule.

        Returns:
            Newly flattened local observations. For native placement the first
            draw always wins, even if LBF reached its 1,000-attempt limit.

        Raises:
            RuntimeError: LBF could not place the requested food count or the
                cooperative prey started in capture range on every draw.
        """
        observations, _ = self._env.reset()
        if self.lbf_food_placement is None or self._warned_food_shortfall:
            return observations

        native = self.original_env.unwrapped
        # A cell stores a level. The sum is the denominator used for rewards,
        # not the number of items on the field. Read the full board once per
        # attempt, independent of how many items any player can currently see.
        requested = native.max_num_food
        placed = np.count_nonzero(native.field)
        if placed == requested:
            return observations

        task = self.key.split(":")[-1]
        if self.lbf_food_placement == "native":
            warnings.warn(
                f"{task} placed {placed} of {requested} foods. Native LBF treats the count "
                "as a maximum. Use env_args.lbf_food_placement='exact' on a feasible board "
                "to require the full count.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._warned_food_shortfall = True
            return observations

        # Reject the entire draw. Holding the players or a partially filled
        # board fixed could make the missing food impossible to place. Each
        # attempt rebuilds levels, reward normalization, action masks, views
        # and the time budget together. The caller applied any seed once.
        # Continue that same checkpointed generator on every retry.
        for _ in range(_LBF_RESET_ATTEMPTS - 1):
            observations, _ = self._env.reset()
            if np.count_nonzero(native.field) == requested:
                return observations
        raise RuntimeError(
            f"{task} could not place exactly {requested} foods after "
            f"{_LBF_RESET_ATTEMPTS} full resets. Check the board size and player count."
        )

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
            RuntimeError: Exact LBF placement or a valid particle layout
                could not be drawn within the reset budget.
        """

        if seed is not None:
            self._seed_actions(seed)
            self._seed = seed
            self._env.unwrapped.seed(self._seed)

        self._info = {"TimeLimit.truncated": False}
        self._obs = None
        self._obs = self._reset_observations()
        if self._off_goal_requests:
            # RWARE creates new shelf objects and a fresh list on every
            # reset. Attach the rule to this episode only. Both native steps
            # update the list in place before returning their observations.
            native = self.original_env.unwrapped
            native.request_queue = OffGoalRequests(native)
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
        return self._env.unwrapped.seed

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
