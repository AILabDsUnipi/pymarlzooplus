from __future__ import annotations

import os
import sys
import unittest
import warnings
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import torch
from gymnasium import spaces

from pymarlzooplus.envs import REGISTRY
from pymarlzooplus.envs.pettingzoo_wrapper import ObservationPZ, TimeLimitPZ, _PettingZooWrapper
from pymarlzooplus.utils.environments.env_utils import pettingzoo_make
from pymarlzooplus.utils.media.rendering_utils import display_available
from tests.helpers.episode_ending_fixtures import ParallelEndingBackend, make_wrapped_ending


def pettingzoo_step_adapter(limit: TimeLimitPZ, cooperative: bool = True) -> _PettingZooWrapper:
    """Expose the real action, reward and ending logic over a controlled backend.

    Args:
        limit: Caller-owned adapter that supplies observations and native scores.
        cooperative: Return a scalar team score when true or agent mappings otherwise.

    Returns:
        A step-only wrapper. The fixture leaves observations in backend order
        so tests can inspect exact terminal frames without running an encoder.
    """
    wrapper = _PettingZooWrapper.__new__(_PettingZooWrapper)
    wrapper.key = limit._key
    wrapper.original_env = limit.env
    wrapper.sum_rewards = cooperative
    wrapper._is_image = False
    wrapper._agent_prefix = list(limit.env.possible_agents)
    wrapper.n_agents = len(wrapper._agent_prefix)
    wrapper.step_function = limit.timelimit_step
    return wrapper


class TestEnvironmentEndings(unittest.TestCase):
    """Follow controlled backend endings through the actual public wrapper step methods."""

    def test_all_gym_wrappers_preserve_native_and_external_endings(self) -> None:
        """Require every Gym adapter to preserve final observations and bootstrap metadata.

        Returns:
            None: Legacy/modern APIs, native termination/truncation, coincident
            terminal/cap events, and ordinary continuing transitions are covered.
        """
        for kind in ("gymma", "boxpushing", "capturetarget", "pressureplate", "overcooked"):
            # The fixture supplies [0.5, 0.5]. Only these two backends define
            # the entries as copies of an already complete team score.
            expected = 0.5 if kind in ("boxpushing", "capturetarget") else 1.0
            for legacy in (False, True):
                for mode in ("continuing", "terminal", "truncated", "both"):
                    for limit in (2, 5):
                        with self.subTest(kind=kind, legacy=legacy, mode=mode, limit=limit):
                            environment = make_wrapped_ending(
                                kind,
                                mode,
                                legacy=legacy,
                                limit=limit,
                            )
                            try:
                                environment.reset()
                                reward, done, info = environment.step([0, 0])
                                self.assertEqual(
                                    (reward, done, info),
                                    (expected, False, {"episode_limit": False}),
                                )
                                reward, done, info = environment.step([0, 0])
                                terminal = mode in ("terminal", "both")
                                truncated = mode in ("truncated", "both") or limit == 2
                                self.assertEqual(reward, expected)
                                self.assertEqual(done, terminal or truncated)
                                self.assertEqual(
                                    info,
                                    {"episode_limit": truncated and not terminal},
                                )
                                np.testing.assert_array_equal(
                                    np.asarray(environment.get_obs()),
                                    [[2, 0, 0], [2, 1, 0]],
                                )
                                previous = environment.get_info()
                                environment.reset()
                                self.assertIsNot(previous, environment.get_info())
                                self.assertFalse(environment.get_info()["TimeLimit.truncated"])
                            finally:
                                environment.close()
                            self.assertTrue(environment.original_env.closed)

    def test_shared_score_wrappers_reject_missing_or_inconsistent_copies(self) -> None:
        """Catch a backend contract change before losing an agent's reward.

        Returns:
            None. The two wrappers require one copy of the same score per agent.
        """
        for kind in ("boxpushing", "capturetarget"):
            env = make_wrapped_ending(kind)
            self.addCleanup(env.close)
            for copies in ([], [1.0], [1.0, 0.0], [1.0, 1.0, 1.0]):
                with self.subTest(kind=kind, copies=copies):
                    obs, _ = env.reset()
                    result = (obs, copies, False, False, {})
                    with mock.patch.object(env.original_env, "step", return_value=result):
                        with self.assertRaisesRegex(ValueError, "team score"):
                            env.step([0, 0])

    def test_discrete_wrappers_accept_scalar_and_column_actions_without_coercion(self) -> None:
        """Exercise tensor and NumPy actions at the episode and parallel runner boundary.

        Returns:
            None. Backends receive exactly one integer per agent in the native
            order. Failed conversions never step, and controller storage is unchanged.
        """
        for kind in ("gymma", "boxpushing", "capturetarget", "pressureplate", "overcooked"):
            with self.subTest(kind=kind):
                environment = make_wrapped_ending(kind, "continuing", limit=5)
                self.addCleanup(environment.close)
                backend = environment.original_env
                # Exercise the reverse player mapping for both reset and step.
                reverse = kind == "overcooked"
                frames = nullcontext()
                if reverse:
                    frame = dict(backend.observations(), other_agent_env_idx=0)
                    frames = mock.patch.object(backend, "observations", return_value=frame)
                with frames, mock.patch.object(backend, "step", wraps=backend.step) as step:
                    environment.reset()
                    for invalid in (
                        [0],
                        [0, 1, 2],
                        [-1, 0],
                        [3, 0],
                        [1.5, 0],
                        [True, 1],
                        ["1", 0],
                        np.array([[0, 1], [1, 2]]),
                    ):
                        with self.assertRaises(ValueError):
                            environment.step(invalid)
                    step.assert_not_called()
                    for actions in (
                        np.array([1, 2], dtype=np.int32),
                        np.array([[1], [2]], dtype=np.int64),
                        torch.tensor([1, 2]),
                        torch.tensor([[1], [2]]),
                    ):
                        environment.reset()
                        original = actions.tolist()
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "error",
                                message="Conversion of an array with ndim.*",
                                category=DeprecationWarning,
                            )
                            environment.step(actions)
                        step.assert_called_once_with([2, 1] if reverse else [1, 2])
                        self.assertTrue(all(type(item) is int for item in step.call_args.args[0]))
                        self.assertEqual(actions.tolist(), original)
                        step.reset_mock()

    def test_external_cap_can_end_before_any_native_event(self) -> None:
        """Keep the observation from an externally capped transition, before native completion.

        Returns:
            None: All Gym wrappers report a truncation and keep timestep-one data.
        """
        for kind in ("gymma", "boxpushing", "capturetarget", "pressureplate", "overcooked"):
            with self.subTest(kind=kind):
                environment = make_wrapped_ending(kind, "terminal", limit=1)
                try:
                    environment.reset()
                    _, done, info = environment.step([0, 0])
                    self.assertTrue(done)
                    self.assertEqual(info, {"episode_limit": True})
                    np.testing.assert_array_equal(np.asarray(environment.get_obs())[:, 0], [1, 1])
                finally:
                    environment.close()

    def test_pettingzoo_preserves_any_agent_endings_and_noncooperative_api(self) -> None:
        """Pass PettingZoo dictionaries through its real cooperative/noncooperative handoff.

        Returns:
            None: One agent can end cooperative collection, genuine terminals win
            ties with truncations, and noncooperative callers retain separate flags.
        """
        for terminal in (False, True):
            for truncated in (False, True):
                for capped in (False, True):
                    for cooperative in (False, True):
                        with self.subTest(
                            terminal=terminal,
                            truncated=truncated,
                            capped=capped,
                            cooperative=cooperative,
                        ):
                            backend = ParallelEndingBackend(
                                terminal_at=1 if terminal else None,
                                truncated_at=1 if truncated else None,
                                first_only=True,
                            )
                            time_limit = TimeLimitPZ(backend, "fixture", 1 if capped else 5)
                            time_limit.reset()
                            wrapper = pettingzoo_step_adapter(time_limit, cooperative)
                            reward, done, info = wrapper.step([0, 0])
                            if cooperative:
                                self.assertEqual(reward, 2.0)
                                self.assertEqual(done, terminal or truncated or capped)
                                self.assertEqual(
                                    info,
                                    {"episode_limit": (truncated or capped) and not terminal},
                                )
                            else:
                                self.assertEqual(reward, {"first_0": 1.0, "second_0": 1.0})
                                self.assertEqual(done, {"first_0": terminal, "second_0": False})
                                self.assertEqual(
                                    info["truncations"],
                                    {
                                        "first_0": truncated or capped,
                                        "second_0": capped,
                                    },
                                )
                            np.testing.assert_array_equal(wrapper.get_obs()["first_0"], [1, 0, 0])
                            time_limit.close()

    def test_pettingzoo_counts_shared_scores_only_for_the_selected_games(self) -> None:
        """Check scoring with equal, different and missing per-player payoffs.

        Returns:
            None. Shared scores count once and require a copy for each player.
            Space Invaders adds independent points even when both players tie.
        """
        wrapper = _PettingZooWrapper.__new__(_PettingZooWrapper)
        players = ["first_0", "second_0"]
        for key in ("pistonball_v6", "cooperative_pong_v5", "entombed_cooperative_v3"):
            wrapper.key = key
            names = [f"piston_{i}" for i in range(4)] if key == "pistonball_v6" else players
            wrapper._agent_prefix = names
            wrapper.n_agents = len(names)
            for value in (0.0, -0.1, -10.0, 1.0):
                with self.subTest(key=key, score=value):
                    copies = dict.fromkeys(names, value)
                    self.assertEqual(wrapper._team_reward(copies), value)
                    self.assertEqual(copies, dict.fromkeys(names, value))
            for invalid in (
                dict.fromkeys(names[:-1], 1.0),
                dict.fromkeys(names[:-1] + ["other"], 1.0),
                {name: float(i != 0) for i, name in enumerate(names)},
            ):
                with self.subTest(key=key, rewards=invalid):
                    with self.assertRaisesRegex(ValueError, "team score"):
                        wrapper._team_reward(invalid)
        wrapper.key = "space_invaders_v2"
        for first, second in ((0, 200), (15, 15), (30, 5)):
            scores = {"second_0": second, "first_0": first}
            self.assertEqual(wrapper._team_reward(scores), first + second)

    def test_native_windows_and_headless_linux_display_checks(self) -> None:
        """Check native display support independently of Linux display variables."""
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(sys, "platform", "win32"):
                self.assertTrue(display_available())
            with mock.patch.object(sys, "platform", "linux"):
                self.assertFalse(display_available())
                os.environ["WAYLAND_DISPLAY"] = "wayland-0"
                self.assertTrue(display_available())

    def test_named_availability_vector_info_and_classic_cleanup(self) -> None:
        """Use named backend spaces and close classic and parallel resources once."""
        for key in ("cooperative_pong_v5", "chess_v6"):
            backend = ParallelEndingBackend()
            backend.max_cycles = 5
            backend.max_num_agents = 2
            backend.action_space = dict.fromkeys(backend.agents, spaces.Discrete(3)).__getitem__
            backend.observation_space = mock.Mock(return_value=spaces.Box(0, 1, shape=(3,)))
            with mock.patch(
                "pymarlzooplus.envs.pettingzoo_wrapper.pettingzoo_make",
                return_value=backend,
            ):
                wrapper = _PettingZooWrapper(key=key, seed=7)
            if key == "cooperative_pong_v5":
                self.assertIsNone(wrapper.get_print_info())
                self.assertEqual(wrapper.get_avail_agent_actions(0), [1, 1, 1])
                self.assertEqual(wrapper.get_avail_actions(), [[1, 1, 1]] * 2)
            with mock.patch.object(backend, "close", wraps=backend.close) as close:
                wrapper.close()
                wrapper.close()
                close.assert_called_once_with()

    def test_task_modes_are_checked_before_backend_startup(self) -> None:
        """Check layout, reward, action and observation options independently of asserts.

        Returns:
            None. Each unsupported setting raises a named configuration error
            even when Python runs with optimization enabled.
        """
        for kind, options, field in (
            ("overcooked", {"key": "missing"}, "key"),
            ("overcooked", {"key": "cramped_room", "reward_type": None}, "reward_type"),
            ("overcooked", {"key": "cramped_room", "reward_type": "shpaed"}, "reward_type"),
            ("pressureplate", {"key": "unknown"}, "key"),
            ("pettingzoo", {"key": "pistonball_v6", "partial_observation": True}, "partial"),
            ("pettingzoo", {"key": "space_invaders_v2", "partial_observation": 1}, "partial"),
        ):
            with self.subTest(kind=kind, options=options):
                with self.assertRaisesRegex(ValueError, field):
                    environment = REGISTRY[kind](**options)
                    environment.close()

        for key, field, invalid in (
            ("pistonball_v6", "n_pistons", 3),
            ("pistonball_v6", "n_pistons", 4.5),
            ("pistonball_v6", "continuous", True),
            ("space_invaders_v2", "alternating_control", True),
            ("space_invaders_v2", "obs_type", "ram"),
            ("entombed_cooperative_v3", "obs_type", "grayscale_image"),
            ("entombed_cooperative_v3", "full_action_space", "False"),
        ):
            with self.subTest(key=key, field=field), self.assertRaisesRegex(ValueError, field):
                environment = _PettingZooWrapper(key=key, kwargs={field: invalid})
                environment.close()

    def test_api_options_checked_before_optional_imports(self) -> None:
        """Check public API constraints with and without Python assertions.

        Returns:
            None. Malformed options identify the field before any optional
            simulator is opened. Explicit supported values reach the factory.
        """
        for family, key, field, invalid, valid in (
            ("butterfly", "knights_archers_zombies_v10", "vector_state", True, False),
            ("butterfly", "knights_archers_zombies_v10", "use_typemasks", True, False),
            ("butterfly", "knights_archers_zombies_v10", "sequence_space", 0, False),
            ("atari", "basketball_pong_v3", "num_players", 3, 4),
            ("atari", "foozpong_v3", "num_players", 2.0, 2),
            ("atari", "foozpong_v3", "num_players", None, 4),
            ("atari", "pong_v3", "num_players", 1, 4),
            ("atari", "volleyball_pong_v3", "num_players", True, 2),
            ("atari", "combat_plane_v2", "game_version", "plane", "jet"),
            ("atari", "maze_craze_v3", "game_version", "maze", "race"),
            ("atari", "maze_craze_v3", "visibilty_level", 4, 3),
            ("classic", "hanabi_v5", "players", 1, 4),
            ("classic", "hanabi_v5", "hand_size", 4, 5),
            ("classic", "rps_v2", "num_actions", 4, 5),
            ("classic", "texas_holdem_no_limit_v6", "num_players", 1, 2),
            ("classic", "texas_holdem_v4", "num_players", 2.5, 3),
            ("sisl", "multiwalker_v9", "n_walkers", 1, 3),
            ("sisl", "multiwalker_v9", "terrain_length", 49, 50),
            ("sisl", "pursuit_v4", "x_size", 1, 16),
            ("sisl", "pursuit_v4", "obs_range", True, 7),
            ("sisl", "waterworld_v4", "n_sensors", 0, 8),
            ("sisl", "waterworld_v4", "n_coop", None, 2),
            ("sisl", "waterworld_v4", "n_poisons", -1, 1),
            ("sisl", "waterworld_v4", "n_poisons", 0, 3),
            ("sisl", "waterworld_v4", "n_obstacles", 0, 1),
        ):
            module = ModuleType("pettingzoo." + family)
            create = mock.Mock()
            setattr(module, key, SimpleNamespace(env=create, parallel_env=create))
            with self.subTest(key=key, field=field), mock.patch.dict(
                sys.modules,
                {module.__name__: module},
            ):
                with self.assertRaisesRegex(ValueError, field):
                    pettingzoo_make(key, {field: invalid})
                create.assert_not_called()
                supplied = {field: valid}
                self.assertIs(pettingzoo_make(key, supplied), create.return_value)
                self.assertEqual(supplied, {field: valid})
                self.assertEqual(create.call_args.kwargs[field], valid)
                if key in ("foozpong_v3", "waterworld_v4"):
                    # Preserve the distinction between omission and an explicit
                    # override, including a partial Waterworld configuration.
                    self.assertEqual(create.call_args.kwargs, supplied)
                    pettingzoo_make(key, {})
                    create.assert_called_with()
                if key == "hanabi_v5":
                    expected = 4 if field == "players" else 5
                    self.assertEqual(create.call_args.kwargs["hand_size"], expected)

    def test_waterworld_preserves_obstacle_placement(self) -> None:
        """Forward explicit fixed and random obstacle placements to PettingZoo.

        Returns:
            None: Passing None requests random placement, while omission uses
            the simulator's fixed central obstacle. The distinction must survive.
        """
        module = ModuleType("pettingzoo.sisl")
        create = mock.Mock()
        module.waterworld_v4 = SimpleNamespace(parallel_env=create)
        with mock.patch.dict(sys.modules, {module.__name__: module}):
            for options in (
                {},
                {"obstacle_coord": None},
                {"obstacle_coord": [(0.25, 0.75)]},
                {"n_obstacles": 2, "obstacle_coord": [(0.25, 0.25), (0.75, 0.75)]},
            ):
                with self.subTest(options=options):
                    pettingzoo_make("waterworld_v4", options.copy())
                    create.assert_called_with(**options)

    def test_invalid_time_limits_fail_before_backend_startup(self) -> None:
        """Check malformed episode budgets on all six environment families.

        Returns:
            None. Every failure names the time limit. No backend has opened
            and the simulator-specific maximum budgets remain enforced.
        """
        factory = "pymarlzooplus.envs.pettingzoo_wrapper.pettingzoo_make"
        with mock.patch("gymnasium.make") as gym_make, mock.patch(factory) as make:
            for kind, key in (
                ("gymma", "mpe:SimpleWorldComm-v0"),
                ("boxpushing", "BoxPushing-6x6-2a-v0"),
                ("capturetarget", "CaptureTarget-6x6-1t-2a-v0"),
                ("pressureplate", "pressureplate-linear-4p-v0"),
                ("overcooked", "cramped_room"),
                ("pettingzoo", "simple_spread_v3"),
            ):
                for value in (True, False, 0, -1, 1.5, "2"):
                    with self.subTest(kind=kind, value=value):
                        with self.assertRaisesRegex(ValueError, "time_limit"):
                            REGISTRY[kind](key=key, time_limit=value)
            for key, limit in (
                ("lbforaging:Foraging-2s-12x12-2p-2f-coop-v2", 51),
                ("rware:rware-tiny-2ag-hard-v1", 501),
            ):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "time_limit"):
                    REGISTRY["gymma"](key=key, time_limit=limit)
            for key, limit in (("space_invaders_v2", 1), ("simple_tag_v3", False)):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "time_limit"):
                    _PettingZooWrapper(key=key, kwargs={"max_cycles": limit})
            gym_make.assert_not_called()
            make.assert_not_called()

    def test_pettingzoo_one_step_limit_at_both_wrapper_depths(self) -> None:
        """Check short non-Atari tasks under both native horizon layouts.

        Returns:
            None. A one-step task ends on its first action regardless of where
            the backend exposes max_cycles. An explicit limit overrides kwargs.
        """
        for nested in (False, True):
            backend = ParallelEndingBackend()
            backend.max_num_agents = 2
            backend.observation_space = mock.Mock(return_value=spaces.Box(0, 1, shape=(3,)))
            horizon = SimpleNamespace(max_cycles=1)
            backend.unwrapped = SimpleNamespace(env=horizon) if nested else horizon
            factory = "pymarlzooplus.envs.pettingzoo_wrapper.pettingzoo_make"
            with self.subTest(nested=nested), mock.patch(factory, return_value=backend) as make:
                wrapped = _PettingZooWrapper(
                    key="fixture",
                    time_limit=1,
                    kwargs={"max_cycles": 0},
                )
                self.addCleanup(wrapped.close)
                self.assertEqual(make.call_args.args[1]["max_cycles"], 1)
                self.assertEqual(wrapped.episode_limit, 1)
                wrapped.reset()
                _, _, info = wrapped.step([0, 0])
                self.assertTrue(info["TimeLimit.truncated"])

    def test_atari_factory_preserves_the_original_rom_failure(self) -> None:
        """Check startup with and without AutoROM, plus an unrelated filesystem error.

        Returns:
            None. The wrapper reports the actual ROM and retains the backend
            error as the cause. Other I/O errors pass through unchanged.
        """
        atari = ModuleType("pettingzoo.atari")
        factory = mock.Mock()
        atari.space_invaders_v2 = SimpleNamespace(parallel_env=factory)
        with mock.patch.dict(sys.modules, {"pettingzoo.atari": atari}):
            probe = "pymarlzooplus.utils.environments.env_utils.is_package_installed"
            for installed in (True, False):
                with self.subTest(installed=installed), mock.patch(probe, return_value=installed):
                    error = OSError(
                        "rom invaders is not installed. Please install roms using AutoROM tool"
                    )
                    factory.side_effect = error
                    with self.assertRaisesRegex(OSError, "invaders") as caught:
                        _PettingZooWrapper(key="space_invaders_v2")
                    self.assertIs(caught.exception.__cause__, error)
                    self.assertEqual("pip install" in str(caught.exception), not installed)
            denied = PermissionError("cannot read game file")
            factory.side_effect = denied
            with self.assertRaises(PermissionError) as caught:
                _PettingZooWrapper(key="space_invaders_v2")
            self.assertIs(caught.exception, denied)

    def test_failed_setup_releases_the_partially_wrapped_backend(self) -> None:
        """Exercise cleanup before and after the time-limit wrapper owns the backend.

        Returns:
            None. The backend closes once and a failed close cannot replace
            the exception that stopped environment construction.
        """
        factory = "pymarlzooplus.envs.pettingzoo_wrapper.pettingzoo_make"
        for stage in ("observations", "actions", "cleanup"):
            backend = ParallelEndingBackend()
            backend.max_cycles = 4
            backend.max_num_agents = 2
            backend.observation_space = mock.Mock(return_value=spaces.Box(0, 1, shape=(3,)))
            failure = RuntimeError("scenario failed")
            if stage == "observations":
                backend.observation_space.side_effect = failure
            else:
                backend.action_space = mock.Mock(side_effect=failure)
            with self.subTest(stage=stage), mock.patch(factory, return_value=backend):
                with mock.patch.object(backend, "close", wraps=backend.close) as close:
                    reports = nullcontext()
                    if stage == "cleanup":
                        close.side_effect = OSError("close failed")
                        reports = self.assertLogs("pymarlzooplus", level="ERROR")
                    with reports, self.assertRaises(RuntimeError) as caught:
                        _PettingZooWrapper(key="fixture")
                    self.assertIs(caught.exception, failure)
                    close.assert_called_once_with()

    def test_entombed_preserves_opposite_phase_at_every_cap(self) -> None:
        """Combine alternating players across full, partial and single-frame intervals."""
        for cap in range(1, 9):
            backend = ParallelEndingBackend(image=True)
            original = backend.observations

            def alternating() -> dict:
                """Expose only one player on each synthetic native frame.

                Returns:
                    dict: Two keyed RGB copies containing the same visible player.
                """
                frames = original()
                for frame in frames.values():
                    frame[30 if backend.t % 2 else 40, 30] = 0
                return frames

            backend.observations = alternating
            wrapper = TimeLimitPZ(backend, "entombed_cooperative_v3", cap)
            images = ObservationPZ.__new__(ObservationPZ)
            images.partial_observation = False
            wrapper._obs_wrapper = images
            for _ in range(2):
                wrapper.reset()
                while backend.t < cap:
                    observations, _, _, truncated, _ = wrapper.timelimit_step(
                        {"first_0": 0, "second_0": 0}
                    )
                self.assertEqual(backend.t, cap)
                self.assertTrue(all(truncated.values()))
                for frame in observations.values():
                    np.testing.assert_array_equal(frame[30, 30], [232, 232, 74])
                    np.testing.assert_array_equal(frame[40, 30], [197, 124, 238])
            wrapper.close()



    def test_space_invaders_splits_combined_actions(self) -> None:
        """Check each controller's two native inputs for all minimal and full actions.

        Returns:
            None: Movement and fire occupy their respective frames, including
            simultaneous commands and full-space diagonals.
        """
        # Expected pairs are PettingZoo action indices in each action space.
        minimal = (0, 1, 3, 4, 11, 12)
        minimal_pairs = ((0, 0), (0, 1), (2, 0), (3, 0), (2, 1), (3, 1))
        full_pairs = [(0, 0), (0, 1)]
        full_pairs.extend((direction, 0) for direction in range(2, 10))
        full_pairs.extend((direction, 1) for direction in range(2, 10))
        for mapping, pairs in ((minimal, minimal_pairs), (range(18), full_pairs)):
            backend = ParallelEndingBackend(image=True)
            backend.action_mapping = np.asarray(mapping)
            wrapper = TimeLimitPZ(backend, "space_invaders_v2", 2)
            self.addCleanup(wrapper.close)
            images = ObservationPZ.__new__(ObservationPZ)
            images.partial_observation = False
            wrapper._obs_wrapper = images
            for first, expected in enumerate(pairs):
                second = len(pairs) - first - 1
                with self.subTest(size=len(mapping), first=first, second=second):
                    wrapper.reset()
                    with mock.patch.object(backend, "step", wraps=backend.step) as step:
                        wrapper.timelimit_step({"first_0": first, "second_0": second})
                    self.assertEqual(
                        step.call_args_list,
                        [
                            mock.call({"first_0": a, "second_0": b})
                            for a, b in zip(expected, pairs[second])
                        ],
                    )

    def test_every_atari_substep_keeps_a_processed_final_observation(self) -> None:
        """Stop Atari inside action synchronization without extra steps or unmasked final views.

        Returns:
            None: Both games retain final timestep pixels, exact rewards, player
            masks and HUD colors for native endings and wrapper-imposed limits.
        """
        for key, substeps in (("entombed_cooperative_v3", 4), ("space_invaders_v2", 2)):
            for ending_at in range(1, substeps + 1):
                for mode in ("terminal", "truncated", "cap"):
                    for partial in (False, True):
                        with self.subTest(key=key, ending_at=ending_at, mode=mode, partial=partial):
                            backend = ParallelEndingBackend(
                                terminal_at=ending_at if mode == "terminal" else None,
                                truncated_at=ending_at if mode == "truncated" else None,
                                image=True,
                            )
                            actions = {"first_0": 0, "second_0": 0}
                            if key == "space_invaders_v2":
                                backend.action_mapping = np.asarray([0, 1, 3, 4, 11, 12])
                                # An ending on the movement frame must cancel the pending shot.
                                actions = {"first_0": 4, "second_0": 5}
                            wrapper = TimeLimitPZ(backend, key, ending_at if mode == "cap" else 100)
                            images = ObservationPZ.__new__(ObservationPZ)
                            images.partial_observation = partial
                            wrapper._obs_wrapper = images
                            wrapper.reset()
                            obs, rewards, terminal, truncated, _ = wrapper.timelimit_step(
                                actions,
                            )
                            self.assertEqual(backend.t, ending_at)
                            self.assertEqual(wrapper._elapsed_steps, ending_at)
                            self.assertEqual(
                                rewards,
                                {a: float(ending_at) for a in backend.possible_agents},
                            )
                            self.assertEqual(any(terminal.values()), mode == "terminal")
                            self.assertEqual(any(truncated.values()), mode != "terminal")
                            # The normal two-frame Space Invaders path adds differing
                            # background pixels; an interrupted single frame keeps its value.
                            marker = (3 if key == "space_invaders_v2" and ending_at == 2
                                      else ending_at)
                            for agent, frame in obs.items():
                                self.assertEqual(frame.shape, (210, 160, 3))
                                self.assertEqual(frame.dtype, np.uint8)
                                self.assertEqual(int(frame[100, 100, 0]), 20 * marker)
                                row = (30 if agent == "first_0" else 40) if substeps == 4 else (
                                    50 if agent == "first_0" else 60
                                )
                                self.assertEqual(bool(frame[row, 30].any()), not partial)
                                self.assertTrue(
                                    frame[5, row].any(),
                                    "Matching HUD pixels must survive",
                                )
                            # Replay the same frames through the public adapter.
                            # Each Entombed frame contributes one shared point.
                            # Space Invaders awards each player a separate point.
                            wrapper.reset()
                            team = pettingzoo_step_adapter(wrapper)
                            score, done, info = team.step([0, 0])
                            points = 1 if key == "entombed_cooperative_v3" else 2
                            self.assertEqual(score, points * ending_at)
                            self.assertTrue(done)
                            self.assertEqual(info, {"episode_limit": mode != "terminal"})
                            wrapper.close()


if __name__ == "__main__":
    unittest.main()
