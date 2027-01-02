from __future__ import annotations

import copy
import unittest
from collections import OrderedDict
from typing import Any, List, Optional, Sequence, Tuple
from unittest import mock

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy import ndarray

from pymarlzooplus.envs import gym_wrapper
from tests.helpers.episode_ending_fixtures import EndingBackend


class StructuredBackend(EndingBackend):
    """Supply structured observations through the existing controlled-ending backend.

    Args:
        original: First agent's native, fixed-size observation space.
        samples: First agent's raw values at reset and step one; step two repeats reset.
            Values may be scalars, arrays, nested tuples or dictionaries matching original.
        legacy: Use the four-item step API instead of explicit termination/truncation flags.
        mode: Native ending at step two, as defined by EndingBackend.

    Attributes:
        frames: Owned raw observation tuples for two agents and three timesteps. Observations
            deliberately expose these objects so mutation by the wrapper is detectable.
    """

    def __init__(
        self,
        original: spaces.Space,
        samples: Tuple[Any, Any],
        legacy: bool = False,
        mode: str = "continuing",
    ) -> None:
        """Retain the real backend lifecycle while replacing its observation representation.

        Args:
            original: Native first-agent space; agent two has a two-feature float32 Box.
            samples: Two native values, copied before they become backend-owned data.
            legacy: Select the backend's four-item step signature.
            mode: Terminal, truncated, both, or continuing at the second step.

        Returns:
            None: Allocates owned observations and the two-agent space declarations.
        """
        super().__init__(mode, legacy=legacy)
        self.observation_space = spaces.Tuple(
            (original, spaces.Box(-10.0, 10.0, shape=(2,), dtype=np.float32))
        )
        self.frames: Tuple[Tuple[Any, ndarray], ...] = tuple(
            (copy.deepcopy(value), np.asarray([-1.0, step], dtype=np.float32))
            for step, value in enumerate((samples[0], samples[1], samples[0]))
        )

    def observations(self) -> Tuple[Any, ndarray]:
        """Expose the current raw frame without casting or copying its values.

        Returns:
            Tuple[Any, ndarray]: First agent's structured value and agent two's vector.
            Both remain owned by the backend and must survive wrapper operations unchanged.
        """
        return self.frames[self.t]

    def seed(self, seed: Optional[int] = None) -> None:
        """Accept the production Gymma constructor's legacy seeding interface.

        Args:
            seed: Identifier retained for lifecycle checks; this fixture has no randomness.

        Returns:
            None: Updates only the inherited identifier.
        """
        self.identifier = seed


def examples() -> List[Tuple[str, spaces.Space, Tuple[Any, Any], Tuple[Sequence[float], ...]]]:
    """Define explicit encoding examples independently of Gym's flatten implementation.

    Returns:
        List: Named native spaces, two raw samples, and their expected flattened values.
        Cases cover categorical offsets, multidimensional arrays, scalar Boxes, binary
        vectors and nested structures. Any is limited to the heterogeneous raw samples.
        Ordered dictionaries intentionally differ from their samples' insertion order.
    """
    return [
        ("discrete", spaces.Discrete(3), (2, 0), ([0, 0, 1], [1, 0, 0])),
        ("discrete_start", spaces.Discrete(3, start=-2), (-1, -2), ([0, 1, 0], [1, 0, 0])),
        (
            "multidiscrete",
            spaces.MultiDiscrete([2, 3]),
            (np.array([1, 2]), np.array([0, 1])),
            ([0, 1, 0, 0, 1], [1, 0, 0, 1, 0]),
        ),
        (
            "multidiscrete_matrix",
            spaces.MultiDiscrete([[2, 3], [2, 2]]),
            (np.array([[1, 2], [0, 1]]), np.array([[0, 1], [1, 0]])),
            ([0, 1, 0, 0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 0, 0, 1, 1, 0]),
        ),
        (
            "scalar_box",
            spaces.Box(-5.0, 5.0, shape=(), dtype=np.float64),
            (np.array(0.25), np.array(-0.5)),
            ([0.25], [-0.5]),
        ),
        (
            "matrix_box",
            spaces.Box(-5.0, 5.0, shape=(2, 2), dtype=np.float64),
            (np.array([[1.0, 2.0], [3.0, 4.0]]).T, np.array([[-1.0, -2.0], [-3.0, -4.0]])),
            ([1, 3, 2, 4], [-1, -2, -3, -4]),
        ),
        (
            "multibinary",
            spaces.MultiBinary((2, 2)),
            (np.array([[1, 0], [0, 1]], dtype=np.int8), np.array([[0, 1], [1, 0]], dtype=np.int8)),
            ([1, 0, 0, 1], [0, 1, 1, 0]),
        ),
        (
            "dictionary",
            spaces.Dict(
                OrderedDict(
                    [
                        ("position", spaces.Box(-5.0, 5.0, shape=(2,), dtype=np.float32)),
                        ("choice", spaces.Discrete(3)),
                    ]
                )
            ),
            (
                {"choice": 2, "position": np.array([0.25, 0.5], dtype=np.float32)},
                {"choice": 0, "position": np.array([-0.25, -0.5], dtype=np.float32)},
            ),
            ([0.25, 0.5, 0, 0, 1], [-0.25, -0.5, 1, 0, 0]),
        ),
        (
            "nested_tuple",
            spaces.Tuple(
                (
                    spaces.Discrete(2),
                    spaces.Dict(
                        OrderedDict(
                            [
                                ("position", spaces.Box(-5.0, 5.0, shape=(2,), dtype=np.float32)),
                                ("mode", spaces.MultiDiscrete([2, 2])),
                            ]
                        )
                    ),
                )
            ),
            (
                (1, {"mode": np.array([1, 0]), "position": np.array([0.25, 0.5], np.float32)}),
                (0, {"mode": np.array([0, 1]), "position": np.array([-0.25, -0.5], np.float32)}),
            ),
            ([0, 1, 0.25, 0.5, 0, 1, 1, 0], [1, 0, -0.25, -0.5, 1, 0, 0, 1]),
        ),
    ]


class TestGymFlattening(unittest.TestCase):
    """Check actual encoding, declared spaces, ownership and production Gymma integration."""

    def assert_vectors(
        self, actual: Sequence[ndarray], expected: Sequence[Sequence[float]]
    ) -> None:
        """Require exact values, per-agent vector dimensions and float32 output arrays.

        Args:
            actual: Tuple or sequence of vectors returned by a production wrapper.
            expected: Independently specified vectors in the same agent order.

        Returns:
            None: Fails if values, widths, dtype or agent count differ.
        """
        self.assertEqual(len(actual), len(expected))
        for value, reference in zip(actual, expected):
            self.assertIsInstance(value, np.ndarray)
            self.assertEqual(value.dtype, np.dtype(np.float32))
            self.assertEqual(value.shape, (len(reference),))
            np.testing.assert_array_equal(value, np.asarray(reference, dtype=np.float32))

    def test_native_spaces_encode_values_on_reset_and_step(self) -> None:
        """Exercise all supported representation families with both backend step signatures.

        Returns:
            None: Reset, two steps, final observations and repeated reset match explicit
            expected vectors. Wrapper outputs inhabit their advertised spaces. Observations
            and native space objects survive flattening and caller mutation unchanged.
            The wrapper closes its owned backend even when an assertion fails.
        """
        # ---------------- Native observation lifecycle checks ---------------- #
        for name, original, samples, expected in examples():
            for legacy in (False, True):
                with self.subTest(space=name, legacy=legacy):
                    backend = StructuredBackend(original, samples, legacy=legacy)
                    saved = copy.deepcopy(backend.frames)
                    native_space = backend.observation_space
                    wrapper = gym_wrapper.FlattenObservation(gym_wrapper.TimeLimit(backend, 2))
                    try:
                        for space, width in zip(wrapper.observation_space, (len(expected[0]), 2)):
                            self.assertEqual(space.shape, (width,))
                            self.assertEqual(space.dtype, np.dtype(np.float32))
                            self.assertTrue(np.isneginf(space.low).all())
                            self.assertTrue(np.isposinf(space.high).all())
                        for step in (0, 1, 2, 0):
                            if step == 0:
                                observations, info = wrapper.reset()
                                self.assertEqual(info, {})
                            else:
                                observations, reward, done, info = wrapper.step([0, 1])
                                self.assertEqual(reward, [0.5, 0.5])
                                self.assertEqual(bool(np.all(done)), step == 2)
                                self.assertEqual(info["TimeLimit.truncated"], step == 2)
                            reference = (expected[step % 2], [-1, step])
                            self.assert_vectors(observations, reference)
                            self.assertTrue(wrapper.observation_space.contains(observations))
                            self.assertIs(backend.observation_space, native_space)
                            self.assertIs(backend.observation_space[0], original)
                            for observation in observations:
                                observation.fill(999)
                            np.testing.assert_equal(backend.frames, saved)
                            self.assert_vectors(
                                wrapper.observation(backend.observations()), reference
                            )
                    finally:
                        wrapper.close()
                    self.assertTrue(backend.closed)
        # -------------- End Native observation lifecycle checks -------------- #

    def test_foraging_sight_compacts_local_records_on_reset_and_step(self) -> None:
        """Check the LBF v3 vector adapter with a clipped top-left neighborhood.

        Returns:
            None. Hidden records between visible teammates disappear without a
            gap. Self, diagonal neighbors, food, padding and source arrays survive.
        """
        for width in (2, 3):
            with self.subTest(width=width):
                backend = EndingBackend("continuing")
                backend.max_num_food = 2
                backend.sight = 2
                backend.n_agents = 5
                adapter = gym_wrapper._ForagingV3Sight(backend)
                self.addCleanup(adapter.close)
                food = [1, 2, 4, -1, -1, 0]
                own = [0, 0, 1][:width]
                far = [4, 0, 2][:width]
                diagonal = [2, 2, 1][:width]
                near = [0, 1, 2][:width]
                vacant = [-1, -1, 0][:width]
                initial = np.asarray(food + own + far + diagonal + near + vacant, np.float32)
                final = np.asarray(food + own + near + far + diagonal + vacant, np.float32)
                initial.setflags(write=False)
                final.setflags(write=False)
                with mock.patch.object(backend, "reset", return_value=((initial,) * 5, {})):
                    observations, _ = adapter.reset()
                expected = food + own + diagonal + near + vacant * 2
                np.testing.assert_array_equal(observations[0], expected)
                self.assertEqual(observations[0].dtype, np.dtype(np.float32))
                transition = ((final,) * 5, [0.0] * 5, False, True, {"marker": 1})
                with mock.patch.object(backend, "step", return_value=transition):
                    observed = adapter.step([0] * 5)
                expected = food + own + near + diagonal + vacant * 2
                np.testing.assert_array_equal(observed[0][0], expected)
                self.assertEqual(observed[1:], transition[1:])
                self.assertIs(adapter.observation(observations)[0], observations[0])

    def test_external_timeout_requires_a_matching_task_and_exhausted_budget(self) -> None:
        """Isolate Gymma's interpretation of a terminal flag on the outer limit.

        Returns:
            None. Only the known external simulator and an actual native budget
            explain a timeout. The wrapper preserves all other transition data.
        """
        for version, steps, expected in ((2, 1, False), (2, 2, True), (3, 2, False)):
            with self.subTest(version=version, steps=steps):
                backend = StructuredBackend(spaces.Discrete(3), (0, 1))
                backend.spec = gym.envs.registration.EnvSpec(
                    id=f"rware-test-v{version}",
                    entry_point="rware.warehouse:Warehouse",
                )
                backend._cur_steps = steps
                backend.max_steps = 2
                backend.max_inactivity_steps = None
                wrapper = gym_wrapper.TimeLimit(backend, max_episode_steps=1)
                self.addCleanup(wrapper.close)
                wrapper.reset()
                original = (backend.observations(), [1.0, 2.0], True, False, {"marker": 7})
                with mock.patch.object(backend, "step", return_value=original):
                    obs, reward, done, info = wrapper.timelimit_step([0, 0])
                self.assertTrue(done)
                self.assertIs(obs, original[0])
                self.assertIs(reward, original[1])
                self.assertEqual(info, {"marker": 7, "TimeLimit.truncated": expected})
                self.assertEqual(original[-1], {"marker": 7})

    def test_gymma_preserves_numpy_team_rewards_and_sums_agent_vectors(self) -> None:
        """Check both reductions through Gymma construction and its public step path.

        Returns:
            None. Scalar rewards are counted once. Lists, tuples and arrays
            agree under both modes. The native simulator sees no wrapper option.
        """
        rewards = (
            (np.float32(0.75), 0.75, 0.75),
            (np.int64(-3), -3.0, -3.0),
            (np.array(2.5), 2.5, 2.5),
            (np.array([2.0, -0.5], dtype=np.float32), 1.5, 0.75),
            (np.array([100, 100], dtype=np.int8), 200.0, 100.0),
            ([np.int8(100), np.int8(100)], 200.0, 100.0),
            ([2.0, -0.5], 1.5, 0.75),
            ((2.0, -0.5), 1.5, 0.75),
            ([-6.0, -6.0], -12.0, -6.0),
        )
        for mode in ("sum", "mean"):
            backend = StructuredBackend(spaces.Discrete(3), (0, 1))
            with mock.patch.object(gym_wrapper, "ensure_gym_registration"):
                with mock.patch.object(gym, "make", return_value=backend) as make:
                    env = gym_wrapper._GymmaWrapper(
                        "mpe:flatten-fixture-v0",
                        reward_scalarisation=mode,
                    )
            self.addCleanup(env.close)
            self.assertNotIn("reward_scalarisation", make.call_args.kwargs)
            self.assertNotIn("mpe_spread_exclude_self_collisions", make.call_args.kwargs)
            self.assertNotIn("mpe_world_comm_food_proximity", make.call_args.kwargs)
            self.assertNotIn("mpe_multi_speaker_listener_linear_cutoff", make.call_args.kwargs)
            self.assertNotIn(
                "mpe_multi_speaker_listener_avoid_initial_bonus",
                make.call_args.kwargs,
            )
            self.assertNotIn("mpe_climbing_spread_require_overlap", make.call_args.kwargs)
            self.assertNotIn("mpe_climbing_spread_prefer_shared", make.call_args.kwargs)
            self.assertNotIn("mpe_double_spread_unique_agents", make.call_args.kwargs)
            self.assertNotIn("mpe_predator_prey_avoid_initial_capture", make.call_args.kwargs)
            for field in (
                "mpe_double_spread_avoid_positive_start",
                "mpe_climbing_spread_avoid_positive_start",
                "mpe_simple_adversary_avoid_positive_start",
                "mpe_simple_tag_avoid_positive_start",
                "mpe_world_comm_avoid_positive_start",
                "mpe_sparse_predator_prey_avoid_initial_capture",
            ):
                self.assertNotIn(field, make.call_args.kwargs)
            self.assertNotIn("msg_bits", make.call_args.kwargs)
            self.assertNotIn("lbf_action_mask", make.call_args.kwargs)
            self.assertNotIn("lbf_food_placement", make.call_args.kwargs)
            self.assertNotIn("lbf_v3_loading", make.call_args.kwargs)
            self.assertNotIn("rware_request_replacement", make.call_args.kwargs)
            for reward, total, average in rewards:
                with self.subTest(mode=mode, reward=reward):
                    env.reset()
                    result = (backend.observations(), reward, False, False, {})
                    with mock.patch.object(backend, "step", return_value=result):
                        actual, done, _ = env.step([0, 0])
                    self.assertIs(type(actual), float)
                    self.assertEqual(actual, total if mode == "sum" else average)
                    self.assertFalse(done)
            for reward in (np.ones(3), np.ones((2, 1)), [], (1.0,)):
                env.reset()
                result = (backend.observations(), reward, False, False, {})
                with mock.patch.object(backend, "step", return_value=result):
                    with self.assertRaisesRegex(ValueError, "reward shape"):
                        env.step([0, 0])

    def test_invalid_lbf_action_masks_fail_before_gym_registration(self) -> None:
        """Check configuration errors before importing an optional simulator.

        Returns:
            None. Unknown modes, nonstrings and unrelated tasks fail early.
        """
        task = "lbforaging:Foraging-2s-11x11-3p-2f-coop-v3"
        cases = (
            (task, True),
            (task, None),
            (task, "valid"),
            ("mpe:SimpleSpread-v0", "native"),
            ("rware:rware-tiny-2ag-hard-v2", "native"),
            ("lbforaging:Foraging-2s-11x11-3p-2f-coop-v1", "native"),
        )
        with mock.patch.object(gym_wrapper, "ensure_gym_registration") as register:
            for key, mode in cases:
                with self.subTest(key=key, mode=mode):
                    with self.assertRaisesRegex(ValueError, "lbf_action_mask"):
                        gym_wrapper._GymmaWrapper(key, lbf_action_mask=mode)
            register.assert_not_called()

    def test_invalid_lbf_placement_fails_before_registration(self) -> None:
        """Reject impossible exact tasks at the same boundary as grid search.

        Returns:
            None. Neither unknown modes nor invalid geometry open a simulator.
        """
        key = "lbforaging:Foraging-2s-11x11-3p-2f-coop-v3"
        with mock.patch.object(gym_wrapper, "ensure_gym_registration") as register:
            for task, mode in (
                (key, True),
                (key, None),
                (key, "retry"),
                ("mpe:SimpleSpread-v0", "exact"),
                ("rware:rware-tiny-2ag-hard-v2", "exact"),
                ("lbforaging:Foraging-5x5-4p-3f-coop-v2", "exact"),
                ("lbforaging:Foraging-grid-1s-5x5-2p-4f-v3", "exact"),
                ("lbforaging:Foraging-6x6-2p-2f-v1", "exact"),
                ("lbforaging:Foraging-5x5-24p-2f-v3", "exact"),
            ):
                with self.subTest(key=task, mode=mode):
                    with self.assertRaisesRegex(ValueError, "lbf_food_placement"):
                        gym_wrapper._GymmaWrapper(task, lbf_food_placement=mode)
            register.assert_not_called()

    def test_invalid_cooperative_loading_fails_before_registration(self) -> None:
        """Check Gymma's cooperative v3 loading mode and effective task scope.

        Returns:
            None. Invalid modes, unsupported versions and overrides removing
            the cooperation flag or the only partner fail before construction.
        """
        key = "lbforaging:Foraging-2s-11x11-3p-2f-coop-v3"
        with mock.patch.object(gym_wrapper, "ensure_gym_registration") as register:
            for task, mode, options in (
                (key, True, {}),
                (key, None, {}),
                (key, "strict", {}),
                (key, "joint", {"force_coop": False}),
                (key, "joint", {"players": 1}),
                (key.replace("-coop", ""), "joint", {}),
                (key.replace("v3", "v2"), "joint", {}),
                ("rware:rware-tiny-2ag-hard-v2", "joint", {}),
            ):
                with self.subTest(key=task, mode=mode, options=options):
                    with self.assertRaisesRegex(ValueError, "lbf_v3_loading"):
                        gym_wrapper._GymmaWrapper(task, lbf_v3_loading=mode, **options)
            register.assert_not_called()

    def test_invalid_request_replacement_fails_before_gym_registration(self) -> None:
        """Reject unknown rules and RWARE overrides for other tasks.

        Returns:
            None. No simulator is imported for invalid replacement settings.
        """
        task = "rware:rware-tiny-2ag-v1"
        with mock.patch.object(gym_wrapper, "ensure_gym_registration") as register:
            for key, mode in (
                (task, None),
                (task, False),
                (task, "all"),
                ("mpe:SimpleSpread-v0", "original"),
            ):
                with self.subTest(key=key, mode=mode):
                    with self.assertRaisesRegex(ValueError, "rware_request_replacement"):
                        gym_wrapper._GymmaWrapper(key, rware_request_replacement=mode)
            register.assert_not_called()

    def test_invalid_message_settings_fail_before_gym_registration(self) -> None:
        """Validate message widths and task support before any simulator work.

        Returns:
            None. Unsupported tasks, image overrides, invalid counts and
            overflowing widths fail early.
        """
        warehouse = "rware:rware-tiny-2ag-hard-v1"
        cases = [(warehouse, value) for value in (-1, True, False, 1.5, "2", None, 61)]
        cases.extend(
            [
                ("mpe:fixture-v0", 1),
                ("lbforaging:Foraging-8x8-2p-2f-v2", 1),
                ("rware:rware-img-tiny-2ag-hard-v2", 1),
            ]
        )
        with mock.patch.object(gym_wrapper, "ensure_gym_registration") as register:
            for key, bits in cases:
                with self.subTest(key=key, bits=bits):
                    with self.assertRaisesRegex(ValueError, "msg_bits"):
                        gym_wrapper._GymmaWrapper(key, msg_bits=bits)
            for mode in ("IMAGE", "IMAGE_DICT"):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "msg_bits"):
                    gym_wrapper._GymmaWrapper(warehouse, msg_bits=1, observation_type=mode)
            register.assert_not_called()

    def test_invalid_reward_scalarisation_fails_before_simulator_setup(self) -> None:
        """Check direct callers that bypass the grid and training validators.

        Returns:
            None. Invalid modes fail before Gymnasium registration or construction.
        """
        with mock.patch.object(gym_wrapper, "ensure_gym_registration") as register:
            with mock.patch.object(gym, "make") as make:
                for mode in ("average", "SUM", None, True):
                    with self.subTest(mode=mode), self.assertRaisesRegex(
                        ValueError,
                        "reward_scalarisation",
                    ):
                        gym_wrapper._GymmaWrapper("mpe:fixture-v0", reward_scalarisation=mode)
                make.assert_not_called()
            register.assert_not_called()

    def test_seed_interrupt_closes_gymma_and_preserves_the_interrupt(self) -> None:
        """Check late setup failure after the observation wrapper already exists.

        Returns:
            None. Even a secondary close error leaves the original interrupt visible.
        """
        backend = StructuredBackend(spaces.Discrete(3), (0, 1))
        interrupt = KeyboardInterrupt()
        with mock.patch.object(gym_wrapper, "ensure_gym_registration"):
            with mock.patch.object(gym, "make", return_value=backend):
                with mock.patch.object(backend, "seed", side_effect=interrupt):
                    with mock.patch.object(backend, "close", side_effect=OSError()) as close:
                        with self.assertRaises(KeyboardInterrupt) as caught:
                            gym_wrapper._GymmaWrapper("mpe:fixture-v0")
        self.assertIs(caught.exception, interrupt)
        close.assert_called_once_with()

    def test_gymma_maps_zero_based_actions_to_each_native_space(self) -> None:
        """Exercise different action offsets and widths through a real wrapper.

        Returns:
            None. A padded slot maps to the first native action, malformed
            actions never reach the backend, and replay indices stay unchanged.
        """
        backend = StructuredBackend(spaces.Discrete(3), (0, 1))
        backend.action_space = spaces.Tuple(
            (spaces.Discrete(3, start=-2), spaces.Discrete(2, start=5)),
        )
        with mock.patch.object(gym_wrapper, "ensure_gym_registration"):
            with mock.patch.object(gym, "make", return_value=backend):
                env = gym_wrapper._GymmaWrapper("mpe:flatten-fixture-v0", time_limit=3)
        self.addCleanup(env.close)
        env.reset()
        self.assertEqual(env.get_avail_actions(), [[1, 1, 1], [1, 1, 0]])
        result = (backend.observations(), [0.5, 0.5], False, False, {})
        with mock.patch.object(backend, "step", return_value=result) as step:
            for invalid in ([-1, 0], [0, 3], [0], [0, 1, 2]):
                with self.assertRaises(ValueError):
                    env.step(invalid)
            step.assert_not_called()
            env.step([0, 1])
            step.assert_called_once_with([-2, 6])
            for padded in (np.array([2, 2]), np.array([[2], [2]])):
                original = padded.copy()
                env.step(padded)
                step.assert_called_with([0, 5])
                np.testing.assert_array_equal(padded, original)

    def test_gymma_padding_state_and_endings_keep_the_encoding(self) -> None:
        """Carry structured inputs through the real Gymma constructor and public methods.

        Returns:
            None: Heterogeneous widths pad only after correct encoding. Observations,
            agent accessors, concatenated states and advertised dimensions agree through
            reset/step/reset even when the backend has its own state width.
            Native terminal, truncated, simultaneous and external-limit
            endings retain their semantics for both backend APIs. Only simulator lookup
            and construction are replaced; adapter methods and cleanup remain real.
        """
        # ---------------- Gymma encoding and ending checks ---------------- #
        for name, original, samples, expected in examples():
            for legacy in (False, True):
                for mode in ("terminal", "truncated", "both", "continuing"):
                    with self.subTest(space=name, legacy=legacy, mode=mode):
                        backend = StructuredBackend(original, samples, legacy=legacy, mode=mode)
                        if legacy:
                            # The simulator's private state is unrelated to the
                            # flattened vectors the wrapper returns to the runner.
                            backend.state_size = np.int64(1)
                        with mock.patch.object(gym_wrapper, "ensure_gym_registration"):
                            with mock.patch.object(gym, "make", return_value=backend):
                                environment = gym_wrapper._GymmaWrapper(
                                    "mpe:flatten-fixture-v0",
                                    time_limit=2,
                                    seed=7,
                                )
                        try:
                            self.assertFalse(backend.closed)
                            width = max(len(expected[0]), 2)
                            self.assertEqual(environment.get_obs_size(), width)
                            self.assertEqual(environment.get_state_size(), 2 * width)
                            allocated = environment.get_env_info()["state_shape"]
                            self.assertIs(type(allocated), int)
                            self.assertEqual(environment.get_avail_actions(), [[1, 1, 1]] * 2)
                            self.assertEqual(environment.get_total_actions(), 3)
                            for step in (0, 1, 2, 0):
                                if step == 0:
                                    observations, state = environment.reset(seed=11)
                                    self.assertEqual(backend.identifier, 11)
                                else:
                                    reward, done, info = environment.step([0, 1])
                                    self.assertEqual(reward, 1.0)
                                    self.assertEqual(done, step == 2)
                                    self.assertEqual(
                                        info,
                                        {
                                            "episode_limit": step == 2
                                            and mode in ("truncated", "continuing")
                                        },
                                    )
                                    observations = environment.get_obs()
                                    state = environment.get_state()
                                reference = (
                                    list(expected[step % 2]) + [0.0] * (width - len(expected[0])),
                                    [-1.0, float(step)] + [0.0] * (width - 2),
                                )
                                self.assert_vectors(observations, reference)
                                self.assert_vectors((state,), (reference[0] + reference[1],))
                                self.assertEqual(state.shape, (allocated,))
                                for agent in range(2):
                                    self.assertIs(
                                        environment.get_obs_agent(agent), observations[agent]
                                    )
                        finally:
                            environment.close()
                        self.assertTrue(backend.closed)
        # -------------- End Gymma encoding and ending checks -------------- #
