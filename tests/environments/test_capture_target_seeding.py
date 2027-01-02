from __future__ import annotations

import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from itertools import product
from typing import List, Tuple
from unittest.mock import patch

import numpy as np

from pymarlzooplus.envs.capture_target.src.capture_target_ai_py.environment import CaptureTarget
from pymarlzooplus.envs.capturetarget_wrapper import _CaptureTargetWrapper


class TestCaptureTargetSeeding(unittest.TestCase):
    """Check owned movement randomness through the real backend and PyMARL adapter."""

    def setUp(self) -> None:
        """Keep deliberate global RNG interference local to each regression.

        Returns:
            None: Registers restoration of the process-wide NumPy stream after the test.
        """
        self.addCleanup(np.random.set_state, np.random.get_state())

    def make_environment(
        self,
        agent_noise: float = 0.1,
        target_noise: float = 0.0,
        one_hot: bool = False,
        avoid_agents: bool = True,
    ) -> CaptureTarget:
        """Create a real simulator and own its cleanup, including assertion failures.

        Args:
            agent_noise: Probability of an unintended adjacent move for each agent.
            target_noise: Probability of an unintended adjacent target move.
            one_hot: Whether to encode locations as one-hot vectors.
            avoid_agents: Whether the target uses its evasive policy or random directions.

        Returns:
            CaptureTarget: A non-rendered 6x6 task with two agents and a 40-step budget.
        """
        environment = CaptureTarget(
            n_target=1,
            n_agent=2,
            grid_dim=(6, 6),
            terminate_step=40,
            agent_trans_noise=agent_noise,
            tgt_trans_noise=target_noise,
            obs_one_hot=one_hot,
            tgt_avoid_agent=avoid_agents,
        )
        self.addCleanup(environment.close)
        return environment

    def make_wrapper(
        self,
        agent_noise: float = 0.1,
        target_noise: float = 0.0,
        one_hot: bool = False,
        time_limit: int = 20,
    ) -> _CaptureTargetWrapper:
        """Construct the registered task through the production adapter.

        Args:
            agent_noise: Probability of an unintended adjacent agent move.
            target_noise: Probability of an unintended adjacent target move.
            one_hot: Whether to use the registered task's one-hot observations.
            time_limit: Maximum number of transitions before collection is truncated.

        Returns:
            _CaptureTargetWrapper: Owned non-rendered adapter initialized with seed seven.
        """
        environment = _CaptureTargetWrapper(
            key="CaptureTarget-6x6-1t-2a-v0",
            seed=7,
            time_limit=time_limit,
            render=False,
            agent_trans_noise=agent_noise,
            tgt_trans_noise=target_noise,
            obs_one_hot=one_hot,
        )
        self.addCleanup(environment.close)
        return environment

    def assert_same_positions(self, first: CaptureTarget, second: CaptureTarget) -> None:
        """Compare world coordinates independently of flickered target observations.

        Args:
            first: Initialized real simulator used as the reference trajectory.
            second: Simulator receiving identical actions and environment seeds.

        Returns:
            None: Requires identical agent and target coordinates in their original order.
        """
        np.testing.assert_array_equal(first.agent_positions, second.agent_positions)
        np.testing.assert_array_equal(first.target_positions, second.target_positions)

    def test_joint_spaces_cover_reset_and_step(self) -> None:
        """Check that sampled joint actions and emitted observations match Gymnasium."""
        for one_hot in (False, True):
            environment = self.make_environment(one_hot=one_hot)
            observation, _ = environment.reset(seed=19)
            self.assertTrue(environment.observation_space.contains(observation))
            actions = environment.action_space.sample()
            self.assertEqual(len(actions), environment.n_agent)
            observation, *_ = environment.step(actions)
            self.assertTrue(environment.observation_space.contains(observation))
            self.assertEqual(observation.shape[1], environment.obs_size[0])

    def test_bad_noise_and_boolean_settings_fail_at_construction(self) -> None:
        """Check simulator inputs before the first layout or movement draw.

        Returns:
            None. Neither numeric strings nor booleans supply a probability.
            Endpoints are valid for movement noise and observation flicker.
        """
        for field in ("target_flick_prob", "agent_trans_noise", "tgt_trans_noise"):
            for value in (True, False, "0.5", None, -0.01, 1.01, np.inf, np.nan):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        CaptureTarget(1, 2, (6, 6), **{field: value})
            for value in (0, 1, np.float32(0.5)):
                with closing(CaptureTarget(1, 2, (6, 6), **{field: value})) as env:
                    env.reset(seed=39)
                    self.assertTrue(np.isfinite(env.step([0, 2])[0]).all())
        for field in ("obs_one_hot", "tgt_avoid_agent"):
            for value in (1, 0, "False", None):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        CaptureTarget(1, 2, (6, 6), **{field: value})

    def test_invalid_joint_action_preserves_the_next_transition(self) -> None:
        """Check that rejecting an action does not spend a step or sample movement noise.

        Returns:
            None. A corrected action after any rejection reproduces the same
            positions, observation flicker, episode flags and random stream.
        """
        env = self.make_environment(agent_noise=0.3, target_noise=0.2)
        reference = self.make_environment(agent_noise=0.3, target_noise=0.2)
        env.reset(seed=39)
        reference.reset(seed=39)
        for invalid in ([0], [0, 4, 1], [-1, 4], [0, 5], [0, 1.5], [0, True], [[0, 1], [2]]):
            with self.subTest(actions=invalid):
                with self.assertRaises(ValueError):
                    env.step(invalid)
                self.assertEqual(env.step_n, 0)
                self.assert_same_positions(reference, env)
                self.assertEqual(
                    env.np_random.bit_generator.state,
                    reference.np_random.bit_generator.state,
                )
        actual = env.step(np.array([[0], [4]], dtype=np.int64))
        expected = reference.step([0, 4])
        self.assert_same_positions(reference, env)
        np.testing.assert_array_equal(actual[0], expected[0])
        self.assertEqual(actual[1:], expected[1:])
        self.assertEqual(env.np_random.bit_generator.state, reference.np_random.bit_generator.state)

    def test_native_rollouts_ignore_global_randomness_for_both_noise_sources(self) -> None:
        """Reproduce whole episodes with each noise source, target policy, and encoding.

        Returns:
            None: Different global seeds leave positions, observations, rewards and both
            native ending flags identical at every transition, including the final one.
        """
        for one_hot in (False, True):
            for avoid_agents in (False, True):
                for agent_noise, target_noise in ((0.1, 0.0), (0.0, 0.3), (0.2, 0.3), (0, 0)):
                    with self.subTest(
                        one_hot=one_hot,
                        avoid_agents=avoid_agents,
                        agent_noise=agent_noise,
                        target_noise=target_noise,
                    ):
                        first = self.make_environment(
                            agent_noise, target_noise, one_hot, avoid_agents
                        )
                        second = self.make_environment(
                            agent_noise, target_noise, one_hot, avoid_agents
                        )
                        np.random.seed(101)
                        initial, info = first.reset(seed=7)
                        np.random.seed(202)
                        repeated, repeated_info = second.reset(seed=7)
                        np.testing.assert_array_equal(initial, repeated)
                        self.assertEqual(info, repeated_info)
                        self.assert_same_positions(first, second)
                        for step in range(first.terminate_step):
                            actions = [step % 4, (step + 1) % 4]
                            np.random.seed(100 + step)
                            actual = first.step(actions)
                            np.random.seed(200 + step)
                            replay = second.step(actions)
                            np.testing.assert_array_equal(actual[0], replay[0])
                            self.assertEqual(actual[1:], replay[1:])
                            self.assert_same_positions(first, second)
                            self.assertTrue(np.isfinite(actual[0]).all())
                            if actual[2] or any(actual[3]):
                                break
                        self.assertTrue(actual[2] or all(actual[3]))

    def test_explicit_and_legacy_seeds_replay_movement_after_reset(self) -> None:
        """Restart the same instance's layout, observations, and subsequent noise samples.

        Returns:
            None: reset(seed=n) and seed(n); reset() reproduce the same movement stream
            after intervening transitions and unrelated global draws.
        """
        environment = self.make_environment()
        initial, _ = environment.reset(seed=23)
        initial_agents = environment.agent_positions.copy()
        initial_target = environment.target_positions.copy()
        expected = np.stack([environment.translation(i % 4, noise=0.3) for i in range(64)])
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                environment.step([0, 1])
                np.random.random(100)
                if legacy:
                    self.assertEqual(environment.seed(23), 23)
                    replay, _ = environment.reset()
                else:
                    replay, _ = environment.reset(seed=23)
                np.testing.assert_array_equal(replay, initial)
                np.testing.assert_array_equal(environment.agent_positions, initial_agents)
                np.testing.assert_array_equal(environment.target_positions, initial_target)
                samples = np.stack(
                    [environment.translation(i % 4, noise=0.3) for i in range(64)]
                )
                np.testing.assert_array_equal(samples, expected)

    def test_different_environment_seeds_select_different_movement_noise(self) -> None:
        """Hold the global stream and intended directions fixed while changing task seeds.

        Returns:
            None: The environment seed actually changes noise outcomes for identical inputs.
        """
        environment = self.make_environment()
        sequences = set()
        for seed in range(8):
            environment.reset(seed=seed)
            np.random.seed(91)
            samples = np.stack([environment.translation(0, noise=0.3) for _ in range(64)])
            sequences.add(tuple(samples.ravel()))
        self.assertGreater(len(sequences), 1)

    def test_continuing_resets_ignore_interleaved_environments(self) -> None:
        """Continue default and explicit seed streams across episodes without rewinding.

        Returns:
            None: seed(None) consumes no draws; unseeded resets advance equally despite
            another simulator's steps, action samples, and global NumPy interference.
        """
        first = self.make_environment(target_noise=0.3)
        second = self.make_environment(target_noise=0.3)
        unrelated = self.make_environment()
        self.assertEqual(first.seed(), 1)
        self.assertEqual(second.seed(), 1)
        layouts: List[Tuple[int, ...]] = []
        for episode, seed in enumerate((None, 23, None, None)):
            first_observations, _ = first.reset(seed=seed)
            self.assertEqual(first.seed(None), 1 if episode == 0 else 23)
            np.random.seed(episode + 101)
            np.random.random(31)
            unrelated.reset(seed=episode)
            unrelated.step(unrelated.action_space_batch_sample(0))
            second_observations, _ = second.reset(seed=seed)
            np.testing.assert_array_equal(first_observations, second_observations)
            self.assert_same_positions(first, second)
            layouts.append(tuple(int(value) for value in first.agent_positions.ravel()))
            for step in range(5):
                actions = [step % 4, (step + 1) % 4]
                actual = first.step(actions)
                np.random.random(17)
                replay = second.step(actions)
                np.testing.assert_array_equal(actual[0], replay[0])
                self.assertEqual(actual[1:], replay[1:])
                self.assert_same_positions(first, second)
                if actual[2] or any(actual[3]):
                    break
        self.assertGreater(len(set(layouts[1:])), 1)

    def test_backend_does_not_consume_global_numpy_state_even_without_noise(self) -> None:
        """Keep all simulator randomness independent of the legacy global NumPy generator.

        Returns:
            None: Construction, seeded/unseeded resets, action sampling and real steps
            leave every component of the global RNG state exactly unchanged.
        """
        for agent_noise, target_noise in ((0.0, 0.0), (0.1, 0.3)):
            with self.subTest(agent_noise=agent_noise, target_noise=target_noise):
                np.random.seed(91)
                before = np.random.get_state()
                environment = self.make_environment(agent_noise, target_noise)
                environment.reset()
                environment.reset(seed=7)
                environment.seed(None)
                environment.action_space_sample(0)
                environment.action_space_batch_sample(1)
                environment.reset(seed=None)
                for _ in range(6):
                    transition = environment.step([0, 1])
                    if transition[2] or any(transition[3]):
                        break
                after = np.random.get_state()
                self.assertEqual(before[0], after[0])
                np.testing.assert_array_equal(before[1], after[1])
                self.assertEqual(before[2:], after[2:])

    def test_noise_probabilities_and_wrapping_preserve_movement_rules(self) -> None:
        """Check intended moves, both lateral alternatives, stationary actions, and wrapping.

        Returns:
            None: Noise zero is deterministic; noise one chooses only lateral moves;
            intermediate noise retains its intended/symmetric probabilities on a fixed seed.
        """
        environment = self.make_environment()
        intended = ((0, 1), (0, -1), (-1, 0), (1, 0), (0, 0))
        lateral = (
            {(-1, 0), (1, 0)},
            {(-1, 0), (1, 0)},
            {(0, -1), (0, 1)},
            {(0, -1), (0, 1)},
            {(0, 0)},
        )
        for direction in range(5):
            with self.subTest(direction=direction):
                environment.seed(37)
                for _ in range(16):
                    np.testing.assert_array_equal(
                        environment.translation(direction, noise=0.0), intended[direction]
                    )
                samples = {
                    tuple(environment.translation(direction, noise=1.0)) for _ in range(128)
                }
                self.assertEqual(samples, lateral[direction])

        environment.seed(37)
        samples = np.stack([environment.translation(0, noise=0.2) for _ in range(4000)])
        # Wide margins around 0.1/0.8/0.1 catch altered probabilities without a tight
        # statistical threshold or reliance on one NumPy version's exact draw sequence.
        for displacement, probability in (((-1, 0), 0.1), ((0, 1), 0.8), ((1, 0), 0.1)):
            frequency = float(np.mean(np.all(samples == displacement, axis=1)))
            self.assertAlmostEqual(frequency, probability, delta=0.025)
        np.testing.assert_array_equal(
            environment.move(
                np.array([[0, 5], [5, 0], [0, 2], [5, 3], [2, 2]]),
                [0, 1, 2, 3, 4],
                noise=0.0,
            ),
            [[0, 0], [5, 5], [5, 2], [0, 3], [2, 2]],
        )

    def test_wrapper_reproduces_complete_episodes_and_subsequent_resets(self) -> None:
        """Carry constructor/reset seeds through both encodings and noisy movement paths.

        Returns:
            None: Paired real wrappers preserve exact observations, centralized states,
            positions, rewards, and endings across continued and explicitly restarted episodes.
        """
        for one_hot in (False, True):
            for agent_noise, target_noise in ((0.1, 0.0), (0.0, 0.3), (0.2, 0.3)):
                with self.subTest(
                    one_hot=one_hot, agent_noise=agent_noise, target_noise=target_noise
                ):
                    first = self.make_wrapper(agent_noise, target_noise, one_hot)
                    second = self.make_wrapper(agent_noise, target_noise, one_hot)
                    for episode, seed in enumerate((None, None, 7, None)):
                        first_obs, first_state = first.reset(seed=seed)
                        np.random.seed(200 + episode)
                        np.random.random(37)
                        second_obs, second_state = second.reset(seed=seed)
                        np.testing.assert_array_equal(first_obs, second_obs)
                        np.testing.assert_array_equal(first_state, second_state)
                        for step in range(first.episode_limit):
                            actions = [step % 4, (step + 1) % 4]
                            actual = first.step(actions)
                            np.random.random(17)
                            replay = second.step(actions)
                            self.assertEqual(actual, replay)
                            np.testing.assert_array_equal(first.get_obs(), second.get_obs())
                            np.testing.assert_array_equal(first.get_state(), second.get_state())
                            self.assert_same_positions(
                                first.original_env.unwrapped, second.original_env.unwrapped
                            )
                            if actual[1]:
                                break
                        self.assertTrue(actual[1])
                        self.assertTrue(np.isfinite(first.get_state()).all())

    def test_escape_options_choose_independent_moves_through_the_wrapper(self) -> None:
        """Check each distance and threat rule against known moves on the 6x6 board.

        Returns:
            None. With both agents stationary, seed 39 exposes the horizontal
            seam and seed 279 the vertical seam. The wrapper reports the
            resulting position and the one-step timeout in either encoding.
        """
        for wrapped, all_agents, one_hot in product((False, True), repeat=3):
            with self.subTest(wrapped=wrapped, all_agents=all_agents, one_hot=one_hot), closing(
                _CaptureTargetWrapper(
                    key="CaptureTarget-6x6-1t-2a-v0",
                    time_limit=1,
                    target_flick_prob=0.0,
                    obs_one_hot=one_hot,
                    tgt_wrapped_distance=wrapped,
                    tgt_avoid_all_agents=all_agents,
                )
            ) as env:
                # Each tuple lists the original choice, all agents only,
                # wrapped distances only and both options together.
                for seed, cells in (
                    (39, ((0, 3), (5, 4), (4, 3), (4, 3))),
                    (279, ((3, 5), (2, 0), (3, 1), (3, 1))),
                ):
                    env.reset(seed=seed)
                    self.assertEqual(env.step([4, 4]), (0.0, True, {"episode_limit": True}))
                    goal = cells[2 * int(wrapped) + int(all_agents)]
                    native = env.original_env.unwrapped
                    np.testing.assert_array_equal(native.target_positions, [goal])
                    for obs in env.get_obs():
                        if one_hot:
                            self.assertEqual(np.argmax(obs[36:]), goal[1] * 6 + goal[0])
                        else:
                            np.testing.assert_allclose(obs[2:], np.asarray(goal) / 2.5)
                    state = np.concatenate(env.get_obs()).astype(np.float32)
                    np.testing.assert_array_equal(env.get_state(), state)

    def test_escape_uses_all_agents_and_preserves_seeded_ties(self) -> None:
        """Check tied threats, a third pursuer and the explicit pair-sum helper.

        Returns:
            None. The all-agent policy is invariant to agent order and samples
            tied best directions from the simulator stream. Rectangular axes
            wrap independently, and staying put remains a candidate.
        """
        for wrapped in (False, True):
            env = CaptureTarget(
                1,
                2,
                (6, 6),
                tgt_wrapped_distance=wrapped,
                tgt_avoid_all_agents=True,
            )
            self.addCleanup(env.close)
            # The target sits between two agents. Only west and east keep a
            # distance of sqrt(2) from both pursuers.
            env.reset(seed=50)
            expected = env.np_random.choice([2, 3], size=20)
            for order in (1, -1):
                env.reset(seed=50)
                env.agent_positions = env.agent_positions[::order].copy()
                actual = [env.get_tgt_moves()[0] for _ in range(20)]
                np.testing.assert_array_equal(actual, expected)

        rectangular = CaptureTarget(
            1,
            3,
            (7, 4),
            tgt_wrapped_distance=True,
            tgt_avoid_all_agents=True,
        )
        self.addCleanup(rectangular.close)
        rectangular.reset(seed=2)
        self.assertEqual(rectangular.get_tgt_moves().tolist(), [0])
        self.assertEqual(rectangular.get_tgt_moves(single=False).tolist(), [2])
        rectangular.reset(seed=8)
        self.assertEqual(rectangular.get_tgt_moves().tolist(), [4])

    def test_joint_escape_preserves_target_noise_and_multistep_capture(self) -> None:
        """Check reachable and unreachable starts with both escape options enabled.

        Returns:
            None. A nearby agent can pursue a noiseless target from seed 10.
            At seed 5 both agents start out of reach, and only the noisy
            target permits capture on the last allowed move.
        """
        chase = [(2, 0), (1, 1), (1, 3), (1, 1), (2, 0)]
        distant = [(2, 3), (2, 0), (4, 3)]
        for seed, noise, actions, won in (
            (10, 0.0, chase, True),
            (5, 0.0, distant, False),
            (5, 0.1, distant, True),
        ):
            with self.subTest(seed=seed, noise=noise), closing(
                _CaptureTargetWrapper(
                    key="CaptureTarget-6x6-1t-2a-v0",
                    time_limit=len(actions),
                    agent_trans_noise=0.0,
                    tgt_trans_noise=noise,
                    tgt_wrapped_distance=True,
                    tgt_avoid_all_agents=True,
                )
            ) as env:
                env.reset(seed=seed)
                for move in actions[:-1]:
                    self.assertEqual(env.step(move), (0.0, False, {"episode_limit": False}))
                self.assertEqual(
                    env.step(actions[-1]),
                    (float(won), True, {"episode_limit": not won}),
                )

    def test_escape_options_validate_booleans_and_leave_random_targets_unchanged(self) -> None:
        """Check invalid switches and random target behavior with both enabled.

        Returns:
            None. Random targets keep the same observations, motion noise,
            rewards, endings and generator state across continuing resets.
        """
        for field in ("tgt_wrapped_distance", "tgt_avoid_all_agents"):
            for invalid in (0, 1, None, "False"):
                with self.subTest(field=field, value=invalid):
                    with self.assertRaisesRegex(ValueError, field):
                        CaptureTarget(1, 2, (6, 6), **{field: invalid})
        original = self.make_environment(target_noise=0.2, avoid_agents=False)
        changed = CaptureTarget(
            1,
            2,
            (6, 6),
            terminate_step=40,
            tgt_trans_noise=0.2,
            tgt_avoid_agent=False,
            tgt_wrapped_distance=True,
            tgt_avoid_all_agents=True,
        )
        self.addCleanup(changed.close)
        for seed in (50, None):
            original.reset(seed=seed)
            changed.reset(seed=seed)
            for actions in product(range(5), repeat=2):
                expected = original.step(actions)
                actual = changed.step(actions)
                self.assert_same_positions(original, changed)
                np.testing.assert_array_equal(actual[0], expected[0])
                self.assertEqual(actual[1:], expected[1:])
                if actual[2]:
                    break
            self.assertEqual(
                original.np_random.bit_generator.state,
                changed.np_random.bit_generator.state,
            )

    def test_capture_filter_replays_full_layout_and_flicker_draws(self) -> None:
        """Check valid and rejected layouts under both observation encodings.

        Returns:
            None. A shared capture skips a full reset, including visibility
            draws. A single agent on the target leaves the original stream intact.
        """
        for one_hot in (False, True):
            original = self.make_environment(one_hot=one_hot)
            with self.subTest(one_hot=one_hot), closing(
                CaptureTarget(1, 2, (6, 6), obs_one_hot=one_hot, avoid_initial_capture=True)
            ) as filtered:
                for seed in (935, None, 14):
                    expected, _ = original.reset(seed=seed)
                    if seed == 935:
                        self.assertTrue(original.target_captured())
                        expected, _ = original.reset()
                    if seed == 14:
                        on_target = original.agent_positions == original.target_positions[0]
                        self.assertEqual(np.count_nonzero(on_target.all(axis=1)), 1)
                    actual, _ = filtered.reset(seed=seed)
                    self.assertFalse(filtered.target_captured())
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(
                        filtered.agent_positions,
                        original.agent_positions,
                    )
                    np.testing.assert_array_equal(
                        filtered.target_positions,
                        original.target_positions,
                    )
                    self.assertEqual(
                        filtered.np_random.bit_generator.state,
                        original.np_random.bit_generator.state,
                    )

    def test_capture_filter_allows_first_move_and_limits_retries(self) -> None:
        """Exercise the registered wrapper, including a failed reset and recovery.

        Returns:
            None. Invalid flags and repeated captures fail clearly. Both agents
            can still reach the target on the first step of a one-step episode.
        """
        with self.assertRaisesRegex(ValueError, "avoid_initial_capture"):
            CaptureTarget(1, 2, (6, 6), avoid_initial_capture=1)
        with closing(
            _CaptureTargetWrapper(
                key="CaptureTarget-6x6-1t-2a-v0",
                time_limit=1,
                agent_trans_noise=0.0,
                avoid_initial_capture=True,
            )
        ) as wrapper:
            native = wrapper.original_env.unwrapped
            wrapper.reset(seed=935)
            self.assertFalse(native.target_captured())
            positions = [np.zeros(2, dtype=int) for _ in range(64 * 3)]
            with patch.object(native, "rand_position", side_effect=positions) as draw:
                with self.assertRaisesRegex(RuntimeError, "CaptureTarget.*64"):
                    wrapper.reset()
                self.assertEqual(draw.call_count, len(positions))
            wrapper.reset(seed=34)
            self.assertFalse(native.target_captured())
            self.assertEqual(native.step([0, 1])[1], [1.0, 1.0])
            wrapper.reset(seed=34)
            self.assertEqual(wrapper.step([0, 1]), (1.0, True, {"episode_limit": False}))

    def test_single_cell_axes_have_finite_normalized_coordinates(self) -> None:
        """Check vector observations on narrow boards with either axis fixed.

        Returns:
            None. A one-cell axis stays at zero while the other axis keeps
            its usual scale, including the endpoint on a two-cell axis.
        """
        for grid in ((1, 2), (2, 1), (1, 1)):
            with self.subTest(grid=grid), closing(
                CaptureTarget(1, 2, grid, target_flick_prob=0.0)
            ) as env, np.errstate(divide="raise", invalid="raise"):
                initial, _ = env.reset(seed=1)
                self.assertTrue(env.observation_space.contains(initial))
                self.assertTrue(np.isfinite(initial).all())
                obs = env.step([0, 3])[0]
                expected = np.concatenate(
                    (env.agent_positions, np.repeat(env.target_positions, 2, axis=0)),
                    axis=1,
                )
                np.testing.assert_array_equal(obs, 2.0 * expected)

    def test_debug_output_respects_target_flicker_in_both_encodings(self) -> None:
        """Compare printed target coordinates with each agent's actual visibility.

        Returns:
            None. Hidden targets display the missing-coordinate marker in
            both encodings and visible targets display the sampled position.
        """
        for one_hot, hidden in product((False, True), repeat=2):
            with self.subTest(one_hot=one_hot, hidden=hidden), closing(
                CaptureTarget(1, 2, (6, 6), obs_one_hot=one_hot, target_flick_prob=float(hidden))
            ) as env:
                env.reset(seed=39)
                output = StringIO()
                with redirect_stdout(output):
                    obs = env.get_obs(debug=True)
                location = "[-1 -1]" if hidden else "[5 3]"
                report = " ".join(output.getvalue().split())
                self.assertEqual(report.count("tgt_loc " + location), 2)
                target = obs[:, obs.shape[1] // 2 :]
                self.assertEqual(np.all(target == (0.0 if one_hot else -1.0)), hidden)

    def test_debug_step_reports_capture_before_target_movement(self) -> None:
        """Check diagnostics with and without a target action on the first step.

        Returns:
            None. A joint capture before the target moves has no target action
            to print. The transition and random stream match a normal step.
        """
        env = self.make_environment(agent_noise=0.0)
        for seed, actions, captured in ((34, [0, 1], True), (0, [4, 4], False)):
            with self.subTest(seed=seed):
                env.reset(seed=seed)
                expected = env.step(actions)
                state = env.np_random.bit_generator.state
                env.reset(seed=seed)
                output = StringIO()
                with patch.object(env, "render") as render, redirect_stdout(output):
                    actual = env.step(actions, debug=True)
                render.assert_called_once_with()
                self.assertEqual(bool(actual[2]), captured)
                report = " ".join(output.getvalue().split())
                self.assertEqual("Target captured before moving" in report, captured)
                self.assertEqual("Target action" in report, not captured)
                np.testing.assert_array_equal(actual[0], expected[0])
                self.assertEqual(actual[1:], expected[1:])
                self.assertEqual(env.np_random.bit_generator.state, state)

    def test_wrapper_preserves_capture_and_time_limit_semantics(self) -> None:
        """Exercise actual capture and a truncation on the same one-step budget boundary.

        Returns:
            None. A cooperative capture gives the team one point and ends the
            task. A timeout without capture pays zero and preserves bootstrapping.
        """
        environment = self.make_wrapper(agent_noise=0.0, target_noise=0.0, time_limit=1)
        backend = environment.original_env.unwrapped
        environment.reset(seed=7)
        backend.agent_positions = np.array([[2, 2], [2, 2]])
        backend.target_positions = np.array([[2, 3]])
        self.assertEqual(environment.step([0, 0]), (1.0, True, {"episode_limit": False}))
        np.testing.assert_array_equal(backend.agent_positions, [[2, 3], [2, 3]])

        environment.reset(seed=7)
        backend.agent_positions = np.array([[0, 0], [0, 1]])
        backend.target_positions = np.array([[5, 5]])
        self.assertEqual(environment.step([4, 4]), (0.0, True, {"episode_limit": True}))
        self.assertTrue(np.isfinite(environment.get_state()).all())


if __name__ == "__main__":
    unittest.main()
