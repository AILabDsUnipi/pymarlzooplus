from __future__ import annotations

import unittest
from typing import List, Tuple
from unittest import mock

import numpy as np

from pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py.environment import BoxPushing
from pymarlzooplus.envs.boxpushing_wrapper import _BoxPushingWrapper


AgentLayout = Tuple[Tuple[float, float, int], ...]


def agent_layout(environment: BoxPushing) -> AgentLayout:
    """Capture positions and orientations that local observations may not distinguish.

    Args:
        environment: Real Box Pushing backend whose agents have been initialized.

    Returns:
        AgentLayout: Immutable coordinates and direction indices in agent order.
    """
    return tuple(
        (float(agent.xcoord), float(agent.ycoord), int(agent.ori))
        for agent in environment.agents
    )


class TestBoxPushingSeeding(unittest.TestCase):
    """Exercise bounded starting positions and owned random streams through real simulators."""

    def setUp(self) -> None:
        """Restore global NumPy state after deliberate interference in each test.

        Returns:
            None: Registers cleanup so this suite cannot change another test's random stream.
        """
        self.addCleanup(np.random.set_state, np.random.get_state())

    def make_environment(
        self,
        random_init: bool = True,
        grid_dim: Tuple[int, int] = (8, 8),
    ) -> BoxPushing:
        """Create a real backend and retain ownership until test cleanup.

        Args:
            random_init: Whether to sample agent positions and directions.
            grid_dim: Board width and height, including wider boards with the same box layout.

        Returns:
            BoxPushing: Non-rendered simulator, closed even when an assertion fails.
        """
        environment = BoxPushing(n_agent=2, grid_dim=grid_dim, random_init=random_init)
        self.addCleanup(environment.close)
        return environment

    def make_wrapper(self, seed: int) -> _BoxPushingWrapper:
        """Construct the registered Box Pushing task through the actual adapter.

        Args:
            seed: Seed forwarded by the wrapper to its backend before the first reset.

        Returns:
            _BoxPushingWrapper: Owned adapter with a short episode budget and no rendering.
        """
        environment = _BoxPushingWrapper(
            key="BoxPushing-6x6-2a-v0",
            seed=seed,
            time_limit=10,
            render=False,
        )
        self.addCleanup(environment.close)
        return environment

    def assert_agent_bounds(self, environment: BoxPushing) -> None:
        """Require both agents to start at cell centers inside the configured board.

        Args:
            environment: Real backend after construction or reset.

        Returns:
            None: Checks horizontal bounds, the existing three starting rows, and directions.
        """
        for agent in environment.agents:
            with self.subTest(agent=agent.idx):
                self.assertGreaterEqual(agent.xcoord, 0.5)
                self.assertLessEqual(agent.xcoord, environment.xlen - 0.5)
                self.assertEqual(agent.xcoord % 1, 0.5)
                self.assertIn(agent.ycoord, (0.5, 1.5, 2.5))
                self.assertLessEqual(agent.ycoord, environment.ylen - 0.5)
                self.assertIn(agent.ori, range(4))

    def test_joint_spaces_cover_reset_and_step(self) -> None:
        """Check that sampled joint actions and emitted observations match Gymnasium."""
        environment = self.make_environment()
        observation, _ = environment.reset(seed=19)
        self.assertTrue(environment.observation_space.contains(observation))
        actions = environment.action_space.sample()
        self.assertEqual(len(actions), environment.n_agent)
        observation, *_ = environment.step(actions)
        self.assertTrue(environment.observation_space.contains(observation))
        self.assertEqual(observation.shape[1], environment.obs_size[0])

    def test_random_init_requires_an_explicit_boolean(self) -> None:
        """Check initialization mode before the first agent layout is sampled.

        Returns:
            None. A truthy string such as "False" cannot select random starts.
        """
        for value in (1, 0, "False", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "random_init"):
                BoxPushing(2, (6, 6), random_init=value)

    def test_invalid_joint_action_leaves_board_and_budget_unchanged(self) -> None:
        """Reject a bad second action before applying a valid first move.

        Returns:
            None. Neither movement mode spends a step or changes agents,
            boxes or push state. A corrected move still gets the full budget.
        """
        for simultaneous in (False, True):
            env = BoxPushing(
                2,
                (6, 6),
                random_init=False,
                terminate_step=2,
                simultaneous_moves=simultaneous,
            )
            self.addCleanup(env.close)
            env.reset(seed=39)
            before = agent_layout(env)
            boxes = [(box.xcoord, box.ycoord) for box in env.boxes]
            for invalid in ([0], [0, 3, 1], [-1, 3], [0, 4], [0, 0.5], [0, False], [0, "1"]):
                with self.subTest(simultaneous=simultaneous, actions=invalid):
                    with self.assertRaises(ValueError):
                        env.step(invalid)
                    self.assertEqual(env.count_step, 0)
                    self.assertEqual(agent_layout(env), before)
                    self.assertEqual([agent.cur_action for agent in env.agents], [None, None])
                    self.assertEqual([(box.xcoord, box.ycoord) for box in env.boxes], boxes)
                    self.assertFalse(env.pushing_big_box)
            outcome = env.step(np.array([[0], [3]], dtype=np.int64))
            self.assertEqual(outcome[3], [False, False])
            self.assertNotEqual(agent_layout(env), before)
            self.assertEqual(env.step([3, 3])[3], [True, True])

    def test_constructor_respects_configured_grid_width(self) -> None:
        """Check the default seed before reset on narrow, original, and wider boards.

        Returns:
            None: The first layout is in bounds on 4x4, 6x6, 8x8, and 10x6 grids.
        """
        for grid in ((4, 4), (6, 6), (8, 8), (10, 6)):
            with self.subTest(grid=grid):
                self.assert_agent_bounds(self.make_environment(grid_dim=grid))

    def test_seeded_and_continuing_resets_cover_only_legal_columns(self) -> None:
        """Check 1,000 seeds and their next resets for each grid width.

        Returns:
            None: All columns can be sampled, all starts are in bounds, and the
                intended three starting rows and four orientations remain available.
        """
        for grid in ((4, 4), (6, 6), (8, 8), (10, 6)):
            with self.subTest(grid=grid):
                environment = self.make_environment(grid_dim=grid)
                layouts: List[AgentLayout] = []
                for seed in range(1000):
                    environment.reset(seed=seed)
                    layouts.append(agent_layout(environment))
                    environment.reset()
                    layouts.append(agent_layout(environment))
                samples = np.asarray(layouts)
                self.assertEqual(set(samples[..., 0].ravel()), {x + 0.5 for x in range(grid[0])})
                self.assertEqual(set(samples[..., 1].ravel()), {0.5, 1.5, 2.5})
                self.assertEqual(set(samples[..., 2].ravel()), {0, 1, 2, 3})

    def test_eight_column_default_layout_retains_existing_seed_result(self) -> None:
        """Keep the original eight-column layout's positions and orientations unchanged.

        Returns:
            None: Construction and explicit reseeding retain the pre-fix seed-one layout.
        """
        environment = self.make_environment(grid_dim=(8, 8))
        expected = ((6.5, 0.5, 1), (7.5, 0.5, 2))
        self.assertEqual(agent_layout(environment), expected)
        environment.reset(seed=1)
        self.assertEqual(agent_layout(environment), expected)

    def test_initial_cell_opt_in_reads_the_starting_board_without_a_step(self) -> None:
        """Check seeded first views against real observations after a stationary action.

        Returns:
            None. The default reports empty space. The opt-in shows the cell
            ahead in each observation and the centralized state. Both keep
            the same positions, random stream and complete one-step budget.
        """
        key = "BoxPushing-6x6-2a-v0"
        original = _BoxPushingWrapper(key=key, time_limit=1)
        self.addCleanup(original.close)
        observed = _BoxPushingWrapper(key=key, time_limit=1, observe_initial_cell=True)
        self.addCleanup(observed.close)
        reference = original.original_env.unwrapped
        native = observed.original_env.unwrapped
        # A wall, the other player, the large box and a small box respectively.
        for seed, agent, feature in ((0, 1, 3), (1, 0, 4), (36, 1, 1), (79, 0, 0)):
            with self.subTest(seed=seed):
                initial, _ = original.reset(seed=seed)
                obs, state = observed.reset(seed=seed)
                np.testing.assert_array_equal(initial, [[0, 0, 1, 0, 0]] * 2)
                np.testing.assert_array_equal(obs[agent], np.eye(5)[feature])
                np.testing.assert_array_equal(state, np.concatenate(obs))
                np.testing.assert_array_equal(native.old_observations, obs)
                self.assertEqual(agent_layout(native), agent_layout(reference))
                self.assertEqual(native.count_step, 0)
                self.assertEqual(
                    native.np_random.bit_generator.state,
                    reference.np_random.bit_generator.state,
                )
                expected = (-0.1, True, {"episode_limit": True})
                self.assertEqual(original.step([3, 3]), expected)
                np.testing.assert_array_equal(original.get_obs(), obs)
                self.assertEqual(observed.step([3, 3]), expected)
                np.testing.assert_array_equal(observed.get_obs(), obs)
        observed.reset(seed=0)
        self.assertEqual(observed.step([3, 0]), (-5.1, True, {"episode_limit": True}))

    def test_initial_cell_setting_requires_a_boolean_and_keeps_fixed_layouts(self) -> None:
        """Check the standalone setting without a Gymnasium adapter.

        Returns:
            None. Invalid values fail immediately. A fixed layout starts with
            clear cells in either mode and keeps its first action available.
        """
        for invalid in (0, 1, None, "False"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "initial_cell"):
                BoxPushing(2, (6, 6), observe_initial_cell=invalid)
        for enabled in (False, True):
            env = BoxPushing(2, (6, 6), random_init=False, observe_initial_cell=enabled)
            self.addCleanup(env.close)
            obs, _ = env.reset(seed=0)
            np.testing.assert_array_equal(obs, [[0, 0, 1, 0, 0]] * 2)
            self.assertEqual(env.count_step, 0)

    def test_overlap_opt_in_uses_first_clear_seeded_layout(self) -> None:
        """Compare filtered starts with consecutive unfiltered simulator resets.

        Returns:
            None. Both agents start on distinct free cells. The accepted layout,
            orientations and next random draw match the unfiltered stream,
            including after an unseeded reset and on wider boards.
        """
        for grid in ((4, 4), (6, 6), (8, 8), (10, 6)):
            reference = self.make_environment(grid_dim=grid)
            filtered = BoxPushing(2, grid, avoid_initial_overlap=True)
            self.addCleanup(filtered.close)
            small_a, small_b, large = reference.boxes
            blocked = {
                (small_a.xcoord, small_a.ycoord),
                (small_b.xcoord, small_b.ycoord),
                (large.xcoord - 0.5, large.ycoord),
                (large.xcoord + 0.5, large.ycoord),
            }
            rejected = 0
            for seed in (*range(64), None, None):
                with self.subTest(grid=grid, seed=seed):
                    reference.reset(seed=seed)
                    for _ in range(64):
                        cells = {(a.xcoord, a.ycoord) for a in reference.agents}
                        if len(cells) == 2 and cells.isdisjoint(blocked):
                            break
                        rejected += 1
                        reference.reset()
                    else:
                        self.fail("No clear reference layout")
                    obs, _ = filtered.reset(seed=seed)
                    self.assertEqual(agent_layout(filtered), agent_layout(reference))
                    self.assertEqual(
                        filtered.np_random.bit_generator.state,
                        reference.np_random.bit_generator.state,
                    )
                    np.testing.assert_array_equal(obs, [[0, 0, 1, 0, 0]] * 2)
                    self.assertEqual(filtered.count_step, 0)
            self.assertGreater(rejected, 0)

    def test_overlap_opt_in_is_independent_of_initial_sensor_and_fixed_starts(self) -> None:
        """Check registration, option validation and reset after box movement.

        Returns:
            None. The normal sensor reads the accepted board. Fixed layouts
            take no random draws, even when both options are enabled.
        """
        for invalid in (0, 1, None, "False"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "initial_overlap"):
                BoxPushing(2, (6, 6), avoid_initial_overlap=invalid)
        reference = self.make_environment(grid_dim=(6, 6))
        reference.reset(seed=10)
        first, second = agent_layout(reference)
        self.assertEqual(first, second)
        reference.reset()
        wrapper = _BoxPushingWrapper(
            key="BoxPushing-6x6-2a-v0",
            avoid_initial_overlap=True,
            observe_initial_cell=True,
            time_limit=1,
        )
        self.addCleanup(wrapper.close)
        obs, state = wrapper.reset(seed=10)
        self.assertEqual(agent_layout(wrapper.original_env.unwrapped), agent_layout(reference))
        np.testing.assert_array_equal(obs, reference.step([3, 3])[0])
        np.testing.assert_array_equal(state, np.concatenate(obs))
        self.assertEqual(wrapper.step([3, 3]), (-0.1, True, {"episode_limit": True}))
        fixed = BoxPushing(
            2,
            (4, 4),
            random_init=False,
            avoid_initial_overlap=True,
            observe_initial_cell=True,
        )
        self.addCleanup(fixed.close)
        initial = agent_layout(fixed)
        stream = fixed.np_random.bit_generator.state
        fixed.reset()
        for action in ([1, 3], [0, 3], [0, 3]):
            fixed.step(action)
        self.assertEqual(fixed.boxes[0].ycoord, 3.5)
        fixed.reset()
        self.assertEqual(agent_layout(fixed), initial)
        self.assertEqual(fixed.np_random.bit_generator.state, stream)

    def test_overlap_redraws_are_bounded(self) -> None:
        """Exercise a board on which no sampled position is free.

        Returns:
            None. Exhausting the draw budget fails instead of starting on a box.
        """
        env = BoxPushing(2, (4, 4), avoid_initial_overlap=True)
        self.addCleanup(env.close)
        with mock.patch.object(type(env.boxes[0]), "occupies", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "64"):
                env.reset(seed=0)

    def test_blocked_move_checks_only_the_destination(self) -> None:
        """Reproduce repeated collision penalties through real joint actions.

        Returns:
            None. When a teammate pushes a box under a player at either wall,
            a blocked move keeps both agents and boxes still. The team pays
            one penalty even on the last allowed step.
        """
        # Walk the right agent around the large box, then push the left small
        # box onto its cell. Mirror the path to exercise the other agent order.
        path = [[1, 0], [0, 0]] + [[3, 0]] * 2 + [[3, 2]] + [[3, 0]] * 3
        path += [[3, 1], [3, 0], [0, 3]]
        mirror = (0, 2, 1, 3)
        for right in (False, True):
            env = _BoxPushingWrapper(
                key="BoxPushing-6x6-2a-v0",
                random_init=False,
                time_limit=len(path) + 1,
                avoid_initial_overlap=True,
                observe_initial_cell=right,
            )
            self.addCleanup(env.close)
            env.reset(seed=0)
            native = env.original_env.unwrapped
            for a, b in path:
                actions = [mirror[b], mirror[a]] if right else [a, b]
                self.assertEqual(env.step(actions), (-0.1, False, {"episode_limit": False}))
            before = agent_layout(native)
            boxes = [(box.xcoord, box.ycoord) for box in native.boxes]
            self.assertEqual(before[0 if right else 1][:2], boxes[int(right)])
            actions = [0, 3] if right else [3, 0]
            self.assertEqual(env.step(actions), (-5.1, True, {"episode_limit": True}))
            self.assertEqual(agent_layout(native), before)
            self.assertEqual([(box.xcoord, box.ycoord) for box in native.boxes], boxes)

    def test_blocked_move_on_a_box_at_reset(self) -> None:
        """Check a sideways push and a wall hit in the original 4x4 distribution.

        Returns:
            None. Neither action can move the player backward or apply
            additional penalties for boxes on the original cell.
        """
        env = self.make_environment(grid_dim=(4, 4))
        for seed, actions in ((6, [0, 3]), (10, [3, 0])):
            with self.subTest(seed=seed):
                env.reset(seed=seed)
                before = agent_layout(env)
                _, rewards, done, truncated, _ = env.step(actions)
                self.assertEqual(rewards, [-5.1, -5.1])
                self.assertEqual(agent_layout(env), before)
                self.assertFalse(done)
                self.assertFalse(any(truncated))

    def test_simultaneous_moves_use_the_same_box_positions_for_both_agents(self) -> None:
        """Swap agent IDs in a sideways approach during a small box push.

        Returns:
            None. The default retains agent zero's priority. In simultaneous
            mode the old cell is blocked and the destination is initially free
            for both orders. Delivery on the last allowed step stays terminal.
        """
        # The two seeds swap the same north-facing pair. One agent pushes
        # while the other approaches the left small box from the east.
        cases = (
            ([(3, 0), (3, 1)], 3.5, False, (-0.1, -5.1), -5.1),
            ([(3, 0), (3, 0), (3, 1)], 4.5, False, (-5.1, -0.1), -0.1),
            ([(3, 0), (3, 0), (0, 1)], 4.5, True, (9.9, 4.9), 4.9),
        )
        for enabled in (False, True):
            options = {"simultaneous_moves": True} if enabled else {}
            env = _BoxPushingWrapper(key="BoxPushing-6x6-2a-v0", time_limit=4, **options)
            self.addCleanup(env.close)
            native = env.original_env.unwrapped
            for path, row, delivered, scores, joint_score in cases:
                for pusher, seed in enumerate((695, 8182)):
                    with self.subTest(enabled=enabled, path=path, seed=seed):
                        env.reset(seed=seed)
                        for pair in path:
                            actions = pair if pusher == 0 else pair[::-1]
                            expected = (-0.1, False, {"episode_limit": False})
                            self.assertEqual(env.step(actions), expected)
                        box = native.boxes[0]
                        self.assertEqual(agent_layout(native)[1 - pusher], (1.5, row, 3))
                        old_row = box.ycoord
                        score, done, info = env.step([0, 0])
                        self.assertEqual(score, joint_score if enabled else scores[pusher])
                        at_limit = len(path) + 1 == env.episode_limit
                        self.assertEqual(done, delivered or at_limit)
                        self.assertEqual(info, {"episode_limit": at_limit and not delivered})
                        self.assertEqual(box.ycoord, old_row + 1)
                        self.assertEqual(agent_layout(native)[pusher], (0.5, old_row, 0))
                        if enabled:
                            expected_x = 1.5 if row == old_row else 0.5
                            self.assertEqual(
                                agent_layout(native)[1 - pusher],
                                (expected_x, row, 3),
                            )
                        state = np.concatenate(env.get_obs())
                        np.testing.assert_array_equal(env.get_state(), state)

    def test_simultaneous_pushes_count_each_box_once(self) -> None:
        """Exercise shared and separate small pushes and the joint large push.

        Returns:
            None. Two agents behind one small box advance it once per step.
            Independent deliveries and cooperative pushes keep their full scores.
        """
        for invalid in (0, 1, None, "False"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "simultaneous"):
                BoxPushing(2, (6, 6), simultaneous_moves=invalid)
        env = BoxPushing(2, (6, 6), simultaneous_moves=True)
        self.addCleanup(env.close)
        env.reset(seed=1312)
        self.assertEqual(agent_layout(env), ((0.5, 2.5, 0),) * 2)
        for row, score, done in ((4.5, -0.1, False), (5.5, 9.9, True)):
            _, rewards, terminal, _, _ = env.step([0, 0])
            self.assertEqual(env.boxes[0].ycoord, row)
            self.assertEqual(rewards, [score, score])
            self.assertEqual(bool(terminal), done)
        self.assertEqual(env.single_small_box, 1)

        fixed = BoxPushing(2, (6, 6), random_init=False, simultaneous_moves=True)
        self.addCleanup(fixed.close)
        for setup, score in (([[1, 2]], 19.9), ([[0, 0], [0, 0], [1, 2]], 99.9)):
            fixed.reset()
            for actions in setup + [[0, 0]] * 2:
                self.assertEqual(fixed.step(actions)[1:3], ([-0.1, -0.1], 0))
            self.assertEqual(fixed.step([0, 0])[1:3], ([score, score], 1))
        self.assertEqual(fixed.both_small_box, 1)
        self.assertEqual(fixed.big_box, 1)

    def test_simultaneous_push_stops_at_the_goal_in_both_orders(self) -> None:
        """Move one agent onto the path of a box and advance both together.

        Returns:
            None. A player already standing on the box cannot push it a
            second time after the first player delivers it in the same step.
        """
        env = BoxPushing(2, (6, 6), simultaneous_moves=True)
        self.addCleanup(env.close)
        path = [(3, 0), (3, 0), (3, 1), (3, 0), (3, 2), (0, 3)]
        for seed, order in ((695, 1), (8182, -1)):
            with self.subTest(seed=seed):
                env.reset(seed=seed)
                for actions in path:
                    self.assertEqual(env.step(actions[::order])[1:3], ([-0.1, -0.1], 0))
                self.assertEqual(agent_layout(env)[::order], ((0.5, 3.5, 0), (0.5, 4.5, 0)))
                self.assertEqual(env.boxes[0].ycoord, 4.5)
                self.assertEqual(env.step([0, 0])[1:3], ([9.9, 9.9], 1))
                self.assertEqual(env.boxes[0].ycoord, 5.5)

    def test_sequential_delivery_survives_the_second_forward_action(self) -> None:
        """Deliver onto the last row while the second agent follows the box.

        Returns:
            None. Both agents finish moving, one box scores once and the
            delivery is terminal even when it coincides with the step limit.
        """
        path = [(3, 0), (3, 0), (3, 1), (3, 0), (3, 2), (0, 3)]
        for limit in (7, 60):
            env = _BoxPushingWrapper(key="BoxPushing-6x6-2a-v0", time_limit=limit)
            self.addCleanup(env.close)
            native = env.original_env.unwrapped
            for seed, order in ((695, 1), (8182, -1)):
                with self.subTest(limit=limit, seed=seed):
                    env.reset(seed=seed)
                    for pair in path:
                        expected = (-0.1, False, {"episode_limit": False})
                        self.assertEqual(env.step(pair[::order]), expected)
                    self.assertEqual(native.boxes[0].ycoord, 4.5)
                    prior = native.single_small_box
                    self.assertEqual(env.step([0, 0]), (9.9, True, {"episode_limit": False}))
                    self.assertEqual(native.single_small_box, prior + 1)
                    self.assertEqual(native.boxes[0].ycoord, 5.5)
                    self.assertEqual(agent_layout(native)[::order], ((0.5, 4.5, 0), (0.5, 5.5, 0)))
                    # The trailing agent sees its teammate on the delivered box.
                    expected_obs = [[1, 0, 0, 0, 1], [0, 0, 0, 1, 0]]
                    np.testing.assert_array_equal(env.get_obs()[::order], expected_obs)
                    np.testing.assert_array_equal(env.get_state(), np.concatenate(env.get_obs()))

    def test_sequential_pushes_stop_only_at_the_goal(self) -> None:
        """Cover both small boxes on 4x4 and a legal two-cell push on 8x8.

        Returns:
            None. Starting on a small box cannot send it outside the board.
            When two rows remain, sequential pushes can still deliver it.
        """
        small = self.make_environment(grid_dim=(4, 4))
        for seed, index in ((3389, 0), (112, 1)):
            with self.subTest(seed=seed):
                small.reset(seed=seed)
                self.assertEqual(small.step([0, 0])[1:3], ([9.9, 9.9], 1))
                self.assertEqual(small.boxes[index].ycoord, 3.5)
                self.assertEqual(small.boxes[1 - index].ycoord, 2.5)

        large = self.make_environment(grid_dim=(8, 8))
        large.reset(seed=695)
        path = [(3, 0)] * 3 + [(3, 1), (3, 0), (3, 2), (0, 3), (0, 3)]
        for pair in path:
            self.assertEqual(large.step(pair)[1:3], ([-0.1, -0.1], 0))
        self.assertEqual(large.boxes[0].ycoord, 5.5)
        self.assertEqual(large.step([0, 0])[1:3], ([9.9, 9.9], 1))
        self.assertEqual(large.boxes[0].ycoord, 7.5)

    def test_seed_one_agents_can_move_in_registered_task(self) -> None:
        """Exercise the formerly trapped second agent through real wrapper actions.

        Returns:
            None: Both agents move one cell left, stay inside the 6x6 board, and
                retain ordinary time-limit and seeded-reset behavior through the wrapper.
        """
        environment = self.make_wrapper(seed=1)
        environment.reset(seed=1)
        backend = environment.original_env.unwrapped
        initial = agent_layout(backend)
        # Turn both agents west through legal actions; do not repair their positions.
        for _ in range(3):
            environment.step([1 if agent.ori != 3 else 3 for agent in backend.agents])
        reward, done, _ = environment.step([0, 0])
        self.assertFalse(done)
        self.assertTrue(np.isfinite(reward))
        for agent, (x, y, _) in zip(backend.agents, initial):
            with self.subTest(agent=agent.idx):
                self.assertEqual((agent.xcoord, agent.ycoord), (x - 1, y))
        self.assert_agent_bounds(backend)
        for _ in range(environment.episode_limit - 4):
            _, done, info = environment.step([3, 3])
        self.assertTrue(done)
        self.assertEqual(info, {"episode_limit": True})
        environment.reset(seed=1)
        self.assertEqual(agent_layout(backend), initial)

    def test_constructor_uses_default_seed_before_creating_agents(self) -> None:
        """Make the first layout independent of the global generator before any reset.

        Returns:
            None: Constructors share the documented default seed despite global interference.
        """
        np.random.seed(123)
        first = self.make_environment()
        np.random.seed(456)
        second = self.make_environment()
        self.assertEqual(first.seed(), 1)
        self.assertEqual(second.seed(), 1)
        self.assertEqual(agent_layout(first), agent_layout(second))

    def test_explicit_reset_seed_replays_positions_orientations_and_observations(self) -> None:
        """Restart the same random layout even after other draws and an environment step.

        Returns:
            None: Repeated explicit seeds restore exact agent state and initial observations.
        """
        environment = self.make_environment()
        np.random.seed(123)
        initial, info = environment.reset(seed=7)
        expected = agent_layout(environment)
        environment.step([1, 2])
        np.random.random(50)
        repeated, repeated_info = environment.reset(seed=7)
        self.assertEqual(agent_layout(environment), expected)
        np.testing.assert_array_equal(repeated, initial)
        self.assertEqual(info, {})
        self.assertEqual(repeated_info, {})

    def test_different_seeds_change_layout_with_identical_global_state(self) -> None:
        """Ensure the environment seed selects layouts rather than merely being recorded.

        Returns:
            None: Several explicit seeds produce more than one layout with global state fixed.
        """
        environment = self.make_environment()
        layouts = set()
        for seed in range(8):
            np.random.seed(123)
            environment.reset(seed=seed)
            layouts.add(agent_layout(environment))
        self.assertGreater(len(layouts), 1)

    def test_unseeded_resets_advance_and_seed_none_preserves_the_stream(self) -> None:
        """Continue the existing generator and replay its reset sequence when explicitly seeded.

        Returns:
            None: seed(None) does not rewind; reset(None) advances reproducibly across episodes.
        """
        first = self.make_environment()
        second = self.make_environment()
        first.reset(seed=19)
        second.reset(seed=19)
        layouts: List[AgentLayout] = []
        for _ in range(6):
            self.assertEqual(first.seed(None), 19)
            first_obs, _ = first.reset(seed=None)
            second_obs, _ = second.reset()
            self.assertEqual(agent_layout(first), agent_layout(second))
            np.testing.assert_array_equal(first_obs, second_obs)
            layouts.append(agent_layout(first))
        self.assertGreater(len(set(layouts)), 1)

        first.reset(seed=19)
        replay: List[AgentLayout] = []
        for _ in range(6):
            first.reset()
            replay.append(agent_layout(first))
        self.assertEqual(replay, layouts)

    def test_interleaved_environments_and_global_draws_do_not_change_layouts(self) -> None:
        """Keep equal-seed streams aligned despite another simulator and NumPy consumers.

        Returns:
            None: Interleaving resets and unrelated random draws never changes paired layouts.
        """
        first = self.make_environment()
        second = self.make_environment()
        unrelated = self.make_environment()
        first.seed(37)
        second.seed(37)
        for episode in range(6):
            first_obs, _ = first.reset()
            np.random.seed(100 + episode)
            np.random.random(100)
            unrelated.reset(seed=episode)
            unrelated.action_space_sample(episode % 2)
            second_obs, _ = second.reset()
            self.assertEqual(agent_layout(first), agent_layout(second))
            np.testing.assert_array_equal(first_obs, second_obs)

    def test_backend_randomness_does_not_consume_global_numpy_state(self) -> None:
        """Keep construction, reset, and action sampling from consuming external randomness.

        Returns:
            None: The complete legacy NumPy generator state remains exactly unchanged.
        """
        np.random.seed(91)
        before = np.random.get_state()
        environment = self.make_environment()
        environment.seed(7)
        environment.reset()
        environment.reset(seed=3)
        environment.action_space_sample(0)
        environment.action_space_sample(1)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_action_sampling_is_seeded_and_returns_valid_integer_indices(self) -> None:
        """Sample backend actions reproducibly without using the global NumPy stream.

        Returns:
            None: Both agents receive legal integer indices, and reseeding replays the sequence.
        """
        first = self.make_environment()
        second = self.make_environment()
        first.seed(41)
        second.seed(41)
        actions: List[int] = []
        for index in range(20):
            agent = index % 2
            action = first.action_space_sample(agent)
            self.assertIsInstance(action, int)
            self.assertTrue(first.action_spaces[agent].contains(action))
            np.random.randint(100, size=17)
            self.assertEqual(action, second.action_space_sample(agent))
            actions.append(action)
        first.seed(41)
        self.assertEqual([first.action_space_sample(i % 2) for i in range(20)], actions)

    def test_fixed_layouts_remain_unchanged_across_seeds(self) -> None:
        """Preserve the explicit agent and box placements in every fixed-layout branch.

        Returns:
            None: Fixed 4x4, 6x6, and 8x8 layouts are unchanged by seed choice or repeated reset.
        """
        cases = (
            (4, ((0.5, 0.5, 1), (3.5, 0.5, 3)), ((0.5, 2.5), (3.5, 2.5), (2.0, 2.5))),
            (6, ((0.5, 1.5, 1), (5.5, 1.5, 3)), ((0.5, 3.5), (5.5, 3.5), (3.0, 3.5))),
            (8, ((1.5, 1.5, 1), (6.5, 1.5, 3)), ((1.5, 4.5), (6.5, 4.5), (4.0, 4.5))),
        )
        for size, agents, boxes in cases:
            with self.subTest(grid=size):
                environment = self.make_environment(random_init=False, grid_dim=(size, size))
                for seed in (0, 7, 999, None):
                    observations, _ = environment.reset(seed=seed)
                    self.assertEqual(agent_layout(environment), agents)
                    self.assertEqual(
                        tuple((box.xcoord, box.ycoord) for box in environment.boxes),
                        boxes,
                    )
                    self.assertEqual(observations.shape, (2, 5))

    def test_wrapper_counts_each_team_cost_and_delivery_once(self) -> None:
        """Drive the fixed layout through deliveries, wall collisions and an idle timeout.

        Returns:
            None. Both native entries include the cost and every delivered box.
            The wrapper reports that score once, including at the time limit.
        """
        native = self.make_environment(random_init=False, grid_dim=(6, 6))
        for case, moves, final_score in (
            ("idle", [[3, 3]], -0.1),
            ("one collision", [[1, 3], [1, 3], [0, 3]], -5.1),
            ("two collisions", [[1, 1], [1, 1], [0, 0]], -10.1),
            ("one small", [[1, 3]] + [[0, 3]] * 3, 9.9),
            ("two small", [[1, 2]] + [[0, 0]] * 3, 19.9),
            ("large", [[0, 0], [0, 0], [1, 2]] + [[0, 0]] * 3, 99.9),
        ):
            with self.subTest(case=case):
                wrapper = _BoxPushingWrapper(
                    key="BoxPushing-6x6-2a-v0",
                    random_init=False,
                    time_limit=len(moves),
                )
                self.addCleanup(wrapper.close)
                native.reset(seed=0)
                wrapper.reset(seed=0)
                for step, actions in enumerate(moves, start=1):
                    final = step == len(moves)
                    score = final_score if final else -0.1
                    obs, copies, delivered, _, _ = native.step(actions)
                    self.assertEqual(copies, [score, score])
                    self.assertEqual(bool(delivered), final and final_score > 0)
                    reward, done, info = wrapper.step(actions)
                    self.assertEqual(reward, score)
                    self.assertEqual(done, final)
                    self.assertEqual(info, {"episode_limit": final and not delivered})
                    np.testing.assert_array_equal(wrapper.get_obs(), obs)

    def test_wrapper_seed_controls_resets_and_real_rollouts(self) -> None:
        """Carry constructor and explicit reset seeds through the real PyMARL adapter.

        Returns:
            None: Paired wrappers reproduce layouts, observations, states, rewards and endings
                across consecutive episodes while global NumPy is perturbed between them.
        """
        first = self.make_wrapper(seed=53)
        second = self.make_wrapper(seed=53)
        for episode, seed in enumerate((None, None, 121, None)):
            first_obs, first_state = first.reset(seed=seed)
            np.random.seed(200 + episode)
            np.random.random(100)
            second_obs, second_state = second.reset(seed=seed)
            self.assertEqual(
                agent_layout(first.original_env.unwrapped),
                agent_layout(second.original_env.unwrapped),
            )
            np.testing.assert_array_equal(first_obs, second_obs)
            np.testing.assert_array_equal(first_state, second_state)
            for actions in ([1, 2], [0, 0], [3, 3]):
                first_transition = first.step(actions)
                np.random.random(17)
                second_transition = second.step(actions)
                self.assertEqual(first_transition, second_transition)
                self.assertEqual(
                    agent_layout(first.original_env.unwrapped),
                    agent_layout(second.original_env.unwrapped),
                )
                np.testing.assert_array_equal(first.get_obs(), second.get_obs())
                np.testing.assert_array_equal(first.get_state(), second.get_state())
                if first_transition[1]:
                    break


if __name__ == "__main__":
    unittest.main()
