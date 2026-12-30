from __future__ import annotations

import json
import unittest
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from pymarlzooplus.envs.gym_wrapper import _GymmaWrapper
from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.environment import (
    Action,
    ForagingEnv,
)
from pymarlzooplus.utils.runtime import checkpoint_rng

LevelBound = Union[int, Sequence[int]]
LevelProfile = Tuple[LevelBound, LevelBound, LevelBound, Optional[LevelBound], bool]
ForagingState = Tuple[Tuple[Tuple[int, int, int], ...], Tuple[Tuple[int, int, int], ...]]
PROFILES: Dict[str, LevelProfile] = {
    "uniform_fixed": (3, 3, 3, 3, False),
    "uniform_ranges": (1, 3, 1, 3, False),
    "player_only": ((1, 2, 3), (1, 2, 3), 3, 3, False),
    "food_only": (3, 3, (1, 2, 3), (1, 2, 3), False),
    "both_fixed": ((1, 2, 3), (1, 2, 3), (1, 2, 3), (1, 2, 3), False),
    "both_ranges": ((1, 4, 8), (2, 5, 9), (1, 4, 8), (2, 5, 9), False),
    "lower_only": ((1, 4, 8), 9, (1, 4, 8), 9, False),
    "upper_only": (1, (2, 5, 9), 1, (2, 5, 9), False),
    "cooperative_ranges": ((1, 4, 8), (2, 5, 9), (1, 4, 8), (2, 5, 9), True),
    "cooperative_ignored_lower": (3, 3, (1, 2, 3), 3, True),
    "derived_food_levels": ((1, 2, 3), (1, 2, 3), 1, None, True),
}


def foraging_state(environment: ForagingEnv) -> ForagingState:
    """Capture player identities/levels and every food coordinate/level after reset or step.

    Args:
        environment: Native environment whose players have already been spawned.

    Returns:
        ForagingState: Players in agent order and food cells in row/column order.
    """
    return (
        tuple((int(p.position[0]), int(p.position[1]), int(p.level)) for p in environment.players),
        tuple(
            (int(r), int(c), int(environment.field[r, c]))
            for r, c in np.argwhere(environment.field)
        ),
    )


class TestLBFSeeding(unittest.TestCase):
    """Check real LBF v2 generators, respawning, and Gymma rollouts without rendering.

    Fixtures own their simulators and register cleanup before assertions. Deliberate
    interference with the global NumPy generator is restored after each test.
    """

    def setUp(self) -> None:
        """Preserve global NumPy state around tests that intentionally disturb it.

        Returns:
            None: Registers restoration even if a behavioral assertion fails.
        """
        self.addCleanup(np.random.set_state, np.random.get_state())

    def make_environment(
        self, profile: str = "both_ranges", grid: bool = False, count: int = 3
    ) -> ForagingEnv:
        """Create a real simulator with scalar or per-entity bounds and room for all food.

        Args:
            profile: Named player/food bound profile from PROFILES.
            grid: Select spatial observations instead of entity vectors.
            count: Player and food counts; non-three values require a scalar-bound profile.

        Returns:
            ForagingEnv: Owned environment, closed by unittest cleanup.
        """
        low_player, high_player, low_food, high_food, cooperative = PROFILES[profile]
        environment = ForagingEnv(
            players=count,
            min_player_level=low_player,
            max_player_level=high_player,
            min_food_level=low_food,
            max_food_level=high_food,
            field_size=(12, 12),
            max_num_food=count,
            sight=4,
            max_episode_steps=5,
            force_coop=cooperative,
            grid_observation=grid,
        )
        self.addCleanup(environment.close)
        return environment

    def test_seed_controls_levels_and_observations_without_global_randomness(self) -> None:
        """Isolate both global permutation leaks using independently constructed simulators.

        Returns:
            None: Exact layouts and vector/grid observations match despite different
                global seeds, for uniform, heterogeneous, cooperative, and derived bounds.
        """
        for profile in PROFILES:
            for grid in (False, True):
                with self.subTest(profile=profile, grid=grid):
                    first = self.make_environment(profile, grid)
                    second = self.make_environment(profile, grid)
                    np.random.seed(101)
                    first_obs, first_info = first.reset(seed=7)
                    np.random.seed(202)
                    second_obs, second_info = second.reset(seed=7)
                    self.assertEqual(foraging_state(first), foraging_state(second))
                    np.testing.assert_array_equal(first_obs, second_obs)
                    self.assertEqual(first_info, second_info)
                    self.assertTrue(first.observation_space.contains(first_obs))
                    self.assertTrue(second.observation_space.contains(second_obs))

    def test_reseeding_discards_previous_occupancy_and_preserves_players(self) -> None:
        """Replay explicit and legacy seeds after previous episodes have populated the field.

        Returns:
            None: Seeded resets reproduce fresh layouts without replacing player objects
                or changing configured bounds. Global seeds are held fixed to isolate occupancy.
        """
        for profile in PROFILES:
            for grid in (False, True):
                with self.subTest(profile=profile, grid=grid):
                    environment = self.make_environment(profile, grid)
                    players = tuple(environment.players)
                    np.random.seed(101)
                    expected_obs, _ = environment.reset(seed=7)
                    expected = foraging_state(environment)
                    for legacy in (False, True, False):
                        environment.step([Action.NONE.value] * environment.n_agents)
                        np.random.seed(101)
                        if legacy:
                            environment.seed(7)
                            actual_obs, _ = environment.reset()
                        else:
                            actual_obs, _ = environment.reset(seed=7)
                        self.assertEqual(foraging_state(environment), expected)
                        np.testing.assert_array_equal(actual_obs, expected_obs)
                        self.assertEqual(tuple(environment.players), players)
                        self.assertEqual(environment.current_step, 0)
                        self.assertTrue(all(player.score == 0 for player in players))

    def test_unseeded_sequences_ignore_interleaved_environments_and_global_draws(self) -> None:
        """Continue owned streams rather than rewinding on reset(None) or seed(None).

        Returns:
            None: Paired sequences remain identical and produce multiple distinct layouts,
                even when one simulator's previous occupancy is deliberately different.
        """
        for grid in (False, True):
            with self.subTest(grid=grid):
                first, second, unrelated = (self.make_environment(grid=grid) for _ in range(3))
                first.seed(19)
                second.seed(19)
                layouts = set()
                for episode in range(6):
                    first.seed(None)
                    first_obs, _ = first.reset(seed=None)
                    np.random.seed(100 + episode)
                    np.random.random(100)
                    unrelated.reset(seed=episode)
                    second_obs, _ = second.reset()
                    self.assertEqual(foraging_state(first), foraging_state(second))
                    np.testing.assert_array_equal(first_obs, second_obs)
                    layouts.add(foraging_state(first))
                    # Reset must discard this history without drawing to evade these cells.
                    for player in second.players:
                        player.position = (0, 0)
                self.assertGreater(len(layouts), 1)

    def test_construction_resets_and_steps_leave_global_numpy_untouched(self) -> None:
        """Cover lazy initialization, explicit/legacy seeds, continuing resets, and stepping.

        Returns:
            None: The complete legacy global RNG state remains unchanged in every profile.
        """
        for profile in PROFILES:
            with self.subTest(profile=profile):
                np.random.seed(91)
                before = np.random.get_state()
                environment = self.make_environment(profile)
                environment.reset()
                environment.reset(seed=7)
                environment.seed(19)
                environment.reset()
                environment.seed(None)
                environment.reset(seed=None)
                environment.step([Action.NONE.value] * environment.n_agents)
                after = np.random.get_state()
                self.assertEqual(before[0], after[0])
                np.testing.assert_array_equal(before[1], after[1])
                self.assertEqual(before[2:], after[2:])

    def test_bound_pairs_food_rules_and_unique_positions_survive_shuffling(self) -> None:
        """Keep disjoint lower/upper pairs together and retain force-cooperation food levels.

        Returns:
            None: Every bound pair supplies one entity, configured bounds remain unchanged,
                positions are unique and valid, and different seeds vary the level assignment.
        """
        for profile in ("both_ranges", "cooperative_ranges", "derived_food_levels"):
            with self.subTest(profile=profile):
                environment = self.make_environment(profile)
                original_bounds = (
                    environment.min_player_level.copy(),
                    environment.max_player_level.copy(),
                    environment.min_food_level.copy(),
                    None
                    if environment.max_food_level is None
                    else environment.max_food_level.copy(),
                )
                assignments = set()
                for seed in range(30):
                    environment.reset(seed=seed)
                    players, food = foraging_state(environment)
                    self.assertEqual(len({entry[:2] for entry in players}), environment.n_agents)
                    self.assertEqual(len(food), environment.max_num_food)
                    for row, col, _ in players:
                        self.assertTrue(0 <= row < environment.rows and 0 <= col < environment.cols)
                        self.assertEqual(environment.field[row, col], 0)
                    player_levels = np.sort([entry[2] for entry in players])
                    self.assertTrue(np.all(player_levels >= environment.min_player_level))
                    self.assertTrue(np.all(player_levels <= environment.max_player_level))
                    food_levels = np.sort([entry[2] for entry in food])
                    food_high = environment.max_food_level
                    if food_high is None:
                        food_high = np.full(environment.max_num_food, sum(player_levels[:3]))
                    food_low = food_high if environment.force_coop else environment.min_food_level
                    self.assertTrue(np.all(food_levels >= food_low))
                    self.assertTrue(np.all(food_levels <= food_high))
                    np.testing.assert_equal(
                        (
                            environment.min_player_level,
                            environment.max_player_level,
                            environment.min_food_level,
                            environment.max_food_level,
                        ),
                        original_bounds,
                    )
                    assignments.add(tuple(entry[2] for entry in players))
                self.assertGreater(len(assignments), 1)

    def test_single_player_food_and_distinct_seeds(self) -> None:
        """Exercise length-one bound arrays without indexing or unnecessary shuffle draws.

        Returns:
            None: Distinct seeds vary valid one-player layouts, and reseeding replays them.
        """
        environment = self.make_environment("uniform_fixed", count=1)
        layouts = set()
        for seed in range(8):
            observations, _ = environment.reset(seed=seed)
            expected = foraging_state(environment)
            layouts.add(expected)
            self.assertEqual(len(expected[0]), 1)
            self.assertEqual(len(expected[1]), 1)
            repeated, _ = environment.reset(seed=seed)
            self.assertEqual(foraging_state(environment), expected)
            np.testing.assert_array_equal(repeated, observations)
        self.assertGreater(len(layouts), 1)

    def test_uniform_initial_layout_preserves_the_existing_seed_result(self) -> None:
        """Retain the pre-fix seed-seven first layout when all level bounds are identical.

        Returns:
            None: Avoiding meaningless shuffles leaves the established position draws intact.
        """
        environment = self.make_environment("uniform_fixed")
        environment.reset(seed=7)
        self.assertEqual(
            foraging_state(environment),
            (((11, 7, 3), (8, 10, 3), (6, 9, 3)), ((1, 4, 3), (3, 9, 3), (9, 3, 3))),
        )

    def make_wrapper(self, heterogeneous: bool, grid: bool, native_limit: int) -> _GymmaWrapper:
        """Create the registered three-player task through the production PyMARL adapter.

        Args:
            heterogeneous: Replace the uniform levels with distinct fixed player/food bounds.
            grid: Select native spatial observations, flattened by the existing wrapper.
            native_limit: Simulator budget, either before or after the wrapper's five steps.

        Returns:
            _GymmaWrapper: Owned environment with constructor seed seven and rendering disabled.
        """
        options: Dict[str, LevelBound] = {}
        if heterogeneous:
            options.update(
                min_player_level=(1, 2, 3),
                max_player_level=(1, 2, 3),
                min_food_level=(1, 3),
                max_food_level=(1, 3),
            )
        environment = _GymmaWrapper(
            "lbforaging:Foraging-4s-11x11-3p-2f-coop-v2",
            time_limit=5,
            seed=7,
            render=False,
            grid_observation=grid,
            max_episode_steps=native_limit,
            **options,
        )
        self.addCleanup(environment.close)
        return environment

    def test_full_sight_11_and_13_boards_reach_their_advertised_corners(self) -> None:
        """Drive a player to the last row and column of both four-player tasks.

        Returns:
            None. The registered board size, sight, legal movement and observed
            coordinates agree. Both tasks retain their fixed level-three rules.
        """
        for side in (11, 13):
            with self.subTest(side=side):
                key = f"lbforaging:Foraging-{side}x{side}-4p-3f-coop-v2"
                environment = _GymmaWrapper(key=key, seed=7)
                self.addCleanup(environment.close)
                environment.reset()
                native = environment.original_env.unwrapped
                self.assertEqual(native.field.shape, (side, side))
                self.assertEqual(native.sight, side)
                self.assertEqual([p.level for p in native.players], [3] * 4)
                self.assertTrue(native.force_coop)
                self.assertTrue(native._normalize_reward)
                self.assertEqual(native.field.max(), 3)

                # The last row and column are outside the food spawn region.
                # Keep the other players on the opposite edge for a clear move.
                edge = side - 1
                native.players[0].position = (edge - 1, edge)
                for column, player in enumerate(native.players[1:]):
                    player.position = (0, column)
                native._gen_valid_moves()
                actions = [Action.SOUTH.value] + [Action.NONE.value] * 3
                reward, done, _ = environment.step(actions)
                self.assertFalse(done)
                self.assertEqual(reward, 0.0)
                self.assertEqual(native.players[0].position, (edge, edge))
                # Each food contributes three entries before the observing player.
                start = 3 * native.max_num_food
                own = environment.get_obs_agent(0)[start : start + 3]
                np.testing.assert_array_equal(own, [edge, edge, 3])

    def test_replay_checkpoint_continues_layout_sequence(self) -> None:
        """Load a real Gymma generator into a fresh environment before reset.

        Returns:
            None. The next layout matches every player and food cell instead
            of repeating the first layout after normal seeded construction.
        """
        source = self.make_wrapper(False, False, 50)
        source.reset()
        first = foraging_state(source._env.unwrapped)
        source.reset()
        saved = json.dumps(checkpoint_rng.capture_environment_rng(source, "gymma"))
        source.reset()
        expected = foraging_state(source._env.unwrapped)
        self.assertNotEqual(first, expected)
        restored = self.make_wrapper(False, False, 50)
        checkpoint_rng.restore_environment_rng(restored, "gymma", json.loads(saved))
        restored.reset()
        self.assertEqual(foraging_state(restored._env.unwrapped), expected)

    def test_wrapper_rollouts_match_with_native_and_external_limits(self) -> None:
        """Replay constructor, explicit, and continuing seeds through actual Gymma steps.

        Returns:
            None: Paired native states, observations, centralized states, rewards, and endings
                match despite unrelated random draws. Both collection caps report truncation.
        """
        # ---------------- Registered LBF rollouts ---------------- #
        for heterogeneous in (False, True):
            for grid in (False, True):
                for native_limit in (3, 50):
                    with self.subTest(heterogeneous=heterogeneous, grid=grid, cap=native_limit):
                        first = self.make_wrapper(heterogeneous, grid, native_limit)
                        second = self.make_wrapper(heterogeneous, grid, native_limit)
                        for seed in (None, 7, None, 19):
                            np.random.seed(101)
                            first_obs, first_state = first.reset(seed=seed)
                            np.random.seed(202)
                            second_obs, second_state = second.reset(seed=seed)
                            np.testing.assert_array_equal(first_obs, second_obs)
                            np.testing.assert_array_equal(first_state, second_state)
                            length = min(native_limit, first.episode_limit)
                            for step in range(1, length + 1):
                                actions = [1 + (step + agent) % 4 for agent in range(3)]
                                first_transition = first.step(actions)
                                np.random.random(100)
                                second_transition = second.step(actions)
                                self.assertEqual(first_transition, second_transition)
                                self.assertEqual(first_transition[1], step == length)
                                self.assertEqual(
                                    first_transition[2], {"episode_limit": step == length}
                                )
                                self.assertEqual(
                                    foraging_state(first.original_env.unwrapped),
                                    foraging_state(second.original_env.unwrapped),
                                )
                                np.testing.assert_array_equal(first.get_obs(), second.get_obs())
                                np.testing.assert_array_equal(first.get_state(), second.get_state())
        # -------------- End Registered LBF rollouts -------------- #

    def test_loading_reward_and_terminal_precedence_after_reseeding(self) -> None:
        """Collect actual food after a repeated seed, including completion at the native cap.

        Returns:
            None: The normal reward formula yields team reward one, clears the food, and
                reports a terminal ending rather than a truncation-only bootstrap state.
        """
        for grid in (False, True):
            with self.subTest(grid=grid):
                environment = self.make_wrapper(True, grid, native_limit=1)
                environment.reset(seed=7)
                expected = foraging_state(environment.original_env.unwrapped)
                environment.reset(seed=7)
                native = environment.original_env.unwrapped
                self.assertEqual(foraging_state(native), expected)
                native.field.fill(0)
                native.field[3, 3] = 3
                native._food_spawned = 3
                for player, position in zip(native.players, ((3, 2), (2, 3), (3, 4))):
                    player.position = position
                native._gen_valid_moves()
                reward, done, info = environment.step([Action.LOAD.value] * 3)
                self.assertAlmostEqual(reward, 1.0)
                self.assertTrue(done)
                self.assertEqual(info, {"episode_limit": False})
                self.assertEqual(native.field.sum(), 0)
                for player in native.players:
                    self.assertAlmostEqual(player.reward, player.level / 6.0)
                self.assertTrue(np.isfinite(environment.get_state()).all())


if __name__ == "__main__":
    unittest.main()
