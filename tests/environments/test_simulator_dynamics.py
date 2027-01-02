from __future__ import annotations

import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from itertools import product
from pathlib import Path
from typing import Any, Dict
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np

from pymarlzooplus.envs import REGISTRY
from pymarlzooplus.envs.capturetarget_wrapper import _CaptureTargetWrapper
from pymarlzooplus.envs.gym_wrapper import _GymmaWrapper
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py import utils as overcooked_utils
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
    Action,
    Direction,
    ObjectState,
    OvercookedGridworld,
    SoupState,
)
from pymarlzooplus.envs.pressureplate_wrapper import _PressurePlateWrapper
from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1 import ObserationType
from pymarlzooplus.utils.runtime import checkpoint_rng


class TestParticleActions(unittest.TestCase):
    """Compare native actions, world state and rewards with the Gymma interface."""

    def test_particle_registration_does_not_draw_from_training_rng(self) -> None:
        """Check first import in a fresh interpreter, before any scenario is cached.

        Returns:
            None. Registration leaves the spread and sparse pursuit scenarios
            unloaded and preserves NumPy's replay stream. A headless step needs
            no rendering backend.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, numpy as np\n"
                "np.random.seed(444)\n"
                "from pymarlzooplus.envs.gym_registration import ensure_gym_registration\n"
                "ensure_gym_registration('mpe:SimpleSpread-3-v0')\n"
                "import pymarlzooplus.envs.multiagent_particle_envs.mpe as mpe\n"
                "assert np.random.random() == np.random.RandomState(444).random()\n"
                "assert mpe.__name__ + '.scenarios.simple_spread' not in sys.modules\n"
                "assert mpe.__name__ + '.scenarios.simple_doublespread' not in sys.modules\n"
                "assert mpe.__name__ + '.scenarios.sparse_predator_prey' not in sys.modules\n"
                "assert mpe.__name__ + '.scenarios.cooperative_predator_prey' not in sys.modules\n"
                "from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env\n"
                "from contextlib import closing\n"
                "with closing(make_env('simple')) as env:\n"
                "    env.reset(seed=17)\n"
                "    env.step([0])\n"
                "assert mpe.__name__ + '.rendering' not in sys.modules\n",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Cannot import 'Viewer'", result.stdout)

    def test_numbered_simple_spread_builds_only_the_requested_world(self) -> None:
        """Verify the factory arguments and seeded behavior of every team size.

        Returns:
            None. The registry holds only plain scenario settings. Two instances
            have distinct worlds and produce identical seeded observations and
            rewards, including after the first physics update.
        """
        for count in (3, 4, 5, 8):
            task = f"SimpleSpread-{count}-v0"
            with self.subTest(count=count):
                first = _GymmaWrapper(key="mpe:" + task, seed=37)
                self.addCleanup(first.close)
                second = _GymmaWrapper(key="mpe:" + task, seed=37)
                self.addCleanup(second.close)
                self.assertEqual(
                    gym.spec(task).kwargs,
                    {
                        "scenario_name": "simple_spread",
                        "world_options": {"n_agents_landmarks": count},
                    },
                )
                left = first.original_env.unwrapped.world
                right = second.original_env.unwrapped.world
                self.assertIsNot(left, right)
                self.assertEqual(len(left.agents), count)
                self.assertEqual(len(left.landmarks), count)
                np.testing.assert_array_equal(first.reset()[0], second.reset()[0])
                self.assertEqual(first.step([0] * count), second.step([0] * count))
                np.testing.assert_array_equal(first.get_obs(), second.get_obs())

    def test_mpe_scenario_overrides_replace_only_inherited_team_sizes(self) -> None:
        """Check Gymnasium defaults when a caller changes a numbered spread task.

        Returns:
            None. Switching scenarios drops the former constructor's arguments.
            An explicit size wins and the original registration stays intact.
        """
        cases = (
            ("SimpleSpread-3-v0", "simple_world_comm", {}, 6),
            ("SimpleSpread-4", "simple_speaker_listener", {}, 2),
            ("DoubleSpread-4ag-v0", "simple_spread", {}, 3),
            ("SimpleSpread-8-v0", "simple_spread", {}, 8),
            ("SimpleSpread-4-v0", "simple_doublespread", {"world_options": {"N": 6}}, 6),
        )
        for task, scenario, options, size in cases:
            with self.subTest(task=task, scenario=scenario), closing(
                _GymmaWrapper("mpe:" + task, scenario_name=scenario, seed=43, **options)
            ) as env:
                self.assertEqual(env.n_agents, size)
                env.reset()
                score, _, _ = env.step([0] * size)
                self.assertTrue(np.isfinite(score))
        with closing(_GymmaWrapper("mpe:SimpleSpread-4-v0", seed=43)) as original:
            self.assertEqual(original.n_agents, 4)
        with closing(_GymmaWrapper("mpe:DoubleSpread-4ag-v0", seed=43)) as original:
            self.assertEqual(original.n_agents, 4)

    def test_mpe_spread_team_size_requires_a_positive_integer(self) -> None:
        """Reject empty worlds and boolean sizes before building particle spaces.

        Returns:
            None. The native factory reports the invalid size field and
            accepts integral NumPy counts just like Python integers.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        for scenario, field in (
            ("simple_spread", "n_agents_landmarks"),
            ("simple_doublespread", "N"),
        ):
            for count in (False, True, 0, -2, 1.5, "2", None):
                with self.subTest(scenario=scenario, count=count):
                    with self.assertRaisesRegex(ValueError, field):
                        with closing(make_env(scenario, world_options={field: count})):
                            self.fail("An invalid team size reached the simulator")
            with closing(make_env(scenario, world_options={field: np.int64(2)})) as env:
                self.assertEqual(env.n, 2)

    def test_double_spread_owns_world_and_keeps_replay_randomness(self) -> None:
        """Create every registered team size without coupling display to sampling.

        Returns:
            None. Each pair gets independent worlds with identical seeded
            observations and stable colors. Construction and steps consume no
            process-wide NumPy draws.
        """
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(93)
        for count in range(2, 11, 2):
            key = f"mpe:DoubleSpread-{count}ag-v0"
            first = _GymmaWrapper(key=key, seed=37)
            self.addCleanup(first.close)
            second = _GymmaWrapper(key=key, seed=37)
            self.addCleanup(second.close)
            left = first.original_env.unwrapped.world
            right = second.original_env.unwrapped.world
            self.assertIsNot(left, right)
            self.assertEqual(len(left.agents), count)
            self.assertEqual(len(left.landmarks), 2)
            np.testing.assert_array_equal(first.reset()[0], second.reset()[0])
            for a, b in zip(left.agents, right.agents):
                np.testing.assert_array_equal(a.color, b.color)
            first.step([0] * count)
            second.step([0] * count)
            np.testing.assert_array_equal(first.get_obs(), second.get_obs())
        self.assertEqual(np.random.random(), np.random.RandomState(93).random())

    def test_double_spread_unique_agents_maximizes_the_smaller_group(self) -> None:
        """Check all four-agent layouts against exhaustive assignment.

        Returns:
            None. Each agent can reach neither, the first, the second or
            both landmarks. The default counts both contacts. The opt-in
            finds the best split without assigning anyone twice.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        # A radius of 0.20 around centers at -0.15 and +0.15 gives four
        # possible memberships. Zero denotes an agent outside both disks.
        positions = (0.9, -0.25, 0.25, 0.0)
        choices = ((0,), (1,), (2,), (1, 2))
        for enabled in (False, True):
            with closing(
                make_env(
                    "simple_doublespread",
                    world_options={"N": 4},
                    benchmark=True,
                    mpe_double_spread_unique_agents=enabled,
                )
            ) as env:
                env.reset(seed=73)
                for landmark, x in zip(env.world.landmarks, (-0.15, 0.15)):
                    landmark.state.p_pos[:] = (x, 0)
                for layout in product(range(4), repeat=4):
                    for agent, i in zip(env.agents, layout):
                        agent.state.p_pos[:] = (positions[i], 0)
                    allowed = [choices[i] for i in layout]
                    if enabled:
                        expected = max(
                            min(plan.count(1), plan.count(2)) for plan in product(*allowed)
                        )
                    else:
                        expected = min(sum(goal in pair for pair in allowed) for goal in (1, 2))
                    _, rewards, _, _, info = env.step([0] * 4)
                    self.assertEqual(info["n"], [expected] * 4, layout)
                    self.assertEqual(rewards, [4 * expected] * 4, layout)

    def test_particle_start_filters_keep_the_first_eligible_draw(self) -> None:
        """Check whole-layout rejection against successive native resets.

        Returns:
            None. Zero and negative team scores are retained, even if one
            ClimbingSpread agent has a positive payoff. Both the accepted
            observations and the subsequent random stream match the original.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        double = "mpe_double_spread_avoid_positive_start"
        climb = "mpe_climbing_spread_avoid_positive_start"
        sparse = "mpe_sparse_predator_prey_avoid_initial_capture"
        four = {"world_options": {"N": 4}}
        unique = {**four, "mpe_double_spread_unique_agents": True}
        shared = {"mpe_climbing_spread_prefer_shared": True}
        overlap = {"mpe_climbing_spread_require_overlap": True}
        food = {"mpe_world_comm_food_proximity": True}
        world_comm = "mpe_world_comm_avoid_positive_start"
        for name, flag, options, seed, skips in (
            ("simple_doublespread", double, four, 171, 2),
            ("simple_doublespread", double, unique, 171, 1),
            ("simple_doublespread", double, four, 798, 1),
            ("simple_doublespread", double, unique, 798, 0),
            ("climbing_spread", climb, {}, 671, 1),
            ("climbing_spread", climb, overlap, 671, 0),
            ("climbing_spread", climb, {}, 1212, 0),
            ("climbing_spread", climb, shared, 1212, 1),
            ("climbing_spread", climb, {}, 2818, 0),
            ("climbing_spread", climb, {}, 1936, 1),
            ("simple_adversary", "mpe_simple_adversary_avoid_positive_start", {}, 9, 1),
            ("simple_tag", "mpe_simple_tag_avoid_positive_start", {}, 26, 1),
            ("simple_world_comm", world_comm, {}, 55, 1),
            ("simple_world_comm", world_comm, {}, 88, 1),
            ("simple_world_comm", world_comm, food, 88, 0),
            ("sparse_predator_prey", sparse, {}, 15743, 2),
        ):
            with self.subTest(name=name, seed=seed, options=options), closing(
                make_env(name, **options)
            ) as original, closing(make_env(name, **options, **{flag: True})) as filtered:
                expected, _ = original.reset(seed=seed)
                for _ in range(skips):
                    expected, _ = original.reset()
                actual, _ = filtered.reset(seed=seed)
                for got, want in zip(actual, expected):
                    np.testing.assert_array_equal(got, want)
                for got, want in zip(filtered.world.entities, original.world.entities):
                    np.testing.assert_array_equal(got.state.p_pos, want.state.p_pos)
                self.assertEqual(
                    pickle.dumps(filtered.world.np_random),
                    pickle.dumps(original.world.np_random),
                )

    def test_gymma_redraws_scoring_starts_for_all_spread_teams(self) -> None:
        """Check every registration at a seed that earns points for standing still.

        Returns:
            None. Both reductions keep the default score without the option.
            Filtered starts have a nonpositive idle score and reproduce on reseed.
        """
        double = "mpe_double_spread_avoid_positive_start"
        climb = "mpe_climbing_spread_avoid_positive_start"
        for name, flag, seed in (
            ("DoubleSpread-2ag", double, 730),
            ("DoubleSpread-4ag", double, 171),
            ("DoubleSpread-6ag", double, 83),
            ("DoubleSpread-8ag", double, 40),
            ("DoubleSpread-10ag", double, 1140),
            ("ClimbingSpread", climb, 671),
        ):
            key = f"mpe:{name}-v0"
            for mode in ("sum", "mean"):
                with self.subTest(key=key, mode=mode), closing(
                    _GymmaWrapper(key, seed=seed, reward_scalarisation=mode)
                ) as original, closing(
                    _GymmaWrapper(key, seed=seed, reward_scalarisation=mode, **{flag: True})
                ) as filtered:
                    original.reset()
                    start, _ = filtered.reset()
                    idle = [0] * original.n_agents
                    self.assertGreater(original.step(idle)[0], 0)
                    self.assertLessEqual(filtered.step(idle)[0], 0)
                    np.testing.assert_array_equal(filtered.reset(seed=seed)[0], start)

    def test_spread_filters_keep_points_earned_on_the_first_move(self) -> None:
        """Allow immediate occupancy including an overridden scenario.

        Returns:
            None. Starting at zero and moving onto the landmark still earns
            the usual team reward at the time limit.
        """
        for key, options, seed, move, score in (
            (
                "mpe:DoubleSpread-4ag-v0",
                {"mpe_double_spread_avoid_positive_start": True},
                12,
                [0, 0, 0, 3],
                1,
            ),
            (
                "mpe:SimpleSpread-3-v0",
                {
                    "scenario_name": "climbing_spread",
                    "mpe_climbing_spread_avoid_positive_start": True,
                },
                65,
                [1, 0],
                10,
            ),
        ):
            with self.subTest(key=key), closing(_GymmaWrapper(key, time_limit=1, **options)) as env:
                env.reset(seed=seed)
                self.assertEqual(env.step([0] * env.n_agents)[0], 0)
                env.reset(seed=seed)
                self.assertEqual(env.step(move), (score, True, {"episode_limit": True}))

    def test_particle_start_filters_fail_after_64_rejected_layouts(self) -> None:
        """Bound retries when a generator places every particle at the origin.

        Returns:
            None. Both occupancy rules and the sparse capture test reject
            all 64 draws, report the task and permit the next seeded reset.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        for name, title, options in (
            (
                "simple_doublespread",
                "DoubleSpread",
                {"world_options": {"N": 2}, "mpe_double_spread_avoid_positive_start": True},
            ),
            (
                "climbing_spread",
                "ClimbingSpread",
                {"mpe_climbing_spread_avoid_positive_start": True},
            ),
            (
                "sparse_predator_prey",
                "SparsePredatorPrey",
                {"mpe_sparse_predator_prey_avoid_initial_capture": True},
            ),
        ):
            with self.subTest(name=name), closing(make_env(name, **options)) as env:
                with patch.object(env.world, "np_random") as rng:
                    draws = 64 * len(env.world.entities)
                    rng.uniform.side_effect = [np.zeros(2) for _ in range(draws)]
                    with self.assertRaisesRegex(RuntimeError, f"{title}.*64"):
                        env.reset()
                    self.assertEqual(rng.uniform.call_count, draws)
                env.reset(seed=0)

    def test_double_spread_unique_agents_changes_only_the_reward(self) -> None:
        """Exercise Gymma's registered teams and a seeded single-agent overlap.

        Returns:
            None. Both Gymma modes return the smaller group size once. The
            two occupancy rules preserve identical motion and strict tangency.
        """
        for count in range(2, 11, 2):
            key = f"mpe:DoubleSpread-{count}ag-v0"
            for mode in ("sum", "mean"):
                with self.subTest(count=count, mode=mode), closing(
                    _GymmaWrapper(key, seed=798, reward_scalarisation=mode)
                ) as original, closing(
                    _GymmaWrapper(
                        key,
                        seed=798,
                        reward_scalarisation=mode,
                        mpe_double_spread_unique_agents=True,
                    )
                ) as unique:
                    np.testing.assert_array_equal(original.reset()[0], unique.reset()[0])
                    idle = [0] * count
                    if count == 4:
                        # Only the third agent reaches either landmark, and it reaches both.
                        self.assertEqual(original.step(idle)[0], 1)
                        self.assertEqual(unique.step(idle)[0], 0)
                        np.testing.assert_array_equal(original.get_obs(), unique.get_obs())
                    # Extra agents away from both goals should have no effect.
                    # An even split then scores exactly half the team size.
                    for env in (original, unique):
                        for group in (1, count // 2):
                            env.reset()
                            world = env.original_env.unwrapped.world
                            for landmark, x in zip(world.landmarks, (-0.7, 0.7)):
                                landmark.state.p_pos[:] = (x, 0)
                            for i, agent in enumerate(world.agents):
                                x = (-0.7, 0.7)[i % 2] if i < 2 * group else 0
                                agent.state.p_pos[:] = (x, 0)
                            self.assertEqual(env.step(idle)[0], group)
                    for radius, before, after in (
                        (0.15, count, count // 2),
                        (0.20, 0, 0),
                    ):
                        for env, expected in ((original, before), (unique, after)):
                            env.reset()
                            world = env.original_env.unwrapped.world
                            for agent in world.agents:
                                agent.state.p_pos[:] = 0
                            for landmark, x in zip(world.landmarks, (-radius, radius)):
                                landmark.state.p_pos[:] = (x, 0)
                            self.assertEqual(env.step(idle)[0], expected)
                        np.testing.assert_array_equal(original.get_obs(), unique.get_obs())

    def test_double_spread_team_score_follows_the_effective_scenario(self) -> None:
        """Check Gymma's scalar path against the standalone particle interface.

        Returns:
            None. Seed 798 scores one through either Gymma registration.
            Standalone MPE retains its vector and benchmark. SimpleSpread
            sums individual payoffs. Custom callbacks keep vector reduction.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        key = "mpe:DoubleSpread-4ag-v0"
        size = {"N": 4}
        idle = [0] * 4
        with closing(make_env("simple_doublespread", benchmark=True, world_options=size)) as env:
            initial, _ = env.reset(seed=798)
            following, rewards, _, _, info = env.step(idle)
            self.assertEqual(rewards, [4.0] * 4)
            self.assertEqual(info["n"], [1.0] * 4)
        override = dict(scenario_name="simple_doublespread", world_options=size)
        for task, options in ((key, {}), ("mpe:SimpleReference-v0", override)):
            with self.subTest(key=task), closing(
                _GymmaWrapper(task, seed=798, benchmark=True, time_limit=1, **options)
            ) as wrapped:
                np.testing.assert_array_equal(wrapped.reset()[0], initial)
                native = wrapped.original_env.unwrapped
                with patch.object(native, "reward_callback", wraps=native.reward_callback) as call:
                    self.assertEqual(wrapped.step(idle), (1.0, True, {"episode_limit": True}))
                    call.assert_called_once()
                np.testing.assert_array_equal(wrapped.get_obs(), following)
                self.assertEqual(wrapped.get_info()["n"], info["n"])

        with closing(_GymmaWrapper(key, scenario_name="simple_spread", seed=17)) as spread:
            spread.reset()
            score, _, _ = spread.step([0] * 3)
            native = spread.original_env.unwrapped
            total = sum(native.reward_callback(a, native.world) for a in native.agents)
            self.assertAlmostEqual(score, total)
        for mode, expected in (("sum", 16.0), ("mean", 4.0)):
            with closing(
                _GymmaWrapper(key, reward_scalarisation=mode, reward_callback=Mock(return_value=1))
            ) as custom:
                custom.reset()
                self.assertEqual(custom.step(idle)[0], expected)

    def test_simple_speaker_listener_scores_the_listener_distance_once(self) -> None:
        """Check the listener's assigned goal after both idle and moving steps.

        Returns:
            None. The speaker and listener share one negative squared distance
            in Gymma. Direct MPE keeps its vector, messages and benchmark.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        key = "mpe:SimpleSpeakerListener-v0"
        for mode in ("sum", "mean"):
            with self.subTest(mode=mode), closing(
                make_env("simple_speaker_listener", benchmark=True)
            ) as direct, closing(
                _GymmaWrapper(key, seed=3, reward_scalarisation=mode, benchmark=True)
            ) as wrapped:
                direct.reset(seed=3)
                wrapped.reset()
                native = wrapped.original_env.unwrapped
                for world in (direct.world, native.world):
                    world.agents[0].goal_b.state.p_pos[:] = (-0.5, 0)
                    world.agents[1].state.p_pos[:] = (0.5, 0)
                for actions in ([0, 0], [1, 2], [2, 4]):
                    observations, vector, _, _, info = direct.step(actions)
                    speaker, listener = direct.world.agents
                    offset = listener.state.p_pos - speaker.goal_b.state.p_pos
                    expected = -float(offset @ offset)
                    np.testing.assert_allclose(vector, [2 * expected] * 2)
                    self.assertAlmostEqual(wrapped.step(actions)[0], expected)
                    self.assertEqual(wrapped.get_info()["n"], info["n"])
                    for actual, original in zip(wrapped.get_obs(), observations):
                        np.testing.assert_array_equal(actual[: len(original)], original)

    def test_particle_benchmark_preserves_transitions_and_individual_scores(self) -> None:
        """Exercise scenarios without a specialized benchmark callback.

        Returns:
            None. Benchmark mode reports the individual scenario reward before
            team aggregation and leaves the seeded transition unchanged.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        for name in ("simple", "simple_reference", "simple_push", "simple_doublespread"):
            options = {"N": 4} if name == "simple_doublespread" else {}
            with self.subTest(name=name), closing(
                make_env(name, benchmark=True, world_options=options)
            ) as measured, closing(make_env(name, world_options=options)) as baseline:
                measured.reset(seed=37)
                baseline.reset(seed=37)
                for index in (0, 1):
                    actual = measured.step([index] * measured.n)
                    expected = baseline.step([index] * baseline.n)
                    for obs, target in zip(actual[0], expected[0]):
                        np.testing.assert_array_equal(obs, target)
                    self.assertEqual(actual[1:4], expected[1:4])
                    self.assertEqual(expected[4]["n"], [{}] * baseline.n)
                    individual = [
                        baseline.reward_callback(agent, baseline.world)
                        for agent in baseline.agents
                    ]
                    self.assertEqual(actual[4]["n"], individual)
                    if name == "simple_reference":
                        self.assertNotEqual(individual, actual[1])

    def test_particle_benchmark_preserves_scenario_and_explicit_callbacks(self) -> None:
        """Keep custom benchmark results and caller overrides intact.

        Returns:
            None. Spread still reports its four diagnostics and explicit
            callbacks can replace the default per-agent score.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        with closing(make_env("simple_spread", benchmark=True)) as env:
            env.reset(seed=31)
            info = env.step([0] * env.n)[4]
            self.assertEqual(len(info["n"]), env.n)
            for metrics in info["n"]:
                self.assertIsInstance(metrics, tuple)
                self.assertEqual(len(metrics), 4)

        callback = Mock(return_value={"custom": 9})
        with closing(make_env("simple", benchmark=True, info_callback=callback)) as env:
            env.reset(seed=31)
            self.assertEqual(env.step([0])[4]["n"], [{"custom": 9}])
            callback.assert_called_once_with(env.agents[0], env.world)

    def test_particle_world_without_callbacks_resets_without_rewinding_noise(self) -> None:
        """Exercise the standalone adapter with only an initialized world.

        Returns:
            None. Empty observations match the declared space and the original
            layout is restored. Only an explicit seed repeats the noise stream.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import MultiAgentEnv
        from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios.climbing_spread import (
            Scenario,
        )

        world = Scenario().make_world()
        world.agents[0].u_noise = 0.1
        initial = world.agents[0].state.p_pos.copy()
        with closing(MultiAgentEnv(world)) as env:
            world.agents[0].state.p_pos[:] = 99
            positions = []
            for seed in (17, None, 17):
                obs, info = env.reset(seed=seed)
                self.assertEqual(info, {})
                np.testing.assert_array_equal(env.agents[0].state.p_pos, initial)
                after, rewards, done, truncated, info = env.step([1, 0])
                for rows in (obs, after):
                    self.assertTrue(env.observation_space.contains(rows))
                    for row in rows:
                        self.assertEqual(row.shape, (0,))
                        self.assertEqual(row.dtype, np.float32)
                self.assertEqual(rewards, [0, 0])
                self.assertEqual((done, truncated), ([False, False], [False, False]))
                self.assertEqual(info, {"n": [{}, {}]})
                positions.append(env.agents[0].state.p_pos.copy())
            np.testing.assert_array_equal(positions[0], positions[2])
            self.assertFalse(np.array_equal(positions[0], positions[1]))
            np.testing.assert_array_equal(world.agents[0].state.p_pos, [99, 99])

    def test_particle_callback_overrides_and_empty_reset_options(self) -> None:
        """Allow either the observation or reset callback to be omitted independently.

        Returns:
            None. Unsupported reset options fail before reseeding. The default
            scenario reset still runs when only observations are disabled.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        with closing(make_env("climbing_spread", reset_callback=None)) as env:
            start, _ = env.reset(seed=7)
            moved = env.step([1, 2])[0]
            self.assertFalse(np.array_equal(start, moved))
            np.testing.assert_array_equal(start, env.reset()[0])

        with closing(make_env("climbing_spread", observation_callback=None)) as env:
            with closing(make_env("climbing_spread")) as reference:
                for seed in (7, None):
                    with self.assertRaisesRegex(ValueError, "reset options"):
                        env.reset(seed=23, options={"unknown": True})
                    rows, _ = env.reset(seed=seed, options={})
                    reference.reset(seed=seed)
                    self.assertTrue(env.observation_space.contains(rows))
                    for actual, expected in zip(env.world.entities, reference.world.entities):
                        np.testing.assert_array_equal(actual.state.p_pos, expected.state.p_pos)
                    self.assertEqual(env.step([1, 2])[1:], reference.step([1, 2])[1:])

    def test_silent_particle_needs_no_message_space(self) -> None:
        """Step the bundled single-agent scenario with no communication channels.

        Returns:
            None. All five movement commands are available and only the four
            directions move the particle. Communication stays empty.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        with closing(make_env("simple")) as env:
            self.assertEqual(env.action_space, gym.spaces.Tuple((gym.spaces.Discrete(5),)))
            moves = set()
            for index in range(5):
                initial, _ = env.reset(seed=19)
                obs, rewards, _, _, _ = env.step([index])
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(rewards).all())
                self.assertEqual(env.agents[0].state.c.size, 0)
                self.assertEqual(np.array_equal(initial[0], obs[0]), index == 0)
                moves.add(tuple(env.agents[0].action.u))
            self.assertEqual(len(moves), 5)

    def test_invalid_joint_action_preserves_particle_controls_and_state(self) -> None:
        """Reject missing, extra and invalid indices before changing any agent.

        Returns:
            None. A bad follower action leaves even the leader's movement and
            message unchanged. The next valid step matches an untouched world.
        """
        key = "mpe:SimpleWorldComm-v0"
        with closing(_GymmaWrapper(key, seed=13)) as env, closing(
            _GymmaWrapper(key, seed=13)
        ) as reference:
            env.reset()
            reference.reset()
            native = env.original_env.unwrapped
            other = reference.original_env.unwrapped
            first = (19, 1, 2, 3, 4, 1)
            native.step(first)
            other.step(first)
            for actions in (
                np.array(0),
                [0] * 5,
                [0] * 7,
                [0] * 5 + [5],
                [0] * 5 + [-1],
                [0] * 5 + [True],
                [False] + [0] * 5,
                np.zeros(6, dtype=bool),
            ):
                with self.subTest(actions=actions):
                    with self.assertRaisesRegex(ValueError, "action"):
                        native.step(actions)
                    for agent, original in zip(native.agents, other.agents):
                        np.testing.assert_array_equal(agent.action.u, original.action.u)
                        np.testing.assert_array_equal(agent.action.c, original.action.c)
                        np.testing.assert_array_equal(agent.state.p_pos, original.state.p_pos)
                        np.testing.assert_array_equal(agent.state.p_vel, original.state.p_vel)

            actual = native.step(np.zeros(native.n, dtype=np.int64))
            expected = other.step([0] * other.n)
            for obs, target in zip(actual[0], expected[0]):
                np.testing.assert_array_equal(obs, target)
            self.assertEqual(actual[1:], expected[1:])

    def test_keyboard_actions_drive_particle_agents_in_the_requested_direction(self) -> None:
        """Send key events through the policy and decode them with the real simulator.

        Returns:
            None. Both native encodings move in the selected direction and
            keep speakers on the first message. Releasing a key stops movement.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env
        from pymarlzooplus.envs.multiagent_particle_envs.mpe.policy import InteractivePolicy

        keys = Mock(LEFT=11, RIGHT=13, UP=17, DOWN=19)
        directions = ((11, (-1, 0)), (13, (1, 0)), (17, (0, 1)), (19, (0, -1)))
        for name in ("simple", "simple_speaker_listener", "simple_reference", "simple_world_comm"):
            with self.subTest(name=name), closing(make_env(name, shared_viewer=False)) as env:
                obs, _ = env.reset(seed=17)
                env.viewers = [Mock() for _ in env.agents]
                with patch.dict(sys.modules, {"pyglet.window": Mock(key=keys)}):
                    policies = [InteractivePolicy(env, i) for i in range(env.n)]
                    for direct in (False, True):
                        env.discrete_action_input = direct
                        for symbol, direction in directions:
                            for viewer in env.viewers:
                                viewer.window.on_key_press(symbol, 0)
                            actions = [p.action(obs[i]) for i, p in enumerate(policies)]
                            self.assertTrue(env.action_space.contains(actions))
                            obs, _, _, _, _ = env.step(actions)
                            for agent, viewer in zip(env.agents, env.viewers):
                                expected = direction if agent.movable else (0, 0)
                                np.testing.assert_array_equal(np.sign(agent.action.u), expected)
                                if not agent.silent:
                                    self.assertEqual(agent.action.c[0], 1)
                                    self.assertEqual(agent.action.c.sum(), 1)
                                viewer.window.on_key_release(symbol, 0)
                            idle = [p.action(obs[i]) for i, p in enumerate(policies)]
                            self.assertEqual(idle, [0] * env.n)

    def test_particle_demo_steps_all_agents_and_closes_on_interrupt(self) -> None:
        """Drive a multi-agent demo through a complete step without opening a display.

        Returns:
            None. Every agent receives an action after the initial reset,
            and an interrupted render releases all the windows.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.bin import interactive
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        env = make_env("simple_spread", shared_viewer=False)
        viewers = [Mock(isopen=True) for _ in env.agents]
        env.viewers = list(viewers)
        with patch.object(interactive, "make_env", return_value=env) as factory, patch.object(
            env, "render", side_effect=(None, KeyboardInterrupt)
        ), patch.object(env, "step", wraps=env.step) as step:
            with patch.object(sys, "argv", ["interactive", "-s", "simple_spread.py"]):
                with self.assertRaises(KeyboardInterrupt):
                    interactive.main()
            factory.assert_called_once_with("simple_spread", shared_viewer=False)
            step.assert_called_once_with([0, 0, 0])
            for viewer in viewers:
                viewer.close.assert_called_once_with()

    def test_cartesian_movement_and_messages(self) -> None:
        """Every joint index has a distinct effect with exactly one message."""
        for task, count in (("SimpleReference", 50), ("SimpleWorldComm", 20)):
            wrapper = _GymmaWrapper(key=f"mpe:{task}-v0", seed=29)
            self.addCleanup(wrapper.close)
            wrapper.reset()
            native = wrapper.original_env.unwrapped
            self.assertEqual(wrapper.get_total_actions(), count)
            self.assertTrue(all(len(row) == count for row in wrapper.get_avail_actions()))
            effects = set()
            for index in range(count):
                native.step([index] + [0] * (native.n - 1))
                action = native.world.agents[0].action
                self.assertEqual(action.c.sum(), 1)
                effects.add((tuple(action.u), tuple(action.c)))
            self.assertEqual(len(effects), count)
            self.assertEqual(sum(any(u) and any(c) for u, c in effects), 4 * count // 5)

    def test_opposing_mpe_roles_remain_available_through_the_environment_api(self) -> None:
        """Exercise Gymma directly without training settings or a learner.

        Returns:
            None. Each reduction still uses both sides' native rewards after
            the same physical step, even when the roles have opposing goals.
        """
        tasks = (
            "SimpleAdversary",
            "SimpleCrypto",
            "SimplePush",
            "SimpleTag",
            "SimpleWorldComm",
            "SparsePredatorPrey",
        )
        for task in tasks:
            for mode in ("sum", "mean"):
                with self.subTest(task=task, mode=mode), closing(
                    REGISTRY["gymma"](key=f"mpe:{task}-v0", seed=29, reward_scalarisation=mode)
                ) as env:
                    env.reset()
                    reward, _, _ = env.step([0] * env.n_agents)
                    native = env.original_env.unwrapped
                    rewards = [native.reward_callback(a, native.world) for a in native.agents]
                    self.assertEqual({agent.adversary for agent in native.agents}, {True, False})
                    expected = sum(rewards) if mode == "sum" else sum(rewards) / env.n_agents
                    self.assertAlmostEqual(reward, expected)

    def test_sparse_predator_prey_capture_ends_only_the_registered_task(self) -> None:
        """Reproduce a first-step capture without editing the seeded world.

        Returns:
            None. All four agents terminate together and keep their original
            rewards, observations and diagnostics. Direct factory calls and
            SimpleTag retain their continuing behavior.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        key = "mpe:SparsePredatorPrey-v0"
        idle = [0] * 4
        with self.assertRaisesRegex(ValueError, "end_on_capture"):
            make_env("sparse_predator_prey", end_on_capture="False")
        with closing(make_env("sparse_predator_prey", benchmark=True)) as legacy, closing(
            _GymmaWrapper(key, seed=568, benchmark=True)
        ) as env:
            native = env.original_env.unwrapped
            legacy.reset(seed=568)
            env.reset()
            old_obs, old_rewards, old_done, _, old_info = legacy.step(idle)
            obs, rewards, done, truncated, info = native.step(idle)
            self.assertEqual(rewards, [1, 1, 0, -20])
            self.assertEqual(rewards, old_rewards)
            self.assertEqual(info, {"n": [1, 1, 0, 0]})
            self.assertEqual(info, old_info)
            for row, expected in zip(obs, old_obs):
                np.testing.assert_array_equal(row, expected)
            self.assertEqual(old_done, [False] * 4)
            self.assertEqual(done, [True] * 4)
            self.assertEqual(truncated, [False] * 4)

        tag = "mpe:SimpleTag-v0"
        for task, options in (
            (tag, {}),
            (tag, {"scenario_name": "sparse_predator_prey"}),
            (key, {"scenario_name": "simple_tag"}),
            (key, {"done_callback": None}),
        ):
            with self.subTest(task=task, options=options), closing(
                _GymmaWrapper(task, seed=568, time_limit=2, **options)
            ) as env:
                env.reset()
                self.assertEqual(env.step(idle)[1:], (False, {"episode_limit": False}))
                self.assertEqual(env.step(idle)[1:], (True, {"episode_limit": True}))

    def test_sparse_predator_prey_capture_precedes_the_time_limit(self) -> None:
        """Distinguish a capture from a timeout at the final allowed step.

        Returns:
            None. One predator inside and one exactly on the boundary leave
            the prey free. Moving the second just inside ends the episode.
            Only a time limit without capture permits bootstrapping.
        """
        key = "mpe:SparsePredatorPrey-v0"
        idle = [0] * 4
        with closing(_GymmaWrapper(key, seed=568, time_limit=2)) as env:
            env.reset()
            self.assertEqual(env.step(idle), (-18, True, {"episode_limit": False}))
            for capture in (False, True):
                env.reset()
                world = env.original_env.unwrapped.world
                first, second, third, prey = world.agents
                radius = 1.8 * (second.size + prey.size)
                for landmark, x in zip(world.landmarks, (-0.8, 0.8)):
                    landmark.state.p_pos[:] = (x, 0.8)
                prey.state.p_pos[:] = 0
                first.state.p_pos[:] = (-0.18, 0)
                second.state.p_pos[:] = (radius, 0)
                third.state.p_pos[:] = (0.75, 0)
                self.assertEqual(env.step(idle), (-10, False, {"episode_limit": False}))
                if capture:
                    second.state.p_pos[0] = np.nextafter(radius, 0.0)
                reward, done, info = env.step(idle)
                self.assertEqual(reward, -18 if capture else -10)
                self.assertTrue(done)
                self.assertEqual(info, {"episode_limit": not capture})
                self.assertEqual(env.get_info()["TimeLimit.truncated"], not capture)

    def test_cooperative_predator_prey_exposes_only_the_three_predators(self) -> None:
        """Check seeded capture, observations and diagnostics through both factories.

        Returns:
            None. The fourth particle moves in the same world and remains visible
            to every predator. Only the predators take actions and earn rewards.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        key = "mpe:CooperativePredatorPrey-v0"
        with closing(make_env("cooperative_predator_prey", benchmark=True)) as native, closing(
            _GymmaWrapper(key, seed=76257, time_limit=1)
        ) as env:
            self.assertEqual((env.n_agents, env.get_total_actions()), (3, 5))
            self.assertEqual((env.get_obs_size(), env.get_state_size()), (16, 48))
            self.assertEqual(len(native.world.agents), 4)
            self.assertTrue(all(agent.adversary for agent in native.agents))
            (prey,) = native.world.scripted_agents
            self.assertFalse(prey.adversary)
            env.reset()
            for _ in range(2):
                initial, _ = native.reset(seed=76257)
                np.testing.assert_array_equal(initial, env.get_obs())
                with self.assertRaisesRegex(ValueError, "Expected 3 particle actions"):
                    native.step([0] * 4)
                obs, rewards, done, truncated, info = native.step([0] * 3)
                self.assertEqual(sorted(rewards), [0, 1, 1])
                self.assertEqual(info, {"n": rewards})
                self.assertEqual(done, [True] * 3)
                self.assertEqual(truncated, [False] * 3)
                for agent, row in zip(native.agents, obs):
                    np.testing.assert_allclose(row[12:14], prey.state.p_pos - agent.state.p_pos)
                    np.testing.assert_allclose(row[14:], prey.state.p_vel)
            self.assertEqual(env.step([0] * 3), (2, True, {"episode_limit": False}))
            np.testing.assert_array_equal(obs, env.get_obs())

    def test_cooperative_prey_redraws_only_captured_layouts(self) -> None:
        """Compare filtered resets with successive draws from an unmodified world.

        Returns:
            None. A valid layout consumes one draw, including when a single
            predator is close. Repeated rejections consume the entire layout
            each time and leave both instances at the same RNG position.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        name = "cooperative_predator_prey"
        with closing(make_env(name)) as original, closing(
            make_env(name, mpe_predator_prey_avoid_initial_capture=True)
        ) as filtered:
            # Each pair gives the number of rejected draws on two successive resets.
            for seed, rejections in (
                (0, (0, 0)),
                (24, (0, 0)),
                (76257, (1, 0)),
                (15743, (2, 0)),
                (667, (0, 1)),
            ):
                with self.subTest(seed=seed):
                    for episode, skips in enumerate(rejections):
                        reset_seed = seed if episode == 0 else None
                        expected, _ = original.reset(seed=reset_seed)
                        for _ in range(skips):
                            self.assertTrue(
                                original.done_callback(original.agents[0], original.world),
                            )
                            expected, _ = original.reset()
                        actual, _ = filtered.reset(seed=reset_seed)
                        world = filtered.world
                        self.assertFalse(filtered.done_callback(filtered.agents[0], world))
                        np.testing.assert_array_equal(actual, expected)
                        self.assertEqual(len(world.scripted_agents), 1)
                        self.assertEqual(
                            pickle.dumps(world.np_random),
                            pickle.dumps(original.world.np_random),
                        )

    def test_cooperative_prey_reset_does_not_suppress_first_step_captures(self) -> None:
        """Check registered Gymma resets and a legitimate first-step catch.

        Returns:
            None. Only starting positions are filtered. A move bringing a
            second predator into range still wins even at the time limit.
        """
        key = "mpe:CooperativePredatorPrey-v0"
        with closing(
            _GymmaWrapper(
                key,
                seed=76257,
                time_limit=1,
                mpe_predator_prey_avoid_initial_capture=True,
            )
        ) as env:
            initial, _ = env.reset()
            self.assertEqual(env.step([0] * 3), (0, True, {"episode_limit": True}))
            again, _ = env.reset(seed=76257)
            np.testing.assert_array_equal(again, initial)
            obs, _ = env.reset(seed=1571)
            self.assertEqual(sum(np.linalg.norm(row[12:14]) < 0.225 for row in obs), 1)
            self.assertEqual(env.step([0] * 3), (0, True, {"episode_limit": True}))
            env.reset(seed=1571)
            self.assertEqual(env.step([0, 1, 0]), (2, True, {"episode_limit": False}))

    def test_cooperative_prey_invalid_sampler_has_a_bounded_failure(self) -> None:
        """Prevent an infinite reset when every draw is already captured.

        Returns:
            None. A degenerate sampler raises a clear error without returning
            an invalid start. A subsequent seeded reset remains usable.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        with closing(
            make_env("cooperative_predator_prey", mpe_predator_prey_avoid_initial_capture=True)
        ) as env:
            with patch.object(env.world, "np_random") as rng:
                # Put all particles at the origin. A finite sequence catches unbounded retries.
                draws = 64 * len(env.world.entities)
                rng.uniform.side_effect = [np.zeros(2) for _ in range(draws)]
                with self.assertRaisesRegex(RuntimeError, "CooperativePredatorPrey.*64"):
                    env.reset()
                self.assertEqual(rng.uniform.call_count, draws)
            env.reset(seed=0)
            self.assertFalse(env.done_callback(env.agents[0], env.world))

    def test_cooperative_predators_can_catch_a_moving_prey(self) -> None:
        """Replay a pursuit from a seeded start outside capture range.

        Returns:
            None. Pursuing the same prey that escapes idle predators earns a
            terminal reward on step twelve. Earlier steps earn zero.
        """
        key = "mpe:CooperativePredatorPrey-v0"
        # Move up together, then turn left as the prey changes direction.
        pursuit = [(3, 3, 3)] * 2 + [(2, 3, 3)] * 2 + [(2, 2, 2)] * 8
        for chase in (False, True):
            with self.subTest(chase=chase), closing(
                _GymmaWrapper(key, seed=0, time_limit=len(pursuit))
            ) as env:
                obs, _ = env.reset()
                self.assertTrue(all(np.linalg.norm(row[12:14]) > 0.225 for row in obs))
                for step, actions in enumerate(pursuit, start=1):
                    reward, done, info = env.step(actions if chase else (0, 0, 0))
                    last = step == len(pursuit)
                    self.assertEqual(reward, 2 if chase and last else 0)
                    self.assertEqual(done, last)
                    self.assertEqual(info, {"episode_limit": last and not chase})
                    if step == 1:
                        self.assertGreater(np.linalg.norm(env.get_obs()[0][14:]), 0)

    def test_cooperative_predator_prey_aggregates_only_simultaneous_catches(self) -> None:
        """Exercise all contact counts on the last allowed step.

        Returns:
            None. Lone contacts still score zero. Both reductions exclude the
            prey and distinguish a successful catch from a timeout.
        """
        key = "mpe:CooperativePredatorPrey-v0"
        for mode in ("sum", "mean"):
            with closing(
                _GymmaWrapper(key, seed=29, time_limit=1, reward_scalarisation=mode)
            ) as env:
                for count in range(4):
                    with self.subTest(mode=mode, count=count):
                        env.reset()
                        world = env.original_env.unwrapped.world
                        first, second, third, prey = world.agents
                        for landmark, x in zip(world.landmarks, (-0.8, 0.8)):
                            landmark.state.p_pos[:] = (x, 0.8)
                        # Even a full prey action moves at most 0.04 from rest.
                        prey.state.p_pos[:] = 0
                        first.state.p_pos[:] = (-0.16 if count >= 1 else -0.8, 0)
                        second.state.p_pos[:] = (0.16 if count >= 2 else 0.8, 0)
                        third.state.p_pos[:] = (0, 0.16 if count >= 3 else -0.8)
                        reward, done, info = env.step([0] * 3)
                        score = count if count >= 2 else 0
                        self.assertAlmostEqual(reward, score if mode == "sum" else score / 3)
                        self.assertTrue(done)
                        self.assertEqual(info, {"episode_limit": count < 2})

    def test_cooperative_prey_evades_nearby_predators_and_turns_at_the_edge(self) -> None:
        """Check the script at rest, between predators, and near the arena edge.

        Returns:
            None. The prey uses its normal acceleration on one axis. A tie or
            overlap produces a repeatable finite command without a random draw.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        with closing(make_env("cooperative_predator_prey")) as native:
            native.reset(seed=29)
            world = native.world
            first, second, third, prey = world.agents
            prey.state.p_pos[:] = 0
            first.state.p_pos[:] = (-0.8, 0)
            second.state.p_pos[:] = (0.8, 0)
            third.state.p_pos[:] = (0, -0.8)
            rng = pickle.dumps(world.np_random)
            act = prey.action_callback
            np.testing.assert_array_equal(act(prey, world).u, [0, 0])
            first.state.p_pos[:] = (-0.3, 0)
            np.testing.assert_array_equal(act(prey, world).u, [prey.accel, 0])
            second.state.p_pos[:] = (0.3, 0)
            escape = act(prey, world)
            np.testing.assert_array_equal(np.abs(escape.u), [0, prey.accel])
            np.testing.assert_array_equal(escape.c, np.zeros(world.dim_c))
            first.state.p_pos[:] = 0
            escape = act(prey, world)
            self.assertEqual(np.linalg.norm(escape.u), prey.accel)
            np.testing.assert_array_equal(act(prey, world).u, escape.u)
            prey.state.p_pos[:] = (0.8, 0)
            prey.state.p_vel[:] = (1, 0)
            np.testing.assert_array_equal(act(prey, world).u, [-prey.accel, 0])
            self.assertEqual(pickle.dumps(world.np_random), rng)

    def test_mpe_spread_self_collision_rule_preserves_real_contacts(self) -> None:
        """Check exact coverage, overlapping agents and both reward reductions.

        Returns:
            None. Opting in removes only the agent's own collision. Two
            distinct agents at the same position still each pay one point
            and benchmark counts agree with the individual scores.
        """
        for enabled in (False, True):
            for mode in ("sum", "mean"):
                options = {"mpe_spread_exclude_self_collisions": True} if enabled else {}
                with self.subTest(enabled=enabled, mode=mode), closing(
                    _GymmaWrapper(
                        "mpe:SimpleSpread-3-v0",
                        seed=29,
                        reward_scalarisation=mode,
                        benchmark=True,
                        **options,
                    )
                ) as env:
                    env.reset()
                    native = env.original_env.unwrapped
                    for overlap in (False, True):
                        positions = (-0.7, -0.7 if overlap else 0.0, 0.7)
                        for i, x in enumerate(positions):
                            native.agents[i].state.p_pos[:] = (x, 0)
                            native.world.landmarks[i].state.p_pos[:] = (x, 0)
                        score, _, _ = env.step([0] * 3)
                        counts = [int(not enabled) + int(overlap and i < 2) for i in range(3)]
                        self.assertEqual(score, -sum(counts))
                        for agent, count in zip(native.agents, counts):
                            self.assertEqual(native.reward_callback(agent, native.world), -count)
                            metrics = native.info_callback(agent, native.world)
                            self.assertEqual(metrics, (-count, count, 0, 3))

    def test_mpe_world_comm_food_proximity_changes_only_the_distance_term(self) -> None:
        """Isolate food distance, contact, capture and boundary contributions.

        Returns:
            None. Only the nearest-food coefficient changes sign. Predator
            scores and seeded observations remain identical across modes.
        """
        key = "mpe:SimpleWorldComm-v0"
        with closing(_GymmaWrapper(key, seed=41)) as legacy, closing(
            _GymmaWrapper(key, seed=41, mpe_world_comm_food_proximity=True)
        ) as corrected:
            np.testing.assert_array_equal(legacy.reset()[0], corrected.reset()[0])
            for distance, capture, other_reward in (
                (0.0, False, 2.0),
                (0.2, False, 0.0),
                (0.8, False, 0.0),
                (0.2, True, -5.0),
                (0.95, False, -1.0),
            ):
                predators = []
                for env, sign in ((legacy, 1), (corrected, -1)):
                    native = env.original_env.unwrapped
                    world = native.world
                    prey = world.agents[-1]
                    for agent in world.agents[:-1]:
                        agent.state.p_pos[:] = (-0.8, -0.8)
                    prey.state.p_pos[:] = (distance, 0)
                    if capture:
                        world.agents[0].state.p_pos[:] = prey.state.p_pos
                    world.food[0].state.p_pos[:] = (-0.9, 0.9)
                    world.food[1].state.p_pos[:] = (0, 0)
                    self.assertAlmostEqual(
                        native.reward_callback(prey, world),
                        other_reward + sign * 0.05 * distance,
                    )
                    predators.append(native.reward_callback(world.agents[0], world))
                self.assertEqual(predators[0], predators[1])
            for env in (legacy, corrected):
                env.step([0] * env.n_agents)
            np.testing.assert_array_equal(legacy.get_obs(), corrected.get_obs())

    def test_mpe_reward_options_use_the_effective_scenario(self) -> None:
        """Exercise the standalone factory and Gymma with explicit scenario overrides.

        Returns:
            None. Only the effective scenario determines whether Gymma uses
            one team score. Invalid types and mismatches fail before startup.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        spread = "mpe_spread_exclude_self_collisions"
        food = "mpe_world_comm_food_proximity"
        shared = "mpe_climbing_spread_prefer_shared"
        unique = "mpe_double_spread_unique_agents"
        redraw = "mpe_predator_prey_avoid_initial_capture"
        bonus = "mpe_multi_speaker_listener_avoid_initial_bonus"
        for scenario, flag in (
            ("simple_spread", spread),
            ("simple_world_comm", food),
            ("multi_speaker_listener", bonus),
            ("climbing_spread", "mpe_climbing_spread_require_overlap"),
            ("climbing_spread", shared),
            ("simple_doublespread", unique),
            ("cooperative_predator_prey", redraw),
        ):
            options: Dict[str, Any] = {flag: True}
            if scenario == "simple_doublespread":
                options["world_options"] = {"N": 3}
            with self.subTest(scenario=scenario), closing(
                make_env(scenario, **options)
            ) as direct, closing(
                _GymmaWrapper(
                    "mpe:SimpleReference-v0",
                    seed=17,
                    scenario_name=scenario,
                    **options,
                )
            ) as wrapped:
                direct.reset(seed=17)
                wrapped.reset()
                actions = [0] * direct.n
                rewards = direct.step(actions)[1]
                expected = sum(rewards)
                if scenario == "simple_doublespread":
                    expected = direct.reward_callback(direct.agents[0], direct.world)
                elif scenario == "multi_speaker_listener":
                    expected = sum(rewards[len(direct.world.listeners) :])
                elif scenario in ("simple_spread", "climbing_spread"):
                    expected = sum(direct.reward_callback(a, direct.world) for a in direct.agents)
                    self.assertEqual(rewards, [expected] * direct.n)
                self.assertAlmostEqual(expected, wrapped.step(actions)[0])
            for invalid in ("False", 1, None):
                with self.assertRaisesRegex(ValueError, flag):
                    make_env(scenario, **{flag: invalid})
        with self.assertRaisesRegex(ValueError, spread):
            make_env("simple_world_comm", **{spread: True})
        with patch("pymarlzooplus.envs.gym_wrapper.ensure_gym_registration") as register:
            for key, options, field in (
                ("mpe:SimpleSpread-v0", {food: True}, food),
                ("mpe:DoubleSpread-2ag-v0", {spread: True}, spread),
                ("mpe:SimpleSpread-v0", {unique: True}, unique),
                ("mpe:ClimbingSpread-v0", {shared: True, "scenario_name": "simple_push"}, shared),
                ("mpe:DoubleSpread-4ag-v0", {unique: 1}, unique),
                ("mpe:SparsePredatorPrey-v0", {redraw: True}, redraw),
                ("mpe:SimpleSpeakerListener-v0", {bonus: True}, bonus),
                ("mpe:MultiSpeakerListener-v0", {bonus: 0}, bonus),
                ("mpe:CooperativePredatorPrey-v0", {redraw: "False"}, redraw),
                ("mpe:SimpleSpread-v0", {spread: True, "scenario_name": "simple_push"}, spread),
                ("mpe:SimpleWorldComm-v0", {food: 1}, food),
                ("rware:rware-tiny-2ag-v1", {food: True}, food),
            ):
                with self.subTest(key=key, field=field), self.assertRaisesRegex(ValueError, field):
                    _GymmaWrapper(key, **options)
            register.assert_not_called()

    def test_simple_spread_reward_scale_preserves_the_native_task(self) -> None:
        """Check each SimpleSpread registration against its standalone world.

        Returns:
            None. Both Gymma modes return the team total once. Direct MPE
            repeats that total for each agent and produces the same observations.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        for size in (None, 3, 4, 5, 8):
            task = "mpe:SimpleSpread-v0" if size is None else f"mpe:SimpleSpread-{size}-v0"
            options = {} if size is None else {"n_agents_landmarks": size}
            with self.subTest(task=task), closing(
                make_env("simple_spread", world_options=options)
            ) as direct, closing(_GymmaWrapper(task, seed=29)) as default, closing(
                _GymmaWrapper(task, seed=29, reward_scalarisation="mean")
            ) as average:
                initial, _ = direct.reset(seed=29)
                np.testing.assert_array_equal(default.reset()[0], initial)
                np.testing.assert_array_equal(average.reset()[0], initial)
                for offset in (0, 3):
                    actions = [(i + offset) % 5 for i in range(direct.n)]
                    observations, vector, _, _, _ = direct.step(actions)
                    team = sum(direct.reward_callback(a, direct.world) for a in direct.agents)
                    self.assertNotEqual(team, 0.0)
                    np.testing.assert_allclose(vector, [team] * direct.n)
                    for env in (default, average):
                        score, done, info = env.step(actions)
                        self.assertAlmostEqual(score, team)
                        self.assertEqual((done, info), (False, {"episode_limit": False}))
                        np.testing.assert_array_equal(env.get_obs(), observations)

    def test_simple_reference_sums_distinct_partner_payoffs_once(self) -> None:
        """Cover unequal partner distances, movement and communication.

        Returns:
            None. The first step contributes -1 and -0.25. Both Gymma
            modes keep both terms, and only standalone MPE repeats the sum.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        key = "mpe:SimpleReference-v0"
        for mode in ("sum", "mean"):
            with self.subTest(mode=mode), closing(
                make_env("simple_reference", benchmark=True)
            ) as direct, closing(
                _GymmaWrapper(key, seed=3, reward_scalarisation=mode, benchmark=True)
            ) as wrapped:
                direct.reset(seed=3)
                wrapped.reset()
                for world in (direct.world, wrapped.original_env.unwrapped.world):
                    for agent, x in zip(world.agents, (-0.5, 1.0)):
                        agent.state.p_pos[:] = (x, 0)
                        agent.goal_b.state.p_pos[:] = 0
                for actions in ([0, 0], [13, 27], [42, 34]):
                    observations, vector, _, _, info = direct.step(actions)
                    payoffs = []
                    for agent in direct.agents:
                        offset = agent.goal_a.state.p_pos - agent.goal_b.state.p_pos
                        payoffs.append(-float(offset @ offset))
                    if actions == [0, 0]:
                        self.assertEqual(payoffs, [-1.0, -0.25])
                    np.testing.assert_allclose(vector, [sum(payoffs)] * 2)
                    self.assertAlmostEqual(wrapped.step(actions)[0], sum(payoffs))
                    np.testing.assert_allclose(info["n"], payoffs)
                    np.testing.assert_allclose(wrapped.get_info()["n"], payoffs)
                    np.testing.assert_array_equal(wrapped.get_obs(), observations)

            # A replacement callback still follows the native collaborative
            # vector contract. Matching entries alone never imply a scalar.
            with closing(
                _GymmaWrapper(key, reward_scalarisation=mode, reward_callback=Mock(return_value=1))
            ) as custom:
                custom.reset()
                self.assertEqual(custom.step([0, 0])[0], 4 if mode == "sum" else 2)

    def test_climbing_spread_occupancy_uses_the_selected_strict_radius(self) -> None:
        """Check joint payoffs and lone-agent penalties at both occupancy boundaries.

        Returns:
            None. Equality is outside the chosen radius. The two agents use
            the same rule on every landmark, including after a reset.
            The independent benchmark still counts distances below 0.1.
        """
        key = "mpe:ClimbingSpread-v0"
        for enabled, radius in ((False, 0.30), (True, 0.20)):
            options = {"mpe_climbing_spread_require_overlap": True} if enabled else {}
            with self.subTest(enabled=enabled), closing(
                _GymmaWrapper(key, seed=13, benchmark=True, **options)
            ) as env:
                native = env.original_env.unwrapped
                world = native.world
                left, right = world.agents
                for index, (joint, alone) in enumerate(((5, 0), (7, -5), (11, -6))):
                    env.reset()
                    for landmark in world.landmarks:
                        landmark.state.p_pos[:] = (0, 0.9)
                    world.landmarks[index].state.p_pos[:] = 0
                    middle = (0, 0) if enabled else (joint, joint)
                    for x, y, expected in (
                        (0.05, 0.10, (joint, joint)),
                        (0.10, 0.10, (joint, joint)),
                        (0.25, 0.25, middle),
                        (0.15, np.nextafter(radius, 0.0), (joint, joint)),
                        (0.15, radius, (alone, 0)),
                        (radius, 0.15, (0, alone)),
                        (0.30, 0.30, (0, 0)),
                    ):
                        left.state.p_pos[:] = (-x, 0)
                        right.state.p_pos[:] = (y, 0)
                        total, _, _ = env.step([0, 0])
                        scores = tuple(native.reward_callback(a, world) for a in world.agents)
                        self.assertEqual(scores, expected)
                        count = native.info_callback(left, world)[-1]
                        self.assertEqual(count, int(min(x, y) < 0.10))
                        self.assertEqual(total, sum(expected))

    def test_climbing_spread_uses_current_sizes_and_keeps_landmark_priority(self) -> None:
        """Check the selected rule when two landmarks compete for the same agent.

        Returns:
            None. Growing a landmark can bring both agents inside its radius.
            When both goals qualify, the eleven-point goal still takes priority.
        """
        key = "mpe:ClimbingSpread-v0"
        with closing(_GymmaWrapper(key, seed=29, mpe_climbing_spread_require_overlap=True)) as env:
            env.reset()
            native = env.original_env.unwrapped
            world = native.world
            for agent in world.agents:
                agent.state.p_pos[:] = 0
            world.landmarks[0].state.p_pos[:] = (0, 0.9)
            world.landmarks[1].state.p_pos[:] = 0
            world.landmarks[2].state.p_pos[:] = (0.25, 0)
            self.assertEqual(env.step([0, 0])[0], 14)
            world.landmarks[2].size = 0.12
            self.assertEqual(env.step([0, 0])[0], 22)
            # Only the first agent remains on the eleven-point landmark.
            # It gets -6 even though both still occupy the seven-point one.
            world.agents[1].state.p_pos[:] = (-0.10, 0)
            self.assertEqual(env.step([0, 0])[0], 1)

    def test_climbing_spread_prefers_the_best_shared_landmark_only_when_enabled(self) -> None:
        """Check individual payoffs for overlapping and disjoint goals.

        Returns:
            None. A shared goal can outrank either agent's lone penalty.
            Without a common goal, each keeps its highest-priority lone payoff.
            The distance rule independently determines which goals qualify.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        for strict, shared in product((False, True), repeat=2):
            with self.subTest(strict=strict, shared=shared), closing(
                make_env(
                    "climbing_spread",
                    mpe_climbing_spread_require_overlap=strict,
                    mpe_climbing_spread_prefer_shared=shared,
                )
            ) as env:
                world = env.world
                left, right, both, neither = -0.175, 0.175, 0.0, 0.9
                for agent, x in zip(world.agents, (left, right)):
                    agent.state.p_pos[:] = (x, 0)
                # Positions are in 5, 7, 11 order. At x = 0.075 the left agent
                # is 0.25 away, inside only the original occupancy radius.
                for positions, original, preferred in (
                    ((both, left, neither), (-5, 5), (5, 5)),
                    ((both, both, left), (-6, 7), (7, 7)),
                    ((both, right, left), (-6, -5), (5, 5)),
                    ((both, both, both), (11, 11), (11, 11)),
                    ((right, left, left), (-6, 0), (-6, 0)),
                    ((neither, left, right), (-5, -6), (-5, -6)),
                    (
                        (both, 0.075, left),
                        (-6, -5) if strict else (-6, 7),
                        (5, 5) if strict else (7, 7),
                    ),
                ):
                    with self.subTest(positions=positions):
                        for landmark, x in zip(world.landmarks, positions):
                            landmark.state.p_pos[:] = (x, 0)
                        scores = tuple(env.reward_callback(a, world) for a in world.agents)
                        self.assertEqual(scores, preferred if shared else original)

    def test_climbing_spread_shared_goal_changes_only_the_reward(self) -> None:
        """Reproduce the overlapping five- and seven-point goals at seed 1212.

        Returns:
            None. The default pays -5 and +5 for all 25 first moves. The
            opt-in pays +5 each. Both modes keep identical observations,
            benchmark diagnostics and time limits across repeated resets.
        """
        key = "mpe:ClimbingSpread-v0"
        for mode in ("sum", "mean"):
            options = dict(time_limit=1, reward_scalarisation=mode, benchmark=True)
            with self.subTest(mode=mode), closing(
                _GymmaWrapper(key, **options)
            ) as original, closing(
                _GymmaWrapper(key, mpe_climbing_spread_prefer_shared=True, **options)
            ) as preferred:
                first = original.original_env.unwrapped
                second = preferred.original_env.unwrapped
                for actions in product(range(5), repeat=2):
                    initial, _ = original.reset(seed=1212)
                    again, _ = preferred.reset(seed=1212)
                    np.testing.assert_array_equal(initial, again)
                    self.assertEqual(original.step(actions), (0, True, {"episode_limit": True}))
                    self.assertEqual(
                        preferred.step(actions),
                        (10, True, {"episode_limit": True}),
                    )
                    np.testing.assert_array_equal(original.get_obs(), preferred.get_obs())
                    self.assertEqual(
                        first.info_callback(first.agents[0], first.world),
                        second.info_callback(second.agents[0], second.world),
                    )

    def test_mpe_speaker_bonus_cutoff_is_independent_of_squared_distance_cost(self) -> None:
        """Check listener and speaker rewards across the two bonus boundaries.

        Returns:
            None. The default compares squared distance with the radius.
            The opt-in compares distances in the same units, keeps a strict
            cutoff and leaves the squared-distance cost and pair ordering intact.
        """
        field = "mpe_multi_speaker_listener_linear_cutoff"
        for enabled in (False, True):
            options = {field: True} if enabled else {}
            with self.subTest(enabled=enabled), closing(
                _GymmaWrapper("mpe:MultiSpeakerListener-v0", seed=13, benchmark=True, **options)
            ) as env:
                env.reset()
                native = env.original_env.unwrapped
                world = native.world
                for landmark in world.landmarks:
                    landmark.state.p_pos[:] = 0
                for distances in ((0.1, 0.1725, 0.3, 0.42), (0.41, 0.3, 0.17, 0.18)):
                    for speaker, distance in zip(world.speakers, distances):
                        speaker.goal_a.state.p_pos[:] = (distance, 0)
                    total, _, _ = env.step([0] * env.n_agents)
                    threshold = 0.1725 if enabled else np.sqrt(0.1725)
                    scores = [(10 if d < threshold else 0) - d * d for d in distances]
                    self.assertAlmostEqual(total, sum(scores))
                    for speaker, score in zip(world.speakers, scores):
                        for member in (speaker, speaker.goal_a):
                            self.assertAlmostEqual(native.reward_callback(member, world), score)
                            self.assertAlmostEqual(native.info_callback(member, world), score)

    def test_multi_speaker_listener_redraws_whole_layouts_on_initial_bonus(self) -> None:
        """Match accepted starts to successive native draws at each radius.

        Returns:
            None. Every reassignment and position matches the first valid draw
            and both random streams agree on the following episode. Checking a
            layout leaves the pair reward diagnostic empty.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        name = "multi_speaker_listener"
        for linear in (False, True):
            options = {"mpe_multi_speaker_listener_linear_cutoff": linear}
            with closing(make_env(name, **options)) as original, closing(
                make_env(name, mpe_multi_speaker_listener_avoid_initial_bonus=True, **options)
            ) as filtered:
                reference = original.reward_callback.__self__
                scenario = filtered.reward_callback.__self__
                # Counts of rejected layouts on two consecutive resets. Seed 3
                # starts between the two radii, then twice inside the smaller one.
                for seed, skips in (
                    (0, (0, 0)),
                    (3, (0, 2) if linear else (3, 0)),
                    (9364, (1, 0)),
                ):
                    with self.subTest(linear=linear, seed=seed):
                        for episode, count in enumerate(skips):
                            reset_seed = seed if episode == 0 else None
                            expected, _ = original.reset(seed=reset_seed)
                            for _ in range(count):
                                scores = reference.calc_rewards(original.world)
                                self.assertGreater(max(scores), 0)
                                expected, _ = original.reset()
                            actual, _ = filtered.reset(seed=reset_seed)
                            self.assertIsNone(scenario.pair_rewards)
                            for got, want in zip(actual, expected):
                                np.testing.assert_array_equal(got, want)
                            for got, want in zip(filtered.world.entities, original.world.entities):
                                np.testing.assert_array_equal(got.state.p_pos, want.state.p_pos)
                            self.assertEqual(
                                pickle.dumps(filtered.world.np_random),
                                pickle.dumps(original.world.np_random),
                            )
                            for speaker in filtered.world.speakers:
                                self.assertLessEqual(scenario.reward(speaker, filtered.world), 0)

    def test_multi_speaker_listener_can_earn_a_bonus_on_the_first_move(self) -> None:
        """Check Gymma redraws at both cutoffs and then allows an immediate bonus.

        Returns:
            None. No pair earns a bonus by staying still. One listener can
            cross the boundary on the first step, even at the time limit.
        """
        for linear, seed, listener, action in ((False, 36, 2, 1), (True, 66, 3, 2)):
            with self.subTest(linear=linear), closing(
                _GymmaWrapper(
                    "mpe:MultiSpeakerListener-v0",
                    seed=9364,
                    time_limit=1,
                    benchmark=True,
                    mpe_multi_speaker_listener_linear_cutoff=linear,
                    mpe_multi_speaker_listener_avoid_initial_bonus=True,
                )
            ) as env:
                # Seed 9364 needs a redraw under either rule.
                for start in (9364, seed):
                    env.reset(seed=start)
                    self.assertLess(env.step([0] * 8)[0], 0)
                    self.assertLess(max(env.get_info()["n"]), 0)
                env.reset(seed=seed)
                move = [0] * 8
                move[listener] = action
                reward, done, info = env.step(move)
                scores = env.get_info()["n"]
                self.assertGreater(scores[listener], 9)
                self.assertAlmostEqual(reward, sum(scores[4:]))
                self.assertTrue(done)
                self.assertTrue(info["episode_limit"])

    def test_multi_speaker_listener_limits_rejected_layouts(self) -> None:
        """Ensure a degenerate layout generator cannot hang a reset.

        Returns:
            None. A sampler placing every entity at the origin exhausts
            exactly 64 complete draws. A normal seeded reset still succeeds.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        with closing(
            make_env("multi_speaker_listener", mpe_multi_speaker_listener_avoid_initial_bonus=True)
        ) as env:
            with patch.object(env.world, "np_random") as rng:
                rng.choice.return_value = env.world.landmarks[0]
                draws = 64 * len(env.world.entities)
                rng.uniform.side_effect = [np.zeros(2) for _ in range(draws)]
                with self.assertRaisesRegex(RuntimeError, "MultiSpeakerListener.*64"):
                    env.reset()
                self.assertEqual(rng.uniform.call_count, draws)
            env.reset(seed=0)
            self.assertLess(max(env.step([0] * 8)[1]), 0)

    def test_multi_speaker_listener_reduces_one_score_per_pair(self) -> None:
        """Check Gymma's pair reductions against the eight native rewards.

        Returns:
            None. Equal scores from different pairs still contribute separately.
            Resetting assignments leaves one score per speaker, and benchmarks
            retain both members' rewards under either registration.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        override = {"scenario_name": "multi_speaker_listener"}
        idle = [0] * 8
        for key, options in (
            ("mpe:MultiSpeakerListener-v0", {}),
            ("mpe:SimpleReference-v0", override),
        ):
            for mode in ("sum", "mean"):
                with self.subTest(key=key, mode=mode), closing(
                    make_env("multi_speaker_listener", benchmark=True)
                ) as direct, closing(
                    _GymmaWrapper(key, reward_scalarisation=mode, benchmark=True, **options)
                ) as wrapped:
                    assignments = set()
                    for seed in (13, 29):
                        direct.reset(seed=seed)
                        wrapped.reset(seed=seed)
                        assignments.add(tuple(a.speak_ind for a in direct.world.listeners))
                        for distances in ((0, 1, 1, 1), (0, 0, 0, 0), (0, 0.5, 0.75, 1)):
                            for world in (direct.world, wrapped.original_env.unwrapped.world):
                                for speaker, distance in zip(world.speakers, distances):
                                    speaker.goal_b.state.p_pos[:] = 0
                                    speaker.goal_a.state.p_pos[:] = (distance, 0)
                            scores = [10.0 if d == 0 else -(d * d) for d in distances]
                            copies = [scores[a.speak_ind] for a in direct.world.listeners]
                            _, rewards, _, _, info = direct.step(idle)
                            self.assertEqual(rewards, copies + scores)
                            self.assertEqual(info["n"], rewards)
                            expected = sum(scores) if mode == "sum" else sum(scores) / len(scores)
                            self.assertEqual(wrapped.step(idle)[0], expected)
                            self.assertEqual(wrapped.get_info()["n"], rewards)
                    self.assertEqual(len(assignments), 2)

    def test_multi_speaker_listener_custom_rewards_remain_per_agent(self) -> None:
        """Keep custom callbacks independent of the built-in pair assignment.

        Returns:
            None. All eight distinct payoffs contribute to either reduction.
        """
        key = "mpe:MultiSpeakerListener-v0"
        for mode, expected in (("sum", 36), ("mean", 4.5)):
            callback = Mock(side_effect=range(1, 9))
            with self.subTest(mode=mode), closing(
                _GymmaWrapper(key, reward_scalarisation=mode, reward_callback=callback)
            ) as wrapped:
                wrapped.reset()
                self.assertEqual(wrapped.step([0] * 8)[0], expected)
                self.assertEqual(callback.call_count, 8)

    def test_shared_rewards_are_recomputed_after_motion(self) -> None:
        """Check that the sum of pair rewards tracks the current positions.

        Returns:
            None. Consecutive movements change the score on every step.
        """
        wrapper = _GymmaWrapper(key="mpe:MultiSpeakerListener-v0", seed=29)
        self.addCleanup(wrapper.close)
        wrapper.reset()
        native = wrapper.original_env.unwrapped
        scenario = native.reward_callback.__self__
        rewards = []
        for _ in range(3):
            reward, _, _ = wrapper.step([1] * wrapper.n_agents)
            self.assertAlmostEqual(reward, sum(scenario.calc_rewards(native.world)))
            rewards.append(reward)
        self.assertEqual(len(set(rewards)), 3)

    def test_pair_rewards_follow_motion_without_the_default_post_step(self) -> None:
        """Check custom and disabled post-step callbacks over a moving episode.

        Returns:
            None. Every speaker and listener sees the current pair score in
            rewards and benchmark data. A custom hook runs once per step.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env
        from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios import multi_speaker_listener

        for callback in (None, Mock()):
            with self.subTest(callback=callback), closing(
                make_env("multi_speaker_listener", benchmark=True, post_step_callback=callback)
            ) as env:
                env.reset(seed=29)
                totals = []
                for step in range(1, 4):
                    _, rewards, _, _, info = env.step([1] * env.n)
                    scores = multi_speaker_listener.Scenario.calc_rewards(env.world)
                    expected = [scores[agent.speak_ind] for agent in env.world.listeners] + scores
                    self.assertEqual(rewards, expected)
                    self.assertEqual(info["n"], expected)
                    totals.append(sum(rewards))
                    if callback is not None:
                        self.assertEqual(callback.call_count, step)
                        callback.assert_called_with(env.world)
                self.assertEqual(len(set(totals)), 3)

    def test_pair_rewards_follow_the_supplied_world_and_current_goal(self) -> None:
        """Interleave two worlds owned by the same scenario without reset hooks.

        Returns:
            None. Polling a different world or moving a target in place cannot
            reuse a previous bonus. The public score list stays in speaker order.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios import multi_speaker_listener

        scenario = multi_speaker_listener.Scenario(mpe_multi_speaker_listener_linear_cutoff=True)
        first = scenario.make_world()
        second = scenario.make_world()
        self.assertIsNone(scenario.pair_rewards)
        for world, distance in ((first, 0.1), (second, 0.3), (first, 0.2), (first, 0.0)):
            speaker = world.speakers[0]
            listener = speaker.goal_a
            listener.state.p_pos[:] = 0
            speaker.goal_b.state.p_pos[:] = (distance, 0)
            expected = (10 if distance < 0.1725 else 0) - distance**2
            for member in (speaker, listener):
                self.assertAlmostEqual(scenario.reward(member, world), expected)
                self.assertAlmostEqual(scenario.benchmark_data(member, world), expected)
            self.assertEqual(scenario.pair_rewards, scenario.calc_rewards(world))
        scenario.reset_cached_rewards()
        self.assertIsNone(scenario.pair_rewards)

    def test_checkpoint_continues_particle_world(self) -> None:
        """Keep the MPE world's private RandomState across a Gymma restart.

        Returns:
            None. Both the Gym generator and the next scenario reset agree.
        """
        source = _GymmaWrapper(key="mpe:SimpleSpread-3-v0", seed=29)
        self.addCleanup(source.close)
        source.reset()
        saved = json.dumps(checkpoint_rng.capture_environment_rng(source, "gymma"))
        restored = _GymmaWrapper(key="mpe:SimpleSpread-3-v0", seed=41)
        self.addCleanup(restored.close)
        checkpoint_rng.restore_environment_rng(restored, "gymma", json.loads(saved))
        np.testing.assert_array_equal(source.reset()[0], restored.reset()[0])
        self.assertEqual(
            source.original_env.unwrapped.np_random.random(),
            restored.original_env.unwrapped.np_random.random(),
        )

    def test_direct_reset_restarts_only_an_explicit_seed(self) -> None:
        """Replay the world RNG even when bypassing Gymma's explicit seed method."""
        wrapper = _GymmaWrapper(key="mpe:SimpleSpread-3-v0", seed=29)
        self.addCleanup(wrapper.close)
        native = wrapper.original_env.unwrapped
        first, _ = native.reset(seed=29)
        continued, _ = native.reset()
        replayed, _ = native.reset(seed=29)
        np.testing.assert_array_equal(first, replayed)
        self.assertFalse(np.array_equal(first, continued))


class TestGridDynamics(unittest.TestCase):
    """Check observable state and physical interactions in registered simulators."""

    def test_grid_registration_preserves_existing_specs(self) -> None:
        """Open training and evaluation environments in one process.

        Returns:
            None. Independent instances reuse the same registration and keep
            their own horizons. An unrelated registration survives a conflict.
        """
        for kind, key in (
            ("boxpushing", "BoxPushing-6x6-2a-v0"),
            ("capturetarget", "CaptureTarget-6x6-1t-2a-v0"),
        ):
            with self.subTest(kind=kind, case="reuse"), patch.dict(gym.envs.registry):
                gym.envs.registry.pop(key, None)
                with closing(REGISTRY[kind](key=key, time_limit=2)) as train:
                    registered = gym.spec(key)
                    with closing(REGISTRY[kind](key=key, time_limit=5)) as evaluation:
                        self.assertIs(gym.spec(key), registered)
                        self.assertIsNot(
                            train.original_env.unwrapped,
                            evaluation.original_env.unwrapped,
                        )
                        self.assertEqual((train.episode_limit, evaluation.episode_limit), (2, 5))

            with self.subTest(kind=kind, case="conflict"), patch.dict(gym.envs.registry):
                gym.envs.registry.pop(key, None)
                gym.register(id=key, entry_point="other_package:OtherEnv")
                foreign = gym.spec(key)
                with self.assertRaisesRegex(ValueError, key):
                    with closing(REGISTRY[kind](key=key)):
                        pass
                self.assertIs(gym.spec(key), foreign)

    def test_checkpoint_continues_pressure_plate_shuffle(self) -> None:
        """Preserve the permutation shuffled in place across unseeded resets.

        Returns:
            None. Identical conflict resolution requires the starting agent
            order as well as the generator's next random numbers.
        """
        source = _PressurePlateWrapper(key="pressureplate-linear-4p-v0", seed=42)
        self.addCleanup(source.close)
        source.reset()
        source.step([4] * 4)
        saved = json.dumps(checkpoint_rng.capture_environment_rng(source, "pressureplate"))
        restored = _PressurePlateWrapper(key="pressureplate-linear-4p-v0", seed=77)
        self.addCleanup(restored.close)
        checkpoint_rng.restore_environment_rng(restored, "pressureplate", json.loads(saved))
        for env in (source, restored):
            env.reset()
            env.step([4] * 4)
        self.assertEqual(
            source.original_env.unwrapped.agent_order,
            restored.original_env.unwrapped.agent_order,
        )

    def test_pressure_plate_occupancy_seed_and_bounds(self) -> None:
        """The occupancy layer follows resolved movement in all three layouts."""
        for count in (4, 5, 6):
            wrapper = _PressurePlateWrapper(key=f"pressureplate-linear-{count}p-v0", seed=42)
            self.addCleanup(wrapper.close)
            initial, _ = wrapper.reset(seed=42)
            native = wrapper.original_env.unwrapped
            self.assertTrue(native.observation_space.contains(tuple(initial)))
            wrapper.step([3] + [4] * (count - 1))
            current = wrapper.get_obs_agent(0)
            np.testing.assert_array_equal(current[-2:], initial[0][-2:] + [1, 0])
            np.testing.assert_array_equal(current[:25].reshape(5, 5)[2, 1:3], [0, 1])
            repeated, _ = wrapper.reset(seed=42)
            np.testing.assert_array_equal(initial, repeated)

    def test_rectangular_one_hot_is_bijective(self) -> None:
        """Both rectangular orientations map each cell to its row-major offset."""
        for width, height in ((4, 6), (6, 4)):
            wrapper = _CaptureTargetWrapper(
                key="CaptureTarget-6x6-1t-2a-v0",
                time_limit=60,
                seed=1,
                grid_dim=(width, height),
                obs_one_hot=True,
            )
            self.addCleanup(wrapper.close)
            wrapper.reset(seed=1)
            native = wrapper.original_env.unwrapped
            for y in range(height):
                for x in range(width):
                    one_hot = native.one_hot_positions([(x, y)] * native.n_agent)
                    self.assertTrue((one_hot.sum(axis=1) == 1).all())
                    self.assertTrue((one_hot.argmax(axis=1) == y * width + x).all())

    def test_warehouse_flat_observations_equal_dictionary_values(self) -> None:
        """Check message offsets, normalized coordinates, shelf flags and actual values."""
        for bits in (0, 5):
            for normalized in (False, True):
                options = dict(msg_bits=bits, normalised_coordinates=normalized)
                slow = gym.make(
                    "rware-tiny-2ag-hard-v1",
                    observation_type=ObserationType.DICT,
                    **options,
                )
                fast = gym.make("rware-tiny-2ag-hard-v1", **options)
                self.addCleanup(slow.close)
                self.addCleanup(fast.close)
                slow_obs, _ = slow.reset(seed=17)
                fast_obs, _ = fast.reset(seed=17)
                for _ in range(3):
                    self.assertTrue(slow.observation_space.contains(slow_obs))
                    for space, obs, flat in zip(slow.observation_space, slow_obs, fast_obs):
                        np.testing.assert_array_equal(gym.spaces.flatten(space, obs), flat)
                    actions = slow.action_space.sample()
                    slow_obs = slow.step(actions)[0]
                    fast_obs = fast.step(actions)[0]


class TestOvercookedSteps(unittest.TestCase):
    """Exercise native transition validation and per-player accounting."""

    def test_all_bundled_layouts_round_trip_as_data(self) -> None:
        """Check grid strings, nested order settings and the infinite tutorial bonus.

        Returns:
            None. Every bundled layout survives the public dictionary helpers,
            including both spellings of infinity used by the layout and the writer.
        """
        layouts = sorted(Path(overcooked_utils.LAYOUTS_DIR).glob("*.layout"))
        self.assertIn("tutorial_3", [layout.stem for layout in layouts])
        with tempfile.TemporaryDirectory() as root:
            filename = str(Path(root) / "copy")
            for layout in layouts:
                with self.subTest(layout=layout.stem):
                    options = overcooked_utils.read_layout_dict(layout.stem)
                    self.assertIsInstance(options["grid"], str)
                    if layout.stem == "tutorial_3":
                        self.assertEqual(options["order_bonus"], float("inf"))
                    overcooked_utils.save_dict_to_file(options, filename)
                    self.assertEqual(overcooked_utils.load_dict_from_txt(filename), options)

    def test_layout_loader_rejects_expressions_and_non_dictionaries(self) -> None:
        """Reject executable expressions while preserving the original string contents.

        Returns:
            None. Only literal mappings and the exact supported infinity spellings load.
        """
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "layout.txt"
            for text in (
                "[1, 2]",
                "{'grid': sum([1, 2])}",
                "{'order_bonus': float('3')}",
                "{'order_bonus': float('inf', 1)}",
                "{'order_bonus': missing}",
                "{",
            ):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "layout.txt"):
                        overcooked_utils.load_dict_from_file(str(path))
            values = {"text": "inf and float('inf')", "values": (float("inf"), -float("inf"))}
            overcooked_utils.save_dict_to_file(values, str(path))
            self.assertEqual(overcooked_utils.load_dict_from_file(str(path)), values)

    def test_bad_joint_inputs_do_not_advance_the_game(self) -> None:
        """Validate all player inputs before committing any transition.

        Returns:
            None. Malformed input leaves state, counters and the horizon
            intact. A subsequent valid step still succeeds.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnv,
        )

        grid = OvercookedGridworld.from_layout_name("cramped_room")
        env = OvercookedEnv.from_mdp(grid, horizon=1)
        stay = (Action.STAY, Action.STAY)
        for actions, infos in (
            (stay + (Action.STAY,), None),
            (stay[:1], None),
            ((Action.STAY, "invalid"), None),
            (stay, [{}]),
            (stay, [{}, {}, {}]),
            (stay, [{}, None]),
            (stay, {1: {}, 2: {}}),
        ):
            with self.assertRaises(ValueError):
                env.step(actions, infos)
            self.assertEqual(env.state, grid.get_standard_start_state())
            self.assertFalse(env.is_done())
        _, _, done, _, info = env.step(stay, {1: {"id": 1}, 0: {"id": 0}})
        self.assertTrue(done)
        self.assertEqual(info["agent_infos"], [{"id": 0}, {"id": 1}])
        grid = OvercookedGridworld.from_grid(["XSPXX", "O1 2O", "X 3 X", "XDXXX"])
        env = OvercookedEnv.from_mdp(grid, horizon=1)
        _, _, _, _, info = env.step((Action.STAY,) * 3)
        self.assertEqual(info["agent_infos"], [{}, {}, {}])
        self.assertIsNot(info["agent_infos"][0], info["agent_infos"][1])

    def test_fractional_rewards_survive_episode_accounting(self) -> None:
        """Serve a soup and fill a pot at the same time.

        Returns:
            None. Sparse and shaped values retain fractional parts in the
            per-player and team totals. Reset starts fresh counters.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnv,
        )

        grid = OvercookedGridworld.from_grid(
            ["XSPXX", "O12 O", "X   X", "XDXXX"],
            dict(delivery_reward=2.5, rew_shaping_params={"PLACEMENT_IN_POT_REW": 0.125}),
        )
        env = OvercookedEnv.from_mdp(grid, horizon=1)
        first, second = env.state.players
        first.set_object(SoupState.get_soup(first.position, finished=True, book=grid.recipe_book))
        second.set_object(ObjectState("onion", second.position))
        _, reward, _, _, info = env.step((Action.INTERACT, Action.INTERACT))
        self.assertEqual(reward, 2.5)
        episode = info["episode"]
        self.assertEqual(episode["ep_sparse_r"], 2.5)
        self.assertEqual(episode["ep_shaped_r"], 0.125)
        np.testing.assert_array_equal(episode["ep_sparse_r_by_agent"], [2.5, 0])
        np.testing.assert_array_equal(episode["ep_shaped_r_by_agent"], [0, 0.125])
        env.reset()
        _, _, _, _, info = env.step((Action.STAY, Action.STAY))
        self.assertEqual(info["episode"]["ep_sparse_r"], 0)
        self.assertEqual(info["episode"]["ep_shaped_r"], 0)


class TestOvercookedTrajectories(unittest.TestCase):
    """Exercise complete episodes with an optional extra terminal observation."""

    @staticmethod
    def _deliveries(final: bool) -> Dict[str, Any]:
        """Create two scripted deliveries on a custom grid with fractional payoff.

        Args:
            final: Include the separate observation after the last action.

        Returns:
            Two real three-step trajectories with a reward on the last action.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import (
            AgentPair,
            FixedPlanAgent,
            StayAgent,
        )
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnv,
        )

        layout = ["XSPXX", "O1 2O", "X   X", "XDXXX"]
        grid = OvercookedGridworld.from_grid(layout, dict(delivery_reward=2.5))
        state = grid.get_standard_start_state()
        player = state.players[0]
        player.set_object(SoupState.get_soup(player.position, finished=True, book=grid.recipe_book))
        custom = OvercookedGridworld(**dict(grid.mdp_params, start_state=state))
        env = OvercookedEnv.from_mdp(custom, horizon=3)
        first = FixedPlanAgent([Action.STAY, Action.STAY, Action.INTERACT])
        return env.get_rollouts(AgentPair(first, StayAgent()), 2, final_state=final, info=False)

    def test_episode_selection_and_removal_keep_whole_rows(self) -> None:
        """Check dense, mixed-length and metadata rows stay aligned.

        Returns:
            None. Selecting repeated indices preserves all timesteps. Removal
            neither drops metadata nor changes the input on an invalid index.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.benchmarking import (
            AgentEvaluator,
        )
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnv,
        )
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp import (
            overcooked_trajectory as records,
        )

        batch = self._deliveries(True)
        batch["metadatas"]["name"] = ["first", "second"]
        picked = AgentEvaluator.take_traj_indices(batch, [1, 0, 1])
        self.assertEqual(picked["ep_states"].shape, (3, 4))
        self.assertEqual(picked["metadatas"]["name"], ["second", "first", "second"])
        self.assertEqual(OvercookedEnv.get_agent_infos_for_trajectories(picked, 0), {})
        with self.assertRaises(IndexError):
            AgentEvaluator.remove_traj_idx(batch, 2)
        self.assertEqual(batch["metadatas"]["name"], ["first", "second"])
        removed = AgentEvaluator.remove_traj_idx(batch, -1)
        self.assertEqual(removed["metadatas"]["name"], ["second"])
        self.assertEqual(batch["metadatas"]["name"], ["first"])
        self.assertEqual(batch["ep_states"].shape, (1, 4))
        initial = records.append_trajectories(records.get_empty_trajectory(), batch)
        joined = records.append_trajectories(initial, self._deliveries(False))
        reordered = AgentEvaluator.take_traj_indices(joined, [1, 0])
        self.assertEqual([len(row) for row in reordered["ep_states"]], [3, 4])
        for current in (picked, batch, removed, joined, reordered):
            AgentEvaluator.check_trajectories(current)

    def test_delivery_survives_pickle_and_json(self) -> None:
        """Restore trajectories after switching to a grid with different rewards.

        Returns:
            None. Both formats preserve the final transition and fractional
            return. Replaying a custom layout requires no matching layout file.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.benchmarking import (
            AgentEvaluator,
        )
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnv,
        )

        with tempfile.TemporaryDirectory() as directory:
            for final in (False, True):
                original = self._deliveries(final)
                filename = str(Path(directory) / "deliveries")
                AgentEvaluator.save_trajectories(original, filename)
                AgentEvaluator.save_traj_as_json(original, filename)
                OvercookedGridworld.from_layout_name("cramped_room")
                for restored in (
                    AgentEvaluator.load_trajectories(filename),
                    AgentEvaluator.load_traj_from_json(filename),
                ):
                    np.testing.assert_array_equal(restored["ep_returns"], [2.5, 2.5])
                    self.assertEqual(len(restored["ep_actions"][0]), 3 + int(final))
                    soup = restored["ep_states"][0][0].players[0].held_object
                    self.assertEqual(soup.value, 2.5)
                    AgentEvaluator._check_trajectories_dynamics(restored)
                    np.testing.assert_array_equal(
                        OvercookedEnv.get_discounted_rewards(restored, 0.5),
                        [0.625, 0.625],
                    )

    def test_replay_checks_last_transition_with_and_without_extra_state(self) -> None:
        """Corrupt the last real action's reward and termination independently.

        Returns:
            None. The extra terminal observation is never executed as an
            action, and its absence never hides the final real transition.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.benchmarking import (
            AgentEvaluator,
        )

        for final in (False, True):
            trajectory = self._deliveries(final)
            AgentEvaluator._check_trajectories_dynamics(trajectory)
            trajectory["ep_rewards"][1][2] = 2
            with self.assertRaisesRegex(ValueError, "reward"):
                AgentEvaluator._check_trajectories_dynamics(trajectory)
            trajectory["ep_rewards"][1][2] = 2.5
            trajectory["ep_dones"][1][2] = False
            with self.assertRaisesRegex(ValueError, "ending"):
                AgentEvaluator._check_trajectories_dynamics(trajectory)


class TestOvercookedFeatures(unittest.TestCase):
    """Compare policy feature extraction with the full planning interface."""

    def test_features_use_only_the_current_grids_motion_planner(self) -> None:
        """Check planner lifetime and exact feature parity across resets.

        Returns:
            None. A raw step needs no plans. A fixed grid reuses its own
            distances and a layout change invalidates them. Ordinary feature
            extraction leaves joint planning to callers that request it.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnv,
        )
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.planning.planners import (
            NO_COUNTERS_PARAMS,
            MediumLevelActionManager,
        )

        first = OvercookedGridworld.from_layout_name("cramped_room")
        second = OvercookedGridworld.from_layout_name("coordination_ring")
        grids = Mock(side_effect=(first, first, second))
        env = OvercookedEnv(grids, horizon=20, num_mdp=2)
        env.step((Action.STAY, Action.STAY))
        self.assertIsNone(env._mp)
        for grid in (first, second):
            reference = MediumLevelActionManager(grid, NO_COUNTERS_PARAMS)
            for action in (Direction.NORTH, Action.INTERACT, Direction.SOUTH, Direction.WEST):
                obs = env.featurize_state_mdp(env.state)
                self.assertIsNone(env._mlam)
                np.testing.assert_array_equal(obs, grid.featurize_state(env.state, reference))
                env.step((action, Action.STAY))
            self.assertIs(env.mp.mdp, grid)
            if grid is first:
                cached = env.mp
                env.reset()
                self.assertIs(env.mp, cached)
                env.reset()
                self.assertIsNot(env.mp, cached)


class TestRecipeIsolation(unittest.TestCase):
    """Interleave real grids, successor copies and dictionary-key lookups."""

    def test_explicit_layout_starts_are_bound_to_the_new_grid(self) -> None:
        """Check layout loading, copying and resetting with food already in the pot.

        Returns:
            None. A previous grid with a smaller capacity has no effect on a
            three-ingredient order. Mutating a reset state leaves future starts
            and the serialized grid parameters unchanged.
        """
        layout = ["XSPXX", "O1 2O", "X   X", "XDXXX"]
        OvercookedGridworld.from_grid(layout, dict(num_items_for_soup=2, cook_time=9))
        grid = OvercookedGridworld.from_layout_name("old_dynamics_cook_test", cook_time=5)
        params = grid.mdp_params
        initial = grid.get_standard_start_state()
        for current in (grid, grid.copy(), OvercookedGridworld(**params)):
            self.assertEqual(current, grid)
            state = current.get_standard_start_state()
            self.assertEqual(initial, state)
            soup = state.objects[(2, 0)]
            self.assertTrue(soup.is_idle)
            soup.begin_cooking()
            self.assertEqual(soup.cook_time, 5)
            self.assertTrue(current.get_standard_start_state().objects[(2, 0)].is_idle)
        self.assertEqual(params, grid.mdp_params)
        self.assertNotEqual(
            grid,
            OvercookedGridworld.from_layout_name("old_dynamics_cook_test", cook_time=9),
        )
        self.assertNotEqual(grid, OvercookedGridworld(**dict(params, start_state=None)))
        params["terrain"][0][0] = " "
        self.assertEqual(grid.terrain_mtx[0][0], "X")

    def test_configured_zero_reward_and_time(self) -> None:
        """Check fixed and per-ingredient rules containing a numeric zero.

        Returns:
            None. A free delivery gives zero reward. Ingredients with no cost
            contribute zero while the other ingredient keeps its own settings.
        """
        layout = ["XSPXX", "O1 2O", "X   X", "XDXXX"]
        for config, value, duration in (
            (dict(delivery_reward=0, cook_time=0), 0, 0),
            (dict(onion_value=0, tomato_value=5, onion_time=0, tomato_time=4), 5, 4),
            (dict(onion_value=8, tomato_value=0, onion_time=3, tomato_time=0), 8, 3),
        ):
            grid = OvercookedGridworld.from_grid(layout, config)
            state = grid.get_standard_start_state()
            player = state.players[0]
            soup = SoupState.get_soup(
                player.position,
                num_onions=1,
                num_tomatoes=1,
                book=grid.recipe_book,
            )
            soup.begin_cooking()
            self.assertEqual(soup.cook_time, duration)
            self.assertEqual(soup.is_ready, duration == 0)
            for _ in range(duration):
                soup.cook()
            player.set_object(soup)
            _, info = grid.get_state_transition(state, (Action.INTERACT, Action.STAY))
            self.assertEqual(info["sparse_reward_by_agent"], [value, 0])

    def test_state_space_json_preserves_soup_rules(self) -> None:
        """Decode a pot and a held soup after another layout becomes the default.

        Returns:
            None. The pot uses its original recipe once cooking starts and a
            held soup keeps its explicit duration. Neither decode path changes
            the subsequent default recipe settings.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedStateSpace,
        )

        layout = ["XSPXX", "O1 2O", "X   X", "XDXXX"]
        grid = OvercookedGridworld.from_grid(layout, dict(num_items_for_soup=2, cook_time=3))
        state = grid.get_standard_start_state()
        space = OvercookedStateSpace(state)
        state.objects[(2, 0)] = SoupState.get_soup((2, 0), num_onions=2)
        player = state.players[0]
        held = SoupState(
            player.position,
            ingredients=[ObjectState("onion", player.position) for _ in range(2)],
            cook_time=5,
        )
        player.set_object(held)
        data = json.dumps(space.to_jsonable([state]))
        OvercookedGridworld.from_grid(layout, dict(num_items_for_soup=3, cook_time=7))
        (restored,) = space.from_jsonable(json.loads(data))
        pot = restored.objects[(2, 0)]
        for soup, duration in ((pot, 3), (restored.players[0].held_object, 5)):
            self.assertTrue(soup.is_full)
            soup.begin_cooking()
            self.assertEqual(soup.cook_time, duration)
            for _ in range(duration):
                self.assertFalse(soup.is_ready)
                soup.cook()
            self.assertTrue(soup.is_ready)
        self.assertFalse(SoupState.get_soup((2, 0), num_onions=2).is_full)
        with self.assertRaises(KeyError):
            space.from_jsonable([{}])
        self.assertFalse(SoupState.get_soup((2, 0), num_onions=2).is_full)

    def test_grids_keep_rewards_limits_and_cook_times(self) -> None:
        """Different ingredient limits and payoffs must survive alternation and pickling."""
        layout = ["XSPXX", "O1 2O", "X   X", "XDXXX"]
        grids = []
        for size, reward in ((3, 20), (2, 100)):
            config = dict(num_items_for_soup=size, delivery_reward=reward, cook_time=size + 1)
            grid = OvercookedGridworld.from_grid(layout, config)
            grids.append((grid, size, reward))
        for grid, size, reward in grids * 2:
            state = grid.get_standard_start_state()
            self.assertEqual(max(len(order.ingredients) for order in state.all_orders), size)
            soup = SoupState.get_soup(
                state.players[0].position,
                num_onions=size,
                book=grid.recipe_book,
            )
            self.assertTrue(soup.is_full)
            with self.assertRaises(ValueError):
                soup.add_ingredient_from_str("onion")
            soup.auto_finish()
            self.assertEqual(soup.cook_time, size + 1)
            state.players[0].set_object(soup)
            restored = pickle.loads(pickle.dumps(state))
            for current in (state, state.deepcopy(), restored):
                _, info = grid.get_state_transition(current, (Action.INTERACT, Action.STAY))
                self.assertEqual(info["sparse_reward_by_agent"], [reward, 0])

    def test_soup_multiplicity_affects_planner_keys(self) -> None:
        """An extra onion distinguishes soup and game states in dictionaries."""
        grid = OvercookedGridworld.from_grid(["XSPXX", "O1 2O", "X   X", "XDXXX"])
        states = [grid.get_standard_start_state() for _ in range(2)]
        for size, state in enumerate(states, 1):
            player = state.players[0]
            player.set_object(SoupState.get_soup(player.position, num_onions=size))
        self.assertNotEqual(*states)
        lookup = {state: i for i, state in enumerate(states)}
        self.assertEqual(len(lookup), 2)
        for i, state in enumerate(states):
            self.assertEqual(lookup[state.deepcopy()], i)

    def test_planner_lookup_ignores_object_insertion_order(self) -> None:
        """Check grid objects are identified by their positions and contents.

        Returns:
            None. Equivalent states share a key even if assembled in reverse
            order. Elapsed time still distinguishes full state comparisons.
        """
        grid = OvercookedGridworld.from_grid(["XSPXX", "O1 2O", "X   X", "XDXXX"])
        state = grid.get_standard_start_state()
        state.objects[(0, 0)] = ObjectState("onion", (0, 0))
        state.objects[(3, 0)] = ObjectState("dish", (3, 0))
        other = state.deepcopy()
        other.objects = dict(reversed(list(other.objects.items())))
        self.assertEqual(state, other)
        self.assertEqual({state: 7}[other], 7)
        other.timestep += 1
        self.assertTrue(state.time_independent_equal(other))
        self.assertNotEqual(state, other)
        for value in (state, state.all_orders[0], grid):
            self.assertNotEqual(value, None)
            self.assertNotEqual(value, object())
