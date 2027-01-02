from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
import warnings
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np

from pymarlzooplus.envs import REGISTRY
from pymarlzooplus.utils.runtime import checkpoint_rng
from tests.helpers.warehouse_fixtures import prepare_delivery


class TestRealEnvironmentEndings(unittest.TestCase):
    """Check real bundled simulators and Atari ROMs with complete installed dependencies."""

    def test_failed_time_limit_setup_releases_each_gym_backend(self) -> None:
        """Interrupt each production constructor before it can return to the runner.

        Returns:
            None. Every backend is closed once and the time-limit error reaches
            the caller even though the outer wrapper was never assigned.
        """
        import gymnasium as gym

        cases = (
            ("gymma", "mpe:SimpleSpread-v0", "gym_wrapper.TimeLimit"),
            ("boxpushing", "BoxPushing-6x6-2a-v0", "boxpushing_wrapper.TimeLimitBP"),
            ("capturetarget", "CaptureTarget-6x6-1t-2a-v0", "capturetarget_wrapper.TimeLimitCT"),
            (
                "pressureplate",
                "pressureplate-linear-4p-v0",
                "pressureplate_wrapper.TimeLimitPressurePlate",
            ),
            ("overcooked", "cramped_room", "overcooked_wrapper.TimeLimitOvercooked"),
        )
        for kind, key, adapter in cases:
            with self.subTest(kind=kind):
                backend = mock.Mock(spec=gym.Env)
                failure = RuntimeError("time limit setup failed")
                with mock.patch.object(gym, "make", return_value=backend):
                    with mock.patch("pymarlzooplus.envs." + adapter, side_effect=failure):
                        with self.assertRaises(RuntimeError) as caught:
                            REGISTRY[kind](key=key, time_limit=2)
                self.assertIs(caught.exception, failure)
                backend.close.assert_called_once_with()

    def test_overcooked_headless_uses_only_the_gym_adapter(self) -> None:
        """Collect a real episode without importing optional display or agent adapters.

        Returns:
            None. A clean process can build and step the Gym task with the
            rendering and PettingZoo packages unavailable.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "for name in ('cv2', 'pygame', 'IPython', 'ipywidgets', 'pettingzoo'):\n"
                "    sys.modules[name] = None\n"
                "from pymarlzooplus.envs import REGISTRY\n"
                "env = REGISTRY['overcooked'](key='cramped_room', time_limit=2, render=False)\n"
                "try:\n"
                "    env.reset()\n"
                "    assert not env.step([4, 4])[1]\n"
                "    assert env.step([4, 4])[1]\n"
                "finally:\n"
                "    env.close()\n",
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_overcooked_native_observation_space(self) -> None:
        """Check both player orders, terminal observations and the raw state space.

        Returns:
            None. Dictionary samples are valid and independent of the simulator.
            The wrapper exposes the same two feature rows and centralized state.
        """
        import gymnasium as gym

        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
            OvercookedState,
        )

        wrapper = REGISTRY["overcooked"](key="cramped_room", seed=17, time_limit=2)
        self.addCleanup(wrapper.close)
        native = wrapper.original_env
        space = native.observation_space
        self.assertIsInstance(space, gym.spaces.Dict)
        self.assertEqual(
            set(space.spaces),
            {"both_agent_obs", "other_agent_env_idx", "overcooked_state"},
        )
        self.assertFalse(space.is_np_flattenable)
        self.assertTrue(space.contains(space.sample()))
        with self.assertRaisesRegex(ValueError, "reset options"):
            native.unwrapped.reset(options={"layout": "unknown"})
        seen = set()
        for seed in range(8):
            initial, _ = native.reset(seed=seed, options={})
            seen.add(initial["other_agent_env_idx"])
            stepped, _, _, _, _ = native.step((4, 4))
            final, _, done, _, _ = native.step((4, 4))
            self.assertTrue(done)
            for time, observation in enumerate((initial, stepped, final)):
                self.assertTrue(space.contains(observation))
                self.assertIsInstance(observation["overcooked_state"], OvercookedState)
                self.assertEqual(observation["overcooked_state"].timestep, time)
            self.assertFalse(space.contains(dict(initial, overcooked_state={})))
            self.assertFalse(space.contains(dict(initial, other_agent_env_idx=2)))
            self.assertFalse(space.contains(dict(initial, both_agent_obs=(np.zeros(1),))))
        self.assertEqual(seen, {0, 1})
        state_space = space["overcooked_state"]
        sample = state_space.sample()
        sample.timestep = 99
        self.assertEqual(state_space.sample().timestep, 0)
        self.assertEqual(native.unwrapped.base_env.state.timestep, 2)
        encoded = json.dumps(space.to_jsonable([initial, final]))
        for original, decoded in zip((initial, final), space.from_jsonable(json.loads(encoded))):
            self.assertTrue(space.contains(decoded))
            self.assertEqual(original["overcooked_state"], decoded["overcooked_state"])
            np.testing.assert_array_equal(original["both_agent_obs"], decoded["both_agent_obs"])

        obs, state = wrapper.reset(seed=17)
        self.assertTrue(wrapper._env.observation_space.contains(obs))
        self.assertEqual(wrapper.get_obs_size(), len(obs[0]))
        self.assertEqual(wrapper.get_state_size(), len(state))
        np.testing.assert_array_equal(state, np.concatenate(obs).astype(np.float32))
        wrapper.step([5, 0])
        self.assertTrue(wrapper._env.observation_space.contains(wrapper.get_obs()))

    def test_native_overcooked_samples_valid_joint_actions(self) -> None:
        """Check Gymnasium's joint action contract and the per-agent controller width.

        Returns:
            None. Every native sample can be stepped without padding or repair.
            Malformed actions leave the simulator at the same timestep.
        """
        wrapper = REGISTRY["overcooked"](key="cramped_room", seed=17, time_limit=4)
        self.addCleanup(wrapper.close)
        native = wrapper.original_env.unwrapped
        self.assertEqual(wrapper.get_total_actions(), 6)
        self.assertEqual(wrapper.get_avail_actions(), [[1] * 6] * 2)
        native.reset(seed=19)
        native.action_space.seed(37)
        for invalid in (2, [1], [1, 2, 3], [0, -1], [6, 0]):
            self.assertFalse(native.action_space.contains(invalid))
            with self.assertRaisesRegex(ValueError, "joint action"):
                native.step(invalid)
        for index in range(4):
            action = native.action_space.sample()
            self.assertEqual(len(action), 2)
            self.assertTrue(native.action_space.contains(action))
            _, _, done, truncated, _ = native.step(action)
            self.assertEqual(done, index == 3)
            self.assertFalse(truncated)
        wrapper.reset()
        wrapper.step([5, 0])
        self.assertEqual(len(wrapper.get_obs()), 2)

    def test_overcooked_agent_pair_records_complete_trajectory(self) -> None:
        """Check the standalone rollout helper against the five-value step API.

        Returns:
            None. Every transition keeps its own reward and episode information.
            The optional final observation is separate from the step count.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import (
            AgentPair,
            StayAgent,
        )

        wrapper = REGISTRY["overcooked"](key="cramped_room", seed=17, time_limit=3)
        self.addCleanup(wrapper.close)
        wrapper.reset()
        base = wrapper.original_env.unwrapped.base_env
        pair = AgentPair(StayAgent(), StayAgent())
        trajectory, length, sparse, shaped = base.run_agents(pair, include_final_state=True)
        self.assertEqual((length, sparse, shaped), (3, 0, 0))
        self.assertEqual(trajectory.shape, (4, 5))
        self.assertEqual([state.timestep for state in trajectory[:, 0]], [0, 1, 2, 3])
        self.assertEqual(trajectory[:, 3].tolist(), [False, False, True, True])
        self.assertIn("episode", trajectory[2, 4])
        self.assertIsNone(trajectory[3, 4])

    def test_overcooked_parallel_adapter_preserves_player_features(self) -> None:
        """Check built-in agents and custom feature extractors through the public import.

        Returns:
            None. Observations follow player identity at reset and every step.
            Dictionary order does not change actions or final per-player flags.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import (
            AgentPair,
            StayAgent,
        )
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            OvercookedEnvPettingZoo,
        )

        wrapper = REGISTRY["overcooked"](key="cramped_room", seed=17, time_limit=2)
        self.addCleanup(wrapper.close)
        base = wrapper.original_env.unwrapped.base_env
        pair = AgentPair(StayAgent(), StayAgent())
        adapter = OvercookedEnvPettingZoo(base, pair)
        self.addCleanup(adapter.close)
        first, second = adapter.possible_agents
        observations, _ = adapter.reset(seed=19)
        samples = [adapter.action_space(first).sample() for _ in range(10)]
        adapter.reset(seed=19)
        self.assertEqual([adapter.action_space(first).sample() for _ in range(10)], samples)
        for invalid in ({first: 4}, {first: -1, second: 5}):
            with self.assertRaisesRegex(ValueError, "joint action"):
                adapter.step(invalid)
        for index, name in enumerate(adapter.possible_agents):
            expected = base.featurize_state_mdp(base.state)[index]
            np.testing.assert_array_equal(observations[name], expected)
            self.assertTrue(adapter.observation_space(name).contains(observations[name]))
            self.assertIs(adapter.action_space(name), adapter.action_spaces[name])
        for last in (False, True):
            with mock.patch.object(base, "step", wraps=base.step) as step:
                observations, rewards, terminated, truncated, info = adapter.step(
                    {second: 5, first: 4},
                )
            self.assertEqual(step.call_args.args[0], ((0, 0), "interact"))
            for index, name in enumerate(adapter.possible_agents):
                expected = base.featurize_state_mdp(base.state)[index]
                np.testing.assert_array_equal(observations[name], expected)
                self.assertTrue(adapter.observation_space(name).contains(observations[name]))
                self.assertIs(terminated[name], False)
                self.assertIs(truncated[name], last)
                self.assertIn(name, rewards)
                self.assertIn(name, info)
            self.assertEqual(adapter.agents, [] if last else [first, second])
        self.assertEqual(adapter.step({}), ({}, {}, {}, {}, {}))
        adapter.reset()
        self.assertEqual(adapter.agents, [first, second])

        # A policy may expose a single private feature row instead of a pair.
        pair.a1.featurize = mock.Mock(return_value=[np.array([-2.0, 4.0])])
        custom = OvercookedEnvPettingZoo(base, pair)
        self.addCleanup(custom.close)
        initial, _ = custom.reset()
        following = custom.step({first: 4, second: 4})[0]
        for sample in (initial[second], following[second]):
            self.assertTrue(custom.observation_space(second).contains(sample))
            np.testing.assert_array_equal(sample, [-2.0, 4.0])

    def test_overcooked_player_assignment_uses_its_own_stream(self) -> None:
        """Check construction, continuation, reseeding and full checkpoint replay.

        Returns:
            None. Interleaved environments agree on the player permutation for
            every reset, without advancing NumPy's uniform replay sampler.
        """
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(123)
        first = REGISTRY["overcooked"](key="cramped_room", seed=17, time_limit=2)
        self.addCleanup(first.close)
        second = REGISTRY["overcooked"](key="cramped_room", seed=17, time_limit=2)
        self.addCleanup(second.close)
        choices = []
        for _ in range(12):
            left, _ = first.reset()
            right, _ = second.reset()
            np.testing.assert_array_equal(left, right)
            choices.append(first.original_env.unwrapped.agent_idx)
            self.assertEqual(choices[-1], second.original_env.unwrapped.agent_idx)
        self.assertEqual(set(choices), {0, 1})
        first.reset(seed=17)
        self.assertEqual(first.original_env.unwrapped.agent_idx, choices[0])
        first.reset(seed=81)
        expected = first.original_env.unwrapped.agent_idx
        for _ in range(6):
            first.reset(seed=81)
            self.assertEqual(first.original_env.unwrapped.agent_idx, expected)

        snapshot = json.dumps(checkpoint_rng.capture_environment_rng(first, "overcooked"))
        checkpoint_rng.restore_environment_rng(second, "overcooked", json.loads(snapshot))
        for _ in range(12):
            first.reset()
            second.reset()
            self.assertEqual(
                first.original_env.unwrapped.agent_idx,
                second.original_env.unwrapped.agent_idx,
            )
        self.assertEqual(np.random.random(), np.random.RandomState(123).random())

    def test_overcooked_baseline_order_does_not_reseed_replay(self) -> None:
        """Check the standalone adapter's synchronized player assignments.

        Returns:
            None. A private baseline generator reproduces the original seed-zero
            draws, including the constructor reset, without reseeding the process.
        """
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
            Overcooked,
        )

        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(41)
        wrapper = REGISTRY["overcooked"](key="cramped_room", seed=17, time_limit=2)
        self.addCleanup(wrapper.close)
        native = wrapper.original_env.unwrapped
        baseline = Overcooked(native.base_env, native.featurize_fn, baselines_reproducible=True)
        self.addCleanup(baseline.close)
        expected = np.random.RandomState(0)
        expected.choice([0, 1])
        for _ in range(10):
            baseline.reset()
            self.assertEqual(baseline.agent_idx, expected.choice([0, 1]))
        self.assertEqual(np.random.random(), np.random.RandomState(41).random())

    def test_single_robot_hard_warehouses_can_deliver_in_v2(self) -> None:
        """Drive a requested shelf to the goal on each external single-robot hard map.

        Returns:
            None. Every map issues one request, rewards its delivery through Gymma
            and replenishes it. Other registrations and explicit sizes are preserved.
        """
        from rware.warehouse import Action

        for size in ("tiny", "small", "medium", "large"):
            with self.subTest(size=size):
                key = f"rware:rware-{size}-1ag-hard-v2"
                with closing(REGISTRY["gymma"](key=key, seed=17)) as environment:
                    environment.reset()
                    native = environment.original_env.unwrapped
                    self.assertEqual(len(native.request_queue), 1)
                    delivered = prepare_delivery(native)
                    reward, done, _ = environment.step([Action.FORWARD.value])
                    self.assertEqual(reward, 1.0)
                    self.assertFalse(done)
                    self.assertEqual(len(native.request_queue), 1)
                    self.assertNotEqual(native.request_queue[0].id, delivered)

        cases = (
            ("1ag-hard", {"request_queue_size": 3}, 3),
            ("1ag-easy", {}, 2),
            ("4ag-hard", {}, 2),
            ("11ag-hard", {}, 5),
        )
        for task, options, count in cases:
            with self.subTest(task=task):
                key = f"rware:rware-tiny-{task}-v2"
                with closing(REGISTRY["gymma"](key=key, seed=17, **options)) as environment:
                    environment.reset()
                    self.assertEqual(len(environment.original_env.unwrapped.request_queue), count)

    def test_tiny_easy_warehouses_have_spare_shelves_in_both_versions(self) -> None:
        """Drive two deliveries on the registered maps that saturated their queues.

        Returns:
            None. Every request is unique before and after the deliveries.
            Adjoining team sizes, larger maps, explicit settings and the
            package's global v2 registrations keep their original values.
        """
        import gymnasium as gym

        for version in (1, 2):
            for count in range(14, 20):
                task = f"rware-tiny-{count}ag-easy-v{version}"
                with self.subTest(task=task):
                    with closing(REGISTRY["gymma"](key="rware:" + task, seed=7)) as env:
                        env.reset()
                        raw = env.original_env.unwrapped
                        expected = min(2 * count, 30)
                        self.assertEqual(len(raw.shelfs), 32)
                        self.assertEqual(len(set(raw.request_queue)), expected)
                        registered = gym.spec(task).kwargs["request_queue_size"]
                        self.assertEqual(registered, expected if version == 1 else 2 * count)

                        # Park the other robots in the first two rows, clear
                        # of both delivery lanes on the bottom edge.
                        for index, robot in enumerate(raw.agents[2:]):
                            robot.y, robot.x = divmod(index, raw.grid_size[1])
                        for robot, shelf, goal in zip(raw.agents, raw.request_queue, raw.goals):
                            robot.x = shelf.x = goal[0]
                            robot.y = shelf.y = goal[1] - 1
                            robot.dir = type(robot.dir).DOWN
                            robot.carrying_shelf = shelf
                        raw._recalc_grid()
                        reward, done, _ = env.step([1, 1] + [0] * (count - 2))
                        self.assertEqual(reward, 2.0)
                        self.assertFalse(done)
                        self.assertEqual(len(raw.request_queue), expected)
                        self.assertEqual(len(set(raw.request_queue)), expected)
                        self.assertFalse(any((s.x, s.y) in raw.goals for s in raw.request_queue))
                        self.assertEqual(env.step([0] * count)[0], 0.0)

            for size, options, expected in (
                ("tiny", {"request_queue_size": 5}, 5),
                ("small", {}, 38),
            ):
                key = f"rware:rware-{size}-19ag-easy-v{version}"
                with closing(REGISTRY["gymma"](key=key, seed=7, **options)) as env:
                    env.reset()
                    self.assertEqual(len(env.original_env.unwrapped.request_queue), expected)

    def test_rware_replacement_does_not_reward_parked_shelves_by_default(self) -> None:
        """Replay a pair of deliveries followed by a wait at the same two bays.

        Returns:
            None. Both versions reproduce the released repeat reward on demand.
            The default fixes both the next request flags and the reward before
            the next step. A seeded reset rebuilds the same initial queue.
        """
        for version in (1, 2):
            key = f"rware:rware-tiny-2ag-v{version}"
            for mode in ("original", "off_goal"):
                with self.subTest(version=version, mode=mode):
                    options = {} if mode == "off_goal" else {"rware_request_replacement": mode}
                    env = REGISTRY["gymma"](key=key, seed=14, time_limit=2, **options)
                    with closing(env):
                        for _ in range(2):
                            env.reset(seed=14)
                            raw = env.original_env.unwrapped
                            self.assertEqual([s.id for s in raw.request_queue], [22, 12])
                            for robot, shelf, goal in zip(raw.agents, raw.request_queue, raw.goals):
                                robot.x = shelf.x = goal[0]
                                robot.y = shelf.y = goal[1] - 1
                                robot.dir = type(robot.dir).DOWN
                                robot.carrying_shelf = shelf
                            raw._recalc_grid()
                            reward, done, _ = env.step([1, 1])
                            self.assertEqual(reward, 2.0)
                            self.assertFalse(done)
                            expected = [11, 22] if mode == "original" else [11, 6]
                            self.assertEqual([s.id for s in raw.request_queue], expected)
                            # The center sensor observes the robot's carried shelf.
                            # Its requested flag must already match the new queue.
                            sensors = np.asarray(env.get_obs())[:, -63:].reshape(2, 9, 7)
                            repeated = int(mode == "original")
                            np.testing.assert_array_equal(sensors[:, 4, 6], [repeated, 0])
                            reward, done, info = env.step([0, 0])
                            self.assertEqual(reward, repeated)
                            self.assertEqual(raw._cur_inactive_steps, 1 - repeated)
                            self.assertTrue(done and info["episode_limit"])

    def test_rware_replacement_capacity_respects_explicit_sizes(self) -> None:
        """Check custom queue sizes before any delivery or random replacement.

        Returns:
            None. Two carriers can occupy both bays. Only the original mode
            can operate with one spare in that case. A lone robot needs one.
        """
        for version in (1, 2):
            key = f"rware:rware-tiny-2ag-v{version}"
            for mode, maximum in (("original", 31), ("off_goal", 30)):
                with self.subTest(version=version, mode=mode):
                    settings = dict(key=key, rware_request_replacement=mode)
                    with self.assertRaisesRegex(ValueError, "request_queue_size"):
                        REGISTRY["gymma"](**settings, request_queue_size=maximum + 1)
                    env = REGISTRY["gymma"](**settings, request_queue_size=maximum)
                    with closing(env):
                        env.reset()
                        self.assertEqual(len(env.original_env.unwrapped.request_queue), maximum)
            single = f"rware:rware-tiny-1ag-v{version}"
            with closing(REGISTRY["gymma"](key=single, request_queue_size=31)) as env:
                env.reset()
                self.assertEqual(len(env.original_env.unwrapped.request_queue), 31)

    def test_rware_global_image_cache_tracks_grid_channels_and_padding(self) -> None:
        """Check reuse on a single board and invalidation on steps and resets.

        Returns:
            None. Spatial and full-shape targets pad the requested axes only.
            Reordered channels, a new episode or a turn always refresh the map.
        """
        import rware.warehouse as external

        from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1 import warehouse as bundled

        for version, module, kind in (
            (1, bundled, bundled.ObserationType.IMAGE),
            (2, external, external.ObservationType.IMAGE),
        ):
            key = f"rware:rware-small-2ag-v{version}"
            env = REGISTRY["gymma"](key=key, seed=7, observation_type=kind)
            with self.subTest(version=version), closing(env):
                env.reset()
                raw = env.original_env.unwrapped
                layers = (module.ImageLayer.AGENT_DIRECTION, module.ImageLayer.GOALS)
                initial = raw.get_global_image(layers)
                self.assertIs(raw.get_global_image(layers), initial)
                reverse = raw.get_global_image(layers[::-1])
                np.testing.assert_array_equal(reverse, initial[::-1])
                spatial = raw.get_global_image(layers, pad_to_shape=(23, 14))
                np.testing.assert_array_equal(spatial, np.pad(initial, ((0, 0), (1, 2), (2, 2))))
                full = raw.get_global_image(layers, pad_to_shape=(5, 23, 14))
                np.testing.assert_array_equal(full, np.pad(initial, ((1, 2), (1, 2), (2, 2))))
                for target in ((19, 10), (1, 20, 10), (23,), (23, 14.5)):
                    with self.assertRaisesRegex(ValueError, "pad_to_shape"):
                        raw.get_global_image(layers, pad_to_shape=target)
                self.assertIs(raw.get_global_image(layers, pad_to_shape=(5, 23, 14)), full)
                before = raw.get_global_image(layers)
                env.step([3, 0])
                turned = raw.get_global_image(layers)
                self.assertFalse(np.array_equal(before[0], turned[0]))
                np.testing.assert_array_equal(turned[1], initial[1])
                env.reset(seed=7)
                restored = raw.get_global_image(layers)
                np.testing.assert_array_equal(restored, initial)
                self.assertIsNot(raw.get_global_image(layers, recompute=True), restored)

    def test_updet_spatial_tasks_train_and_save_through_sacred(self) -> None:
        """Exercise spatial IDs in clean processes with the installed simulators.

        Returns:
            None. Each CLI run builds the policy, trains from replay, evaluates
            and saves checkpoints under the spatial task's original identity.
        """
        for key in (
            "lbforaging:Foraging-grid-1s-11x11-6p-3f-coop-v3",
            "rware:rware-imgdict-Nd-tiny-2ag-hard-v2",
        ):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pymarlzooplus.main",
                        "--config=updet",
                        "--env-config=gymma",
                        "with",
                        f"env_args.key={key}",
                        "env_args.time_limit=3",
                        "seed=19",
                        "t_max=6",
                        "batch_size=1",
                        "buffer_size=4",
                        "test_nepisode=1",
                        "test_interval=3",
                        "learner_log_interval=1",
                        "use_cuda=False",
                        "use_cuda_cnn_modules=False",
                        "save_model=True",
                        "save_replay_buffer=True",
                        f"local_results_path={directory}",
                    ],
                    capture_output=True,
                    encoding="utf-8",
                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1"},
                    timeout=120,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                root = Path(directory)
                (record,) = root.rglob("run.json")
                self.assertEqual(json.loads(record.read_bytes())["status"], "COMPLETED")
                metrics = json.loads((record.parent / "metrics.json").read_bytes())
                self.assertGreaterEqual(len(metrics["loss"]["values"]), 2)
                self.assertTrue(np.isfinite(metrics["loss"]["values"]).all())
                checkpoints = list(root.rglob("checkpoint_metadata.json"))
                self.assertTrue(checkpoints)
                for path in checkpoints:
                    metadata = json.loads(path.read_bytes())
                    self.assertEqual(metadata["env_args"]["key"], key)
                    self.assertTrue((path.parent / "replay_buffer.npz").is_file())

    def test_overlapping_spatial_observations_are_independent(self) -> None:
        """Mutate a returned crop before Gymma's flattening and padding steps.

        Returns:
            None. LBF players share a board and adjacent robots see common
            cells, but callers own their arrays, including after a rotation.
        """
        for version in (2, 3):
            key = f"lbforaging:Foraging-grid-11x11-3p-2f-coop-v{version}"
            with self.subTest(key=key), closing(REGISTRY["gymma"](key=key, seed=7)) as env:
                backend = env.original_env
                initial, _ = backend.reset(seed=7)
                updated = backend.step([0, 0, 0])[0]
                for views in (initial, updated):
                    first, second = views[:2]
                    expected = second.copy()
                    first.fill(-1)
                    np.testing.assert_array_equal(second, expected)
                    self.assertFalse(np.shares_memory(first, second))

        for version in (1, 2):
            for mode in ("img", "imgdict"):
                key = f"rware:rware-{mode}-tiny-2ag-hard-v{version}"
                with self.subTest(key=key), closing(REGISTRY["gymma"](key=key, seed=7)) as env:
                    backend = env.original_env
                    backend.reset(seed=7)
                    native = backend.unwrapped
                    for index, robot in enumerate(native.agents):
                        robot.x, robot.y = index + 1, 1
                    native._recalc_grid()
                    for _ in range(4):
                        views = backend.step([3, 0])[0]
                        first, second = views if mode == "img" else [v["image"] for v in views]
                        self.assertTrue(first.flags.c_contiguous)
                        self.assertFalse(np.shares_memory(first, native.global_layers))
                        expected = second.copy()
                        first.fill(-1)
                        np.testing.assert_array_equal(second, expected)

    def test_spatial_gymma_keys_match_direct_simulator_options(self) -> None:
        """Open LBF grids and RWARE images without bulk optional registration.

        Returns:
            None. Spatial IDs and direct options yield identical seeded rows
            through reset and a joint step. Opening the alias never changes
            the vector registration or installs a global Gymnasium alias.
        """
        import gymnasium as gym
        from rware.warehouse import ObservationType

        from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1 import ObserationType

        cases = [
            (
                "lbforaging:Foraging-grid-2s-11x11-3p-2f-coop-v2",
                "lbforaging:Foraging-2s-11x11-3p-2f-coop-v2",
                {"grid_observation": True},
                75,
            ),
            (
                "lbforaging:Foraging-grid-1s-11x11-6p-3f-coop-v3",
                "lbforaging:Foraging-11x11-6p-3f-coop-v3",
                {"grid_observation": True, "sight": 1},
                27,
            ),
        ]
        for version, kinds, extra in ((1, ObserationType, 7), (2, ObservationType, 6)):
            for mode, kind, width in (
                ("img", kinds.IMAGE, 45),
                ("imgdict", kinds.IMAGE_DICT, 45 + extra),
            ):
                for suffix in ("", "-Nd"):
                    options = {
                        "observation_type": kind,
                        "image_observation_directional": not suffix,
                    }
                    cases.append(
                        (
                            f"rware:rware-{mode}{suffix}-tiny-2ag-hard-v{version}",
                            f"rware:rware-tiny-2ag-hard-v{version}",
                            options,
                            width,
                        ),
                    )

        for key, base, settings, expected in cases:
            with self.subTest(key=key), ExitStack() as stack:
                name = key.split(":")[1]
                prior = gym.registry.get(name)
                named = stack.enter_context(closing(REGISTRY["gymma"](key=key, seed=7)))
                original = gym.spec(base.split(":")[1])
                direct = REGISTRY["gymma"](key=base, seed=7, **settings)
                stack.enter_context(closing(direct))
                self.assertEqual(named.original_env.unwrapped.spec.id, name)
                self.assertEqual(named.get_obs_size(), expected)
                named.reset()
                direct.reset()
                np.testing.assert_array_equal(named.get_obs(), direct.get_obs())
                actions = [3 if key.startswith("rware:") else 0] * named.n_agents
                self.assertEqual(named.step(actions), direct.step(actions))
                np.testing.assert_array_equal(named.get_obs(), direct.get_obs())
                self.assertIs(gym.registry.get(name), prior)
                self.assertIs(gym.spec(base.split(":")[1]), original)
                self.assertFalse(original.kwargs.get("grid_observation", False))
                self.assertNotIn("observation_type", original.kwargs)

    def test_rware_image_settings_round_trip_through_checkpoint_json(self) -> None:
        """Reopen direct RWARE image tasks using portable observation settings.

        Returns:
            None. Both versions keep custom layer order, image-dictionary
            features and the specified reference frame after a JSON round trip.
        """
        import rware.warehouse as external

        from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1 import warehouse as bundled
        from pymarlzooplus.utils.environments.task_settings import task_options

        for version, module, kinds in (
            (1, bundled, bundled.ObserationType),
            (2, external, external.ObservationType),
        ):
            with self.subTest(version=version), ExitStack() as stack:
                layers = (module.ImageLayer.AGENT_DIRECTION, module.ImageLayer.AGENTS)
                options = {
                    "key": f"rware:rware-tiny-2ag-hard-v{version}",
                    "observation_type": kinds.IMAGE_DICT,
                    "image_observation_layers": layers,
                    "image_observation_directional": False,
                }
                saved = task_options("gymma", options)
                self.assertEqual(saved["observation_type"], "IMAGE_DICT")
                self.assertEqual(saved["image_observation_layers"], ["AGENT_DIRECTION", "AGENTS"])
                self.assertIs(options["image_observation_layers"], layers)
                first = stack.enter_context(closing(REGISTRY["gymma"](seed=7, **options)))
                second = stack.enter_context(closing(REGISTRY["gymma"](seed=7, **saved)))
                first.reset()
                second.reset()
                self.assertEqual(second.get_obs_size(), 18 + (7 if version == 1 else 6))
                np.testing.assert_array_equal(first.get_obs(), second.get_obs())
                first.step([3, 0])
                second.step([3, 0])
                np.testing.assert_array_equal(first.get_obs(), second.get_obs())

    def test_rware_image_layers_align_on_rectangular_maps(self) -> None:
        """Check local crops, rotations and full-map channels at a tall-map edge.

        Returns:
            None. Robot heading, occupancy and load share the same cell in
            both RWARE versions. A second unloaded robot remains distinct.
        """
        import rware.warehouse as external

        from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1 import warehouse as bundled

        for version, module, kinds in (
            (1, bundled, bundled.ObserationType),
            (2, external, external.ObservationType),
        ):
            key = f"rware:rware-small-2ag-v{version}"
            layer = module.ImageLayer
            channels = (layer.AGENT_LOAD, layer.AGENTS, layer.AGENT_DIRECTION, layer.SHELVES)
            for kind in (kinds.IMAGE, kinds.IMAGE_DICT):
                with self.subTest(version=version, kind=kind):
                    env = REGISTRY["gymma"](
                        key=key,
                        seed=7,
                        observation_type=kind,
                        image_observation_layers=channels,
                        max_steps=4,
                    )
                    with closing(env):
                        env.reset()
                        native = env.original_env.unwrapped
                        carrier, neighbor = native.agents
                        carrier.x, carrier.y = 1, 16
                        neighbor.x, neighbor.y = 2, 16
                        carrier.carrying_shelf = next(
                            s for s in native.shelfs if (s.x, s.y) == (1, 16)
                        )
                        neighbor.dir = module.Direction.DOWN
                        native._recalc_grid()
                        # The neighbor starts east of the carrier. Its relative
                        # position rotates with the crop, its heading code does not.
                        for step, (heading, offset) in enumerate(
                            (("UP", (1, 2)), ("RIGHT", (0, 1)), ("DOWN", (1, 0)), ("LEFT", (2, 1))),
                            1,
                        ):
                            carrier.dir = module.Direction[heading]
                            _, done, info = env.step([0, 0])
                            self.assertEqual(done, step == 4)
                            self.assertEqual(info["episode_limit"], done)
                            observation = native._make_obs(carrier)
                            self.assertTrue(native.observation_space[0].contains(observation))
                            crop = observation if kind == kinds.IMAGE else observation["image"]
                            full = native.get_global_image(channels, recompute=True)
                            own = [1, 1, carrier.dir.value + 1, 1]
                            other = [0, 1, neighbor.dir.value + 1, 1]
                            np.testing.assert_array_equal(full[:, 16, 1], own)
                            np.testing.assert_array_equal(full[:, 16, 2], other)
                            np.testing.assert_array_equal(crop[:, 1, 1], own)
                            np.testing.assert_array_equal(crop[:, offset[0], offset[1]], other)
                            np.testing.assert_array_equal(env.get_obs_agent(0)[-36:], crop.ravel())

    def test_rware_v2_dictionary_matches_flattened_sensors(self) -> None:
        """Check Gymnasium's real dictionary contract against native flat vectors.

        Returns:
            None. Zero-bit sensors omit the message key. Positive widths keep
            the selected bits. Fractional positions, state and timeout flags
            agree through reset, movement and the native step limit.
        """
        import gymnasium as gym
        from rware.warehouse import ObservationType, Warehouse

        task = "rware-tiny-2ag-hard-v2"
        original = gym.spec(task)
        for bits in (0, 2):
            for normalized in (False, True):
                with self.subTest(bits=bits, normalized=normalized), ExitStack() as stack:
                    options = dict(
                        key="rware:" + task,
                        seed=13,
                        max_steps=2,
                        time_limit=4,
                        msg_bits=bits,
                        normalised_coordinates=normalized,
                    )
                    structured = REGISTRY["gymma"](**options, observation_type=ObservationType.DICT)
                    stack.enter_context(closing(structured))
                    flat = stack.enter_context(closing(REGISTRY["gymma"](**options)))
                    native = structured.original_env.unwrapped
                    self.assertIs(gym.spec(task), original)
                    self.assertIs(type(flat.original_env.unwrapped), Warehouse)
                    for step in range(3):
                        if step == 0:
                            structured.reset()
                            flat.reset()
                        else:
                            actions = [5, 6] if bits else [1, 1]
                            transition = structured.step(actions)
                            self.assertEqual(transition, flat.step(actions))
                            self.assertEqual(transition[1], step == 2)
                            self.assertEqual(transition[2]["episode_limit"], step == 2)
                        rows = tuple(native._make_obs(robot) for robot in native.agents)
                        self.assertTrue(native.observation_space.contains(rows))
                        for robot, row in zip(native.agents, rows):
                            position = row["self"]["location"]
                            if normalized:
                                height, width = native.grid_size
                                self.assertEqual(position.dtype, np.dtype(np.float32))
                                np.testing.assert_allclose(
                                    position,
                                    [robot.x / (width - 1), robot.y / (height - 1)],
                                )
                            for sensor in row["sensors"]:
                                self.assertEqual("local_message" in sensor, bool(bits))
                        np.testing.assert_array_equal(structured.get_obs(), flat.get_obs())
                        np.testing.assert_array_equal(structured.get_state(), flat.get_state())

    def test_rware_dictionary_messages_are_private_snapshots(self) -> None:
        """Keep earlier and neighboring observations independent of new messages.

        Returns:
            None. Inspect the native dictionary before Gymma copies it into
            a flat row. Reset values survive a broadcast and an observer
            cannot alter another robot's input or the sender's live bits.
        """
        from rware.warehouse import ObservationType

        from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1 import ObserationType

        for version, mode in ((1, ObserationType.DICT), (2, ObservationType.DICT)):
            key = f"rware:rware-tiny-2ag-hard-v{version}"
            env = REGISTRY["gymma"](key=key, seed=7, msg_bits=2, observation_type=mode)
            with self.subTest(version=version), closing(env):
                backend = env.original_env
                initial, _ = backend.reset(seed=7)
                native = backend.unwrapped
                for index, robot in enumerate(native.agents):
                    robot.x, robot.y = index + 1, 1
                native._recalc_grid()
                first = backend.step([[0, 1, 0], [0, 0, 1]])[0]
                own = first[0]["sensors"][4]["local_message"]
                heard = first[1]["sensors"][3]["local_message"]
                np.testing.assert_array_equal(initial[0]["sensors"][4]["local_message"], [0, 0])
                np.testing.assert_array_equal(heard, [1, 0])
                heard[0] = 0
                np.testing.assert_array_equal(own, [1, 0])
                np.testing.assert_array_equal(native.agents[0].message, [1, 0])
                second = backend.step([[0, 0, 1], [0, 1, 0]])[0]
                np.testing.assert_array_equal(second[0]["sensors"][4]["local_message"], [0, 1])
                np.testing.assert_array_equal(own, [1, 0])
                np.testing.assert_array_equal(heard, [0, 0])

    def test_rware_vector_overrides_restore_messages_on_image_tasks(self) -> None:
        """Check message delivery when explicit modes replace image defaults.

        Returns:
            None. String and native enum overrides expose the normal action
            space and the neighboring robot's bits in both simulator versions.
        """
        from rware.warehouse import ObservationType

        from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1 import ObserationType

        for version, modes in ((1, ObserationType), (2, ObservationType)):
            for prefix, kind in (("img-", "FLATTENED"), ("imgdict-Nd-", modes.DICT)):
                key = f"rware:rware-{prefix}tiny-2ag-hard-v{version}"
                with self.subTest(key=key):
                    options = dict(key=key, seed=7, msg_bits=2, observation_type=kind)
                    with closing(REGISTRY["gymma"](**options)) as env:
                        env.reset()
                        self.assertEqual(env.get_total_actions(), 20)
                        native = env.original_env.unwrapped
                        for index, robot in enumerate(native.agents):
                            robot.x, robot.y = index + 1, 1
                        native._recalc_grid()
                        env.step([13, 14])
                        cells = np.asarray(env.get_obs())[:, -81:].reshape(2, 9, 9)
                        np.testing.assert_array_equal(cells[0, 5, 5:7], [1, 0])
                        np.testing.assert_array_equal(cells[1, 3, 5:7], [0, 1])

    def test_rware_messages_follow_local_visibility_in_both_versions(self) -> None:
        """Check Gymma's policy indices against real RWARE v1 and v2 observations.

        Returns:
            None. Messages arrive with the physical command, change on the next
            step, disappear outside sensor range, and survive the final truncation.
        """
        for version in (1, 2):
            with self.subTest(version=version):
                environment = REGISTRY["gymma"](
                    key=f"rware:rware-tiny-2ag-hard-v{version}",
                    seed=7,
                    time_limit=3,
                    msg_bits=2,
                )
                self.addCleanup(environment.close)
                environment.reset()
                native = environment.original_env.unwrapped
                for index, robot in enumerate(native.agents):
                    robot.x, robot.y = index + 1, 1
                native._recalc_grid()
                self.assertEqual(environment.get_total_actions(), 20)
                # Both robots turn right with messages 01 and 10. Then they wait
                # with 00 and 11. The sensor tail has nine cells of nine entries.
                for actions, left, right in (([13, 14], [0, 1], [1, 0]), ([0, 3], [0, 0], [1, 1])):
                    _, done, _ = environment.step(actions)
                    self.assertFalse(done)
                    observations = np.asarray(environment.get_obs())
                    cells = observations[:, -81:].reshape(2, 9, 9)
                    np.testing.assert_array_equal(cells[0, 5, 5:7], right)
                    np.testing.assert_array_equal(cells[1, 3, 5:7], left)
                    np.testing.assert_array_equal(environment.get_state(), observations.ravel())
                native.agents[1].x = 4
                native._recalc_grid()
                _, done, info = environment.step([1, 2])
                self.assertTrue(done)
                self.assertTrue(info["episode_limit"])
                cells = np.asarray(environment.get_obs())[:, -81:].reshape(2, 9, 9)
                np.testing.assert_array_equal(cells[:, 4, 5:7], [[0, 1], [1, 0]])
                self.assertFalse(np.delete(cells[:, :, 5:7], 4, axis=1).any())

    def test_discrete_samples_respect_masks_and_isolate_random_streams(self) -> None:
        """Check legal, repeatable samples from all five Gym-based wrappers.

        Returns:
            None. No agent samples a padded action. Sampling leaves both the
            learner's global generators and the next simulator layout unchanged.
            Reseeding and checkpoint restoration reproduce the expected draws.
        """
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        for kind, key in (
            ("gymma", "mpe:SimpleWorldComm-v0"),
            ("gymma", "mpe:SimpleSpeakerListener-v0"),
            ("boxpushing", "BoxPushing-6x6-2a-v0"),
            ("capturetarget", "CaptureTarget-6x6-1t-2a-v0"),
            ("pressureplate", "pressureplate-linear-4p-v0"),
            ("overcooked", "cramped_room"),
        ):
            with self.subTest(key=key):
                env = REGISTRY[kind](key=key, time_limit=2, seed=37)
                self.addCleanup(env.close)
                env.reset()
                masks = env.get_avail_actions()
                random.seed(43)
                np.random.seed(43)
                initial = checkpoint_rng.capture_environment_rng(env, kind)
                actions = [env.sample_actions() for _ in range(100)]
                for joint in actions:
                    self.assertEqual(len(joint), env.n_agents)
                    for mask, action in zip(masks, joint):
                        self.assertTrue(mask[action])
                self.assertEqual(random.random(), random.Random(43).random())
                self.assertEqual(np.random.random(), np.random.RandomState(43).random())
                after = checkpoint_rng.capture_environment_rng(env, kind)
                self.assertEqual(initial["generator"], after["generator"])
                expected = [env.sample_actions() for _ in range(8)]
                checkpoint_rng.restore_environment_rng(env, kind, json.loads(json.dumps(after)))
                self.assertEqual([env.sample_actions() for _ in range(8)], expected)
                env.reset(seed=37)
                self.assertEqual([env.sample_actions() for _ in range(100)], actions)
                env.step(actions[0])

    def test_foraging_registration_preserves_the_callers_warning_policy(self) -> None:
        """Check first-time registration with each possible LBF v3 import order.

        Returns:
            None. Gymma preserves native registrations and unrelated user and
            deprecation warnings. A native and an extra layout use the same levels.
        """
        child = """
import sys
import warnings
from contextlib import closing

import gymnasium as gym

native_id = "Foraging-2s-11x11-3p-2f-coop-v3"
extra_id = "Foraging-4s-11x11-3p-2f-coop-v3"
if sys.argv[1] == "package-first":
    import lbforaging
    before = gym.spec(native_id)
else:
    before = None

from pymarlzooplus.envs import REGISTRY

for version in (2, 3):
    key = f"lbforaging:Foraging-4s-11x11-3p-2f-coop-v{version}"
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with closing(REGISTRY["gymma"](key=key, time_limit=2)):
            pass
        warnings.warn("training diagnostic", UserWarning)
        warnings.warn("deprecated training option", DeprecationWarning)
        messages = [(item.category, str(item.message)) for item in seen]
        assert not any("Overriding environment Foraging" in text for _, text in messages)
        assert (UserWarning, "training diagnostic") in messages, (version, messages)
        assert (DeprecationWarning, "deprecated training option") in messages, (version, messages)
if before is not None:
    assert gym.spec(native_id) is before
for task in (native_id, extra_id):
    settings = gym.spec(task).kwargs
    assert settings["min_player_level"] == settings["min_food_level"] == 1
    assert settings["max_player_level"] == 2
    assert settings["max_food_level"] is None
"""
        for order in ("package-first", "gymma-first"):
            with self.subTest(order=order):
                result = subprocess.run(
                    [sys.executable, "-c", child, order],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_foraging_v3_layouts_use_the_released_level_rules(self) -> None:
        """Open every v3 counterpart of the original 47 PyMARL foraging IDs.

        Returns:
            None. Native and added layouts match their names. The installed
            simulator samples legal levels and generates food for the actual
            team, including two-player and larger cooperative cases.
        """
        import gymnasium as gym

        from pymarlzooplus.envs.gym_registration import ensure_gym_registration

        # Use the independent v2 catalog only for the historical task names.
        # The v3 loader must not need to register or construct v2 itself.
        ensure_gym_registration("lbforaging:Foraging-4s-11x11-3p-2f-coop-v2")
        entry = "pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging:ForagingEnv"
        tasks = [s.id[:-2] + "v3" for s in gym.envs.registry.values() if s.entry_point == entry]
        self.assertEqual(len(tasks), 47)
        for task in tasks:
            with self.subTest(task=task):
                key = "lbforaging:" + task
                with closing(REGISTRY["gymma"](key=key, seed=7)) as environment:
                    environment.reset()
                    raw = environment.original_env.unwrapped
                    rows, cols = raw.field.shape
                    sight = "" if raw.sight == rows else f"-{raw.sight}s"
                    coop = "-coop" if raw.force_coop else ""
                    size = f"{rows}x{cols}-{raw.n_agents}p-{raw.max_num_food}f"
                    self.assertEqual(task, f"Foraging{sight}-{size}{coop}-v3")
                    self.assertEqual(raw._max_episode_steps, 50)
                    self.assertIsNone(raw.max_food_level)
                    self.assertTrue((raw.min_player_level == 1).all())
                    self.assertTrue((raw.max_player_level == 2).all())
                    self.assertTrue((raw.min_food_level == 1).all())
                    levels = sorted(player.level for player in raw.players)
                    self.assertTrue(all(level in (1, 2) for level in levels))
                    limit = sum(levels[:3])
                    food = raw.field[raw.field > 0]
                    self.assertGreater(food.size, 0)
                    self.assertTrue((food <= limit).all())
                    if raw.force_coop:
                        self.assertTrue((food == limit).all())
                        self.assertGreater(limit, max(levels))

    def test_foraging_v3_teammate_visibility_matches_the_v2_radius(self) -> None:
        """Compare every observer on identical boards at edges and in the interior.

        Returns:
            None. Both vector layouts and grids agree across versions, including
            at cutoff. Food, full views and flattened grid values are unchanged.
        """
        layouts = (
            [(0, 0), (0, 4), (2, 2), (1, 0)],
            [(1, 5), (4, 5), (3, 7), (0, 4)],
            [(5, 1), (5, 4), (7, 3), (4, 0)],
            [(10, 10), (10, 7), (8, 8), (9, 10)],
            [(5, 5), (2, 5), (3, 7), (5, 4)],
        )
        for prefix, grid, levels in (
            ("2s-", False, True),
            ("2s-", False, False),
            ("4s-", False, True),
            ("", False, True),
            ("2s-", True, True),
            ("4s-", True, False),
            ("", True, True),
        ):
            with self.subTest(prefix=prefix, grid=grid, levels=levels), ExitStack() as stack:
                environments = []
                for version in (2, 3):
                    key = f"lbforaging:Foraging-{prefix}11x11-4p-3f-coop-v{version}"
                    environment = REGISTRY["gymma"](
                        key=key,
                        seed=7,
                        time_limit=len(layouts),
                        grid_observation=grid,
                        observe_agent_levels=levels,
                    )
                    environments.append(stack.enter_context(closing(environment)))
                    environment.reset()
                for step, positions in enumerate(layouts, 1):
                    for environment in environments:
                        raw = environment.original_env.unwrapped
                        raw.field.fill(0)
                        raw.field[1, 1] = raw.field[8, 9] = 3
                        for index, player in enumerate(raw.players):
                            player.position = positions[index]
                            player.level = 1 + index % 2
                        raw._gen_valid_moves()
                        _, done, info = environment.step([0] * 4)
                        self.assertEqual(done, step == len(layouts))
                        self.assertEqual(info["episode_limit"], done)
                    bundled, external = environments
                    np.testing.assert_array_equal(external.get_obs(), bundled.get_obs())
                    np.testing.assert_array_equal(external.get_state(), bundled.get_state())
                    native = external.original_env.unwrapped._make_gym_obs()
                    for original, vector in zip(native, external.get_obs()):
                        if grid or not prefix:
                            np.testing.assert_array_equal(vector, original.ravel())
                        else:
                            np.testing.assert_array_equal(vector[:9], original[:9])

    def test_foraging_vector_bounds_follow_rectangular_board_axes(self) -> None:
        """Check both record types against the physical board at full sight.

        Returns:
            None. Wide and tall boards admit the last row and column in
            either level mode. The square registration and timeout survive.
        """
        import gymnasium as gym

        for version in (2, 3):
            task = f"Foraging-11x11-3p-2f-coop-v{version}"
            for shape in ((5, 9), (9, 5)):
                for levels in (False, True):
                    options = dict(
                        key="lbforaging:" + task,
                        field_size=shape,
                        observe_agent_levels=levels,
                        lbf_food_placement="exact",
                        time_limit=1,
                    )
                    with self.subTest(version=version, shape=shape, levels=levels):
                        with closing(REGISTRY["gymma"](**options)) as env:
                            obs, state = env.reset(seed=0)
                            raw = env.original_env.unwrapped
                            box = raw.observation_space[0]
                            corner = (shape[0] - 1, shape[1] - 1)
                            high = box.high
                            foods = high[:6].reshape(2, 3)
                            np.testing.assert_array_equal(foods[:, :2], [corner] * 2)
                            players = high[6:].reshape(3, -1)
                            np.testing.assert_array_equal(players[:, :2], [corner] * 3)
                            np.testing.assert_array_equal(state, np.concatenate(obs))
                            food = np.argwhere(raw.field)
                            for row, player in zip(obs, raw.players):
                                self.assertTrue(box.contains(row))
                                np.testing.assert_array_equal(row[:6].reshape(2, 3)[:, :2], food)
                                np.testing.assert_array_equal(row[6:8], player.position)
                            end = env.step([0] * 3)
                            self.assertEqual(end, (0.0, True, {"episode_limit": True}))
                            np.testing.assert_array_equal(env.get_obs(), obs)
                            self.assertEqual(gym.spec(task).kwargs["field_size"], (11, 11))

    def test_foraging_v3_grid_does_not_change_the_vector_registration(self) -> None:
        """Open both layouts at once and check their native and flattened spaces.

        Returns:
            None. The original task stays a vector task. Explicit food levels,
            binary agent occupancy and native timeouts survive grid construction.
        """
        import gymnasium as gym

        from pymarlzooplus.envs.gym_registration import ensure_gym_registration

        task = "Foraging-2s-11x11-3p-2f-coop-v3"
        key = "lbforaging:" + task
        ensure_gym_registration(key)
        original = gym.spec(task)
        with ExitStack() as stack:
            grid = REGISTRY["gymma"](
                key=key,
                seed=23,
                grid_observation=True,
                observe_agent_levels=False,
                max_food_level=[3, 5],
            )
            stack.enter_context(closing(grid))
            vector = stack.enter_context(closing(REGISTRY["gymma"](key=key, seed=23)))
            grid.reset()
            vector.reset()
            native = grid.original_env.unwrapped
            box = native.observation_space[0]
            self.assertEqual(box.shape, (3, 5, 5))
            self.assertEqual(box.dtype, np.dtype(np.float32))
            np.testing.assert_array_equal(box.high[:, 0, 0], [1, 5, 1])
            self.assertTrue(native.observation_space.contains(native._make_gym_obs()))
            self.assertEqual(grid.get_obs_size(), 75)
            self.assertEqual(grid.get_state_size(), 225)
            self.assertEqual(vector.get_obs_size(), 15)
            self.assertEqual(vector.get_state_size(), 45)
            self.assertIs(gym.spec(task), original)
            self.assertEqual(original.entry_point, "lbforaging.foraging:ForagingEnv")
            self.assertFalse(original.kwargs["grid_observation"])
            native.current_step = native._max_episode_steps - 1
            _, done, info = grid.step([0] * 3)
            self.assertTrue(done)
            self.assertTrue(info["episode_limit"])

    def test_foraging_v3_reset_is_independent_of_previous_occupancy(self) -> None:
        """Replay the same seed and restore the next unseeded layout into a fresh task.

        Returns:
            None. Player positions, levels, food, observations and state reproduce
            without replacing player objects or rewinding the private reset stream.
        """
        for sight in (2, 4):
            with self.subTest(sight=sight), ExitStack() as stack:
                key = f"lbforaging:Foraging-{sight}s-11x11-3p-2f-coop-v3"
                source = stack.enter_context(closing(REGISTRY["gymma"](key=key, seed=7)))
                restored = stack.enter_context(closing(REGISTRY["gymma"](key=key, seed=19)))
                initial_obs, initial_state = source.reset()
                native = source.original_env.unwrapped
                players = tuple(native.players)
                initial = [(p.position, p.level) for p in players]
                field = native.field.copy()
                first_rng = checkpoint_rng.capture_environment_rng(source, "gymma")
                repeated_obs, repeated_state = source.reset(seed=7)
                for previous, current in zip(players, native.players):
                    self.assertIs(previous, current)
                self.assertEqual([(p.position, p.level) for p in players], initial)
                np.testing.assert_array_equal(native.field, field)
                np.testing.assert_array_equal(repeated_obs, initial_obs)
                np.testing.assert_array_equal(repeated_state, initial_state)
                self.assertEqual(checkpoint_rng.capture_environment_rng(source, "gymma"), first_rng)

                # The restored task has never spawned anyone. Make the source's
                # previous positions collide with its next draws to expose even
                # a reset fix that only applies to explicit seeds.
                saved = json.loads(json.dumps(first_rng))
                checkpoint_rng.restore_environment_rng(restored, "gymma", saved)
                expected_obs, expected_state = restored.reset()
                fresh = restored.original_env.unwrapped
                for old, new in zip(players, fresh.players):
                    old.position = new.position
                actual_obs, actual_state = source.reset()
                self.assertEqual(
                    [(p.position, p.level) for p in players],
                    [(p.position, p.level) for p in fresh.players],
                )
                np.testing.assert_array_equal(native.field, fresh.field)
                np.testing.assert_array_equal(actual_obs, expected_obs)
                np.testing.assert_array_equal(actual_state, expected_state)
                advanced = checkpoint_rng.capture_environment_rng(source, "gymma")
                self.assertNotEqual(advanced["generator"], first_rng["generator"])
                restored_rng = checkpoint_rng.capture_environment_rng(restored, "gymma")
                self.assertEqual(advanced, restored_rng)

    def test_foraging_food_placement_retries_reproduce_complete_native_draws(self) -> None:
        """Check exact placement against the native stream, including partial boards.

        Returns:
            None. A seeded shortfall causes one warning per native environment.
            Exact mode accepts the next complete draw with matching masks,
            rewards, observations, elapsed time and checkpointed generator.
        """
        for version, seed in ((2, 15), (3, 3)):
            for prefix in ("", "grid-"):
                key = f"lbforaging:Foraging-{prefix}5x5-3p-2f-coop-v{version}"
                options = dict(key=key, time_limit=1, lbf_action_mask="native", seed=seed)
                with self.subTest(key=key), ExitStack() as stack:
                    native = stack.enter_context(closing(REGISTRY["gymma"](**options)))
                    exact = REGISTRY["gymma"](**options, lbf_food_placement="exact")
                    stack.enter_context(closing(exact))
                    original = native.original_env.unwrapped
                    accepted = exact.original_env.unwrapped
                    with warnings.catch_warnings(record=True) as messages:
                        warnings.simplefilter("always")
                        for _ in range(2):
                            native.reset(seed=seed)
                            self.assertEqual(np.count_nonzero(original.field), 1)
                        for _ in range(10):
                            expected, state = native.reset()
                            if np.count_nonzero(original.field) == 2:
                                break
                        self.assertEqual(np.count_nonzero(original.field), 2)
                        actual, central = exact.reset()
                    notices = [w for w in messages if "placed 1 of 2 foods" in str(w.message)]
                    self.assertEqual(len(notices), 1)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(central, state)
                    np.testing.assert_array_equal(accepted.field, original.field)
                    self.assertEqual(accepted._food_spawned, original.field.sum())
                    self.assertEqual(accepted.current_step, 0)
                    self.assertEqual(exact.get_avail_actions(), native.get_avail_actions())
                    self.assertEqual(
                        checkpoint_rng.capture_environment_rng(exact, "gymma"),
                        checkpoint_rng.capture_environment_rng(native, "gymma"),
                    )
                    self.assertEqual(exact.step([0] * 3), (0.0, True, {"episode_limit": True}))
                    repeated, _ = exact.reset(seed=seed)
                    np.testing.assert_array_equal(repeated, expected)

    def test_foraging_food_placement_capacity_and_retry_limit(self) -> None:
        """Exercise impossible geometry, native shortfalls and bounded retries.

        Returns:
            None. An override making an impossible task feasible is honored.
            Exhaustion raises before a partial board can reach the policy.
        """
        for version, seed in ((2, 15), (3, 3)):
            key = f"lbforaging:Foraging-5x5-4p-3f-coop-v{version}"
            with self.subTest(key=key), closing(REGISTRY["gymma"](key=key)) as env:
                with self.assertWarnsRegex(RuntimeWarning, "of 3 foods"):
                    env.reset(seed=0)
                self.assertLess(np.count_nonzero(env.original_env.unwrapped.field), 3)
                with self.assertRaisesRegex(ValueError, "cannot place 3 foods"):
                    REGISTRY["gymma"](key=key, lbf_food_placement="exact")
                options = dict(lbf_food_placement="exact", max_num_food=2, players=3)
                with closing(REGISTRY["gymma"](key=key, **options)) as exact:
                    exact.reset(seed=0)
                    self.assertEqual(np.count_nonzero(exact.original_env.unwrapped.field), 2)
                    with mock.patch("pymarlzooplus.envs.gym_wrapper._LBF_RESET_ATTEMPTS", 1):
                        with self.assertRaisesRegex(RuntimeError, "could not place exactly 2"):
                            exact.reset(seed=seed)
                    self.assertIsNone(exact._obs)

    def test_foraging_action_masks_follow_each_player_through_cutoff(self) -> None:
        """Check command order, legal sampling and next-state masks in both versions.

        Returns:
            None. A corner, occupied food cells and simultaneous loaders have
            distinct masks. Both modes produce the same board for the same
            submitted commands, including invalid attempts that become waits.
        """
        all_actions = [[1] * 6 for _ in range(3)]
        # NONE, NORTH, SOUTH, WEST, EAST, LOAD. The second and third
        # players stand on opposite sides of the food at (1, 2).
        before = [
            [1, 0, 1, 0, 1, 0],
            [1, 1, 1, 1, 0, 1],
            [1, 1, 1, 0, 1, 1],
        ]
        after = [
            [1, 1, 1, 0, 1, 0],
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 0],
        ]
        for version in (2, 3):
            key = f"lbforaging:Foraging-2s-11x11-3p-2f-coop-v{version}"
            for mode in ("all", "native"):
                with self.subTest(version=version, mode=mode):
                    options = {} if mode == "all" else {"lbf_action_mask": mode}
                    env = REGISTRY["gymma"](key=key, time_limit=2, seed=7, **options)
                    with closing(env):
                        if mode == "native":
                            with self.assertRaisesRegex(RuntimeError, "Reset LBF"):
                                env.get_avail_actions()
                        self.assertEqual(env.get_total_actions(), 6)
                        env.reset()
                        raw = env.original_env.unwrapped
                        initial = env.get_avail_actions()
                        for index, player in enumerate(raw.players):
                            legal = {action.value for action in raw._valid_actions[player]}
                            mask = [int(i in legal) for i in range(6)]
                            expected = mask if mode == "native" else all_actions[index]
                            self.assertEqual(initial[index], expected)

                        raw.field.fill(0)
                        raw.field[1, 2] = 2
                        raw.field[8, 9] = 3
                        raw._food_spawned = 5
                        start = [(0, 0), (1, 1), (1, 3)]
                        for player, position in zip(raw.players, start):
                            player.position = position
                        raw._gen_valid_moves()
                        attempts = [5, 4, 3]
                        self.assertEqual(env.step(attempts)[:2], (0.0, False))
                        self.assertEqual(attempts, [5, 4, 3])
                        self.assertEqual([p.position for p in raw.players], start)
                        current = env.get_avail_actions()
                        self.assertEqual(current, before if mode == "native" else all_actions)
                        for _ in range(16):
                            for index, action in enumerate(env.sample_actions()):
                                self.assertEqual(current[index][action], 1)

                        reward, done, info = env.step([2, 5, 5])
                        self.assertAlmostEqual(reward, 2 / 5)
                        self.assertTrue(done and info["episode_limit"])
                        self.assertEqual(raw.players[0].position, (1, 0))
                        self.assertEqual(raw.field[1, 2], 0)
                        expected = after if mode == "native" else all_actions
                        self.assertEqual(env.get_avail_actions(), expected)
                        self.assertEqual(current, before if mode == "native" else all_actions)
                        env.reset(seed=7)
                        self.assertEqual(env.get_avail_actions(), initial)

    def test_foraging_joint_movement_preserves_distinct_player_cells(self) -> None:
        """Check blocking, free chains, swaps, rotations and simultaneous loading.

        Returns:
            None. Both simulators move only players whose targets are vacated.
            The wrapper keeps the caller's policy indices, and blocking followers
            does not prevent the players ahead of them from collecting food.
        """
        line = [(3, 1), (3, 2), (3, 3), (3, 5)]
        edge = [(2, column) for column in range(4)]
        square = [(1, 1), (1, 2), (2, 2), (2, 1)]
        wait, north, south, west, east, load = range(6)
        cases = (
            ("contest", line, [east, east, east, west], line),
            ("wall", edge, [west] * 4, edge),
            ("wait", line, [east, east, wait, wait], line),
            ("swap", line, [east, west, wait, wait], [line[1], line[0], *line[2:]]),
            ("free", edge, [east] * 4, [(2, column) for column in range(1, 5)]),
            ("cycle", square, [east, south, west, north], square[1:] + square[:1]),
            ("load", line, [east, east, load, load], line),
        )
        for version in (2, 3):
            key = f"lbforaging:Foraging-11x11-4p-3f-coop-v{version}"
            with closing(REGISTRY["gymma"](key=key, seed=7)) as environment:
                native = environment.original_env.unwrapped
                for case, start, actions, expected in cases:
                    with self.subTest(version=version, case=case):
                        environment.reset()
                        for player, position in zip(native.players, start):
                            player.position = position
                        native.field.fill(0)
                        # The two loaders straddle (3, 4). Either version permits
                        # a joint level-two pickup irrespective of the level draw.
                        native.field[(3, 4) if case == "load" else (7, 7)] = 2
                        native._food_spawned = 2
                        native._gen_valid_moves()
                        original = actions.copy()
                        reward, done, info = environment.step(actions)
                        self.assertEqual(actions, original)
                        self.assertEqual([p.position for p in native.players], expected)
                        self.assertEqual(done, case == "load")
                        self.assertFalse(info["episode_limit"])
                        self.assertAlmostEqual(reward, float(case == "load"))

    def test_foraging_v3_cooperative_food_requires_joint_loading(self) -> None:
        """Try to load the same food alone and together on native and extra layouts.

        Returns:
            None. With two players, the released cooperative level exceeds
            either player's strength. A simultaneous load succeeds with full reward.
        """
        for sight in (2, 6):
            with self.subTest(sight=sight):
                key = f"lbforaging:Foraging-{sight}s-12x12-2p-2f-coop-v3"
                with closing(REGISTRY["gymma"](key=key, seed=7)) as environment:
                    environment.reset()
                    raw = environment.original_env.unwrapped
                    level = raw.field.max()
                    raw.field.fill(0)
                    raw.field[3, 3] = level
                    raw._food_spawned = level
                    raw.players[0].position = (3, 2)
                    raw.players[1].position = (3, 4)
                    raw._gen_valid_moves()
                    for actions in ([5, 0], [0, 5]):
                        reward, done, _ = environment.step(actions)
                        self.assertFalse(done)
                        self.assertEqual(reward, 0.0)
                        self.assertEqual(raw.field[3, 3], level)
                    reward, done, info = environment.step([5, 5])
                    self.assertTrue(done)
                    self.assertFalse(info["episode_limit"])
                    self.assertAlmostEqual(reward, 1.0)
                    self.assertFalse(raw.field.any())

    def test_foraging_v3_joint_loading_counts_commands_per_food(self) -> None:
        """Distinguish a strong solo loader from two players acting together.

        Returns:
            None. V3 defaults accept a sufficiently strong player. Joint mode
            matches cooperative v2 across two simultaneous targets, preserves
            replay actions and masks, and charges each failed loader once.
        """
        for prefix in ("", "grid-"):
            key = f"lbforaging:Foraging-{prefix}4s-11x11-4p-3f-coop-v3"
            for mode in (None, "native", "joint"):
                overrides = {} if mode is None else {"lbf_v3_loading": mode}
                env = REGISTRY["gymma"](
                    key=key,
                    time_limit=2,
                    lbf_action_mask="native",
                    lbf_food_placement="exact",
                    min_player_level=1,
                    max_player_level=4,
                    max_food_level=3,
                    penalty=0.25,
                    **overrides,
                )
                with self.subTest(key=key, mode=mode), closing(env):
                    env.reset(seed=7)
                    raw = env.original_env.unwrapped
                    raw.field.fill(0)
                    raw.field[3, 3] = raw.field[7, 7] = 3
                    raw._food_spawned = 6
                    positions = ((3, 2), (3, 4), (7, 6), (7, 8))
                    for player, pos, level in zip(raw.players, positions, (4, 1, 4, 1)):
                        player.position = pos
                        player.level = level
                    raw._gen_valid_moves()
                    self.assertTrue(all(mask[5] for mask in env.get_avail_actions()))

                    # Two LOADs on different foods are two solo attempts.
                    # Both partners are adjacent and choose to wait.
                    actions = np.array([5, 0, 5, 0])
                    result = env.step(actions)
                    np.testing.assert_array_equal(actions, [5, 0, 5, 0])
                    if mode != "joint":
                        self.assertEqual(result, (1.0, True, {"episode_limit": False}))
                        self.assertFalse(raw.field.any())
                        continue

                    self.assertEqual(result, (-0.5, False, {"episode_limit": False}))
                    self.assertEqual(raw.field.sum(), 6)
                    self.assertTrue(all(mask[5] for mask in env.get_avail_actions()))
                    failed = [-0.25, 0, -0.25, 0]
                    self.assertEqual([p.reward for p in raw.players], failed)
                    self.assertEqual([p.score for p in raw.players], failed)
                    # A pair succeeds at one target as a solo loader fails
                    # at the other. The remaining food permits bootstrapping.
                    result = env.step([5, 5, 5, 0])
                    self.assertEqual(result, (0.25, True, {"episode_limit": True}))
                    self.assertEqual(raw.field[3, 3], 0)
                    self.assertEqual(raw.field[7, 7], 3)
                    self.assertAlmostEqual(raw.players[0].score, 0.4 - 0.25)
                    self.assertEqual(raw.players[2].score, -0.5)

    def test_foraging_joint_loading_retains_native_strength_and_legality(self) -> None:
        """Require strength as well as a partner after a force_coop override.

        Returns:
            None. Two weak loaders each incur a penalty. A distant LOAD
            is a wait. Three loaders can collect the last food at the cap.
        """
        env = REGISTRY["gymma"](
            key="lbforaging:Foraging-11x11-3p-2f-v3",
            force_coop=True,
            lbf_v3_loading="joint",
            time_limit=2,
            min_player_level=1,
            max_player_level=1,
            penalty=0.25,
        )
        with closing(env):
            env.reset(seed=7)
            raw = env.original_env.unwrapped
            raw.field.fill(0)
            raw.field[3, 3] = 3
            raw._food_spawned = 3
            for player, pos in zip(raw.players, ((3, 2), (3, 4), (7, 7))):
                player.position = pos
            raw._gen_valid_moves()
            self.assertEqual(env.step([5, 5, 5]), (-0.5, False, {"episode_limit": False}))
            self.assertEqual([p.reward for p in raw.players], [-0.25, -0.25, 0])
            raw.players[2].position = (2, 3)
            raw._gen_valid_moves()
            self.assertEqual(env.step([5, 5, 5]), (1.0, True, {"episode_limit": False}))
            self.assertFalse(raw.field.any())

    def test_external_gymma_budgets_keep_the_final_bootstrap_state(self) -> None:
        """Run both installed tasks to their real native budgets with no task progress.

        Returns:
            None. No-op actions finish exactly at the expected step, with zero
            reward, a timeout and the last joint observation available for learning.
        """
        cases = (
            ("rware:rware-tiny-2ag-hard-v2", 500, 1),
            ("lbforaging:Foraging-2s-12x12-2p-2f-coop-v3", 50, 0),
        )
        for key, limit, bits in cases:
            with self.subTest(key=key):
                environment = REGISTRY["gymma"](key=key, seed=7, msg_bits=bits)
                self.addCleanup(environment.close)
                environment.reset()
                for step in range(1, limit + 1):
                    reward, done, info = environment.step([0, 0])
                    self.assertEqual(reward, 0.0)
                    self.assertEqual(done, step == limit)
                    self.assertEqual(info, {"episode_limit": step == limit})
                self.assertTrue(environment.get_info()["TimeLimit.truncated"])
                expected = np.concatenate(environment.get_obs())
                self.assertTrue(np.isfinite(expected).all())
                np.testing.assert_array_equal(environment.get_state(), expected)

    def test_last_food_pickup_wins_over_the_native_foraging_limit(self) -> None:
        """Compare a real final pickup with waiting at the same native cutoff.

        Returns:
            None. Both versions stop before the outer limit. Only the transition
            leaving food on the board allows a bootstrap, even after a reset.
        """
        for version in (2, 3):
            with self.subTest(version=version):
                environment = REGISTRY["gymma"](
                    key=f"lbforaging:Foraging-2s-12x12-2p-2f-coop-v{version}",
                    seed=7,
                    time_limit=3,
                )
                self.addCleanup(environment.close)
                raw = environment.original_env.unwrapped
                raw._max_episode_steps = 1
                for load in (False, True):
                    environment.reset()
                    food_level = raw.field.max()
                    self.assertGreater(food_level, 0)
                    raw.field.fill(0)
                    raw.players[0].position = (3, 2)
                    raw.players[1].position = (3, 4)
                    raw.field[3, 3] = food_level
                    raw._food_spawned = raw.field.sum()
                    raw._gen_valid_moves()
                    reward, done, info = environment.step([5, 5] if load else [0, 0])
                    self.assertTrue(done)
                    self.assertEqual(info, {"episode_limit": not load})
                    self.assertEqual(bool(raw.field.any()), not load)
                    self.assertAlmostEqual(reward, float(load))

    def test_collection_limits_and_native_terminal_precedence(self) -> None:
        """Exercise real budgets, task completion, and the task-defined Overcooked horizon.

        Returns:
            None: Real wrappers retain usable final observations and distinguish
            native task endpoints from external interaction/inactivity budgets.
        """
        cases = (
            ("boxpushing", "BoxPushing-6x6-2a-v0", {"random_init": False}),
            ("capturetarget", "CaptureTarget-6x6-1t-2a-v0", {}),
            ("gymma", "lbforaging:Foraging-2s-12x12-2p-2f-coop-v2", {}),
            ("gymma", "lbforaging:Foraging-2s-12x12-2p-2f-coop-v3", {}),
            ("gymma", "rware:rware-tiny-2ag-hard-v1", {}),
            ("gymma", "rware:rware-tiny-2ag-hard-v2", {}),
            ("pressureplate", "pressureplate-linear-4p-v0", {}),
        )
        report: List[Dict[str, object]] = []
        for kind, key, kwargs in cases:
            with self.subTest(environment=key):
                environment = REGISTRY[kind](key=key, seed=7, time_limit=1, render=False, **kwargs)
                try:
                    environment.reset()
                    raw = environment.original_env.unwrapped
                    if kind == "capturetarget":
                        raw.agent_positions = np.asarray([[0, 0], [0, 1]])
                        raw.target_positions = np.asarray([[5, 5]])
                    elif "lbforaging" in key:
                        raw._max_episode_steps = 1
                    elif "rware" in key:
                        raw.max_steps = 1
                    _, done, info = environment.step([0] * environment.n_agents)
                    self.assertTrue(done)
                    self.assertEqual(info, {"episode_limit": True})
                    final = np.asarray(environment.get_obs())
                    self.assertEqual(final.shape[0], environment.n_agents)
                    self.assertTrue(np.isfinite(final).all())
                    report.append(
                        {
                            "environment": key,
                            "episode_limit": True,
                            "observation_shape": list(final.shape),
                        }
                    )
                    # Force only the task-completion predicate/state, retaining real
                    # stepping and flag production on the same budget boundary.
                    if kind in ("boxpushing", "capturetarget") or "lbforaging" in key:
                        environment.reset()
                        if kind == "boxpushing":
                            raw.boxes[0].ycoord = raw.ylen - 0.5
                            _, done, info = environment.step([0, 0])
                        elif kind == "capturetarget":
                            with mock.patch.object(raw, "target_captured", return_value=True):
                                _, done, info = environment.step([0, 0])
                        else:
                            raw.field.fill(0)
                            _, done, info = environment.step([0] * environment.n_agents)
                        self.assertTrue(done)
                        self.assertEqual(info, {"episode_limit": False})
                    if "rware" in key:
                        environment.reset()
                        raw.max_steps = None
                        raw.max_inactivity_steps = 1
                        environment.timelimit_env._max_episode_steps = 10
                        _, done, info = environment.step([0] * environment.n_agents)
                        self.assertTrue(done)
                        self.assertEqual(info, {"episode_limit": True})
                finally:
                    environment.close()
        # A native finite-horizon task remains terminal. Do not infer truncation
        # merely because its terminal event happens at the same numeric step cap.
        overcooked = REGISTRY["overcooked"](key="cramped_room", time_limit=2, render=False)
        try:
            overcooked.reset()
            _, done, info = overcooked.step([4, 4])
            self.assertFalse(done)
            _, done, info = overcooked.step([4, 4])
            self.assertTrue(done)
            self.assertEqual(info, {"episode_limit": False})
            self.assertTrue(np.isfinite(np.asarray(overcooked.get_obs())).all())
            report.append({"environment": "overcooked/cramped_room", "episode_limit": False})
        finally:
            overcooked.close()
        artifact_root = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if artifact_root:
            output = Path(artifact_root) / "episode-endings"
            output.mkdir(parents=True, exist_ok=True)
            (output / "simulators.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def test_particle_defaults_and_overrides_match_native_pettingzoo(self) -> None:
        """Compare observations and rewards with the installed MPE simulators.

        Returns:
            None. Identically seeded native and adapted rollouts agree through
            truncation for discrete indices and continuous tensor actions.
        """
        import torch
        from pettingzoo.mpe import simple_spread_v3, simple_tag_v3, simple_world_comm_v3

        for module, options in (
            (simple_spread_v3, {"N": 2}),
            (simple_tag_v3, {"num_adversaries": 0}),
            (simple_world_comm_v3, {}),
            (simple_world_comm_v3, {"num_food": 1, "num_forests": 1}),
            (simple_world_comm_v3, {"num_forests": 0}),
        ):
            key = module.__name__.split(".")[-1]
            for continuous in (False, True):
                settings = dict(options, continuous_actions=continuous)
                with self.subTest(key=key, settings=settings), ExitStack() as stack:
                    adapted = REGISTRY["pettingzoo"](
                        key=key,
                        time_limit=3,
                        seed=19,
                        render_mode=None,
                        kwargs=settings,
                    )
                    stack.callback(adapted.close)
                    native = module.parallel_env(**settings, max_cycles=3, render_mode=None)
                    stack.callback(native.close)
                    expected, _ = native.reset(seed=19)
                    actual, _ = adapted.reset(seed=19)
                    for turn in range(4):
                        self.assertEqual(list(actual), list(expected))
                        for name, row in expected.items():
                            np.testing.assert_array_equal(actual[name], row)
                        if turn == 3:
                            break
                        # The World Comm leader has its own action width.
                        # Sample on the adapter and replay by agent name.
                        actions = adapted.sample_actions()
                        joint = dict(zip(native.agents, actions))
                        expected, rewards, ends, limits, _ = native.step(joint)
                        tensors = [torch.as_tensor(action) for action in actions]
                        received, done, info = adapted.step(tensors)
                        self.assertEqual(received, rewards)
                        self.assertEqual(done, ends)
                        self.assertEqual(info["truncations"], limits)
                        self.assertEqual(info["TimeLimit.truncated"], turn == 2)
                        actual = adapted.get_obs()

    def test_waterworld_uses_native_defaults_and_overrides(self) -> None:
        """Compare Waterworld sensing, capture rules, obstacles and physics at equal seeds.

        Returns:
            None. Every unspecified argument comes from the installed simulator.
            Changing the number of agents alone leaves sensing and capture intact.
        """
        from pettingzoo.sisl import waterworld_v4

        from pymarlzooplus.utils.environments.env_utils import pettingzoo_make

        for options in (
            {},
            {"n_pursuers": 3},
            {"n_pursuers": 5, "n_coop": 2, "n_sensors": 20},
            {"obstacle_coord": None},
            {"n_obstacles": 2, "obstacle_coord": [(0.25, 0.25), (0.75, 0.75)]},
        ):
            with self.subTest(options=options), ExitStack() as stack:
                native = waterworld_v4.parallel_env(**options)
                stack.callback(native.close)
                adapted = pettingzoo_make("waterworld_v4", options.copy())
                stack.callback(adapted.close)
                self.assertEqual(adapted.possible_agents, native.possible_agents)
                self.assertEqual(adapted.unwrapped.env.n_coop, native.unwrapped.env.n_coop)
                self.assertEqual(adapted.unwrapped.env.n_sensors, native.unwrapped.env.n_sensors)
                expected, _ = native.reset(seed=19)
                actual, _ = adapted.reset(seed=19)
                # Obstacles outside the sensor range leave the same observation
                # even if they were misplaced. Check the physics bodies directly.
                np.testing.assert_array_equal(
                    [obj.body.position for obj in adapted.unwrapped.env.obstacles],
                    [obj.body.position for obj in native.unwrapped.env.obstacles],
                )
                actions = {agent: np.array([0.1, -0.2], dtype=np.float32) for agent in expected}
                for agent in expected:
                    np.testing.assert_array_equal(actual[agent], expected[agent])
                for _ in range(3):
                    expected, rewards, ends, limits, _ = native.step(actions)
                    actual, received, done, truncated, _ = adapted.step(actions)
                    self.assertEqual((received, done, truncated), (rewards, ends, limits))
                    for agent in expected:
                        np.testing.assert_array_equal(actual[agent], expected[agent])

    def test_foozpong_uses_native_defaults_and_overrides(self) -> None:
        """Compare real player slots, ROM modes and the first transition.

        Returns:
            None. Both the native default and explicit player counts produce
            the same controller order, observations, rewards and ending flags.
        """
        from pettingzoo.atari import foozpong_v3

        from pymarlzooplus.utils.environments.env_utils import pettingzoo_make

        for options in ({}, {"num_players": 2}, {"num_players": 4}):
            with self.subTest(options=options), ExitStack() as stack:
                native = foozpong_v3.parallel_env(**options)
                stack.callback(native.close)
                adapted = pettingzoo_make("foozpong_v3", options.copy())
                stack.callback(adapted.close)
                self.assertEqual(adapted.possible_agents, native.possible_agents)
                self.assertEqual(adapted.unwrapped.mode, native.unwrapped.mode)
                native.reset(seed=19)
                adapted.reset(seed=19)
                actions = dict.fromkeys(native.agents, 0)
                expected, rewards, ends, limits, _ = native.step(actions)
                actual, received, done, truncated, _ = adapted.step(actions)
                self.assertEqual((received, done, truncated), (rewards, ends, limits))
                for agent in expected:
                    np.testing.assert_array_equal(actual[agent], expected[agent])

    def test_invalid_particle_populations_fail_before_simulation(self) -> None:
        """Reject undefined MPE tasks before reset or a reward calculation.

        Returns:
            None. Invalid counts identify the relevant option in the factory.
        """
        for key, options, field in (
            ("simple_spread_v3", {"N": 1}, "N"),
            ("simple_spread_v3", {"N": 2.5}, "N"),
            ("simple_tag_v3", {"num_good": 0, "num_adversaries": 0}, "num_good"),
            ("simple_tag_v3", {"num_obstacles": False}, "num_obstacles"),
            ("simple_world_comm_v3", {"num_good": 0}, "num_good"),
            ("simple_world_comm_v3", {"num_food": 0}, "num_food"),
            ("simple_world_comm_v3", {"num_forests": -1}, "num_forests"),
        ):
            with self.subTest(key=key, options=options), self.assertRaisesRegex(ValueError, field):
                environment = REGISTRY["pettingzoo"](key=key, kwargs=options)
                environment.close()

    def test_butterfly_team_scores_match_one_native_copy(self) -> None:
        """Compare real parallel games with the scalar received by PyMARL.

        Returns:
            None. Identical controls and seeds preserve the native score and
            endings in Pong and across different Pistonball team sizes.
        """
        from pettingzoo.butterfly import cooperative_pong_v5, pistonball_v6

        for key, agents in (
            ("cooperative_pong_v5", 2),
            ("pistonball_v6", 4),
            ("pistonball_v6", 20),
        ):
            with self.subTest(key=key, agents=agents), ExitStack() as stack:
                pong = key == "cooperative_pong_v5"
                game = cooperative_pong_v5 if pong else pistonball_v6
                options = {} if pong else {"n_pistons": agents, "continuous": False}
                native = game.parallel_env(render_mode="rgb_array", max_cycles=8, **options)
                stack.callback(native.close)
                wrapped = REGISTRY["pettingzoo"](
                    key=key,
                    time_limit=8,
                    trainable_cnn=True,
                    kwargs=options,
                )
                stack.callback(wrapped.close)
                native.reset(seed=123)
                wrapped.reset(seed=123)
                self.assertEqual(wrapped.n_agents, agents)
                action = 0 if pong else 1
                for _ in range(8):
                    commands = dict.fromkeys(native.agents, action)
                    _, raw, ends, limits, _ = native.step(commands)
                    self.assertEqual(len(raw), agents)
                    self.assertEqual(len(set(raw.values())), 1)
                    score, done, info = wrapped.step([action] * agents)
                    self.assertAlmostEqual(score, next(iter(raw.values())))
                    finished = any(ends.values())
                    self.assertEqual(done, finished or any(limits.values()))
                    self.assertEqual(info, {"episode_limit": done and not finished})
                    if done:
                        break
                self.assertTrue(done)

    def test_real_atari_truncations_retain_final_raw_image_inputs(self) -> None:
        """Exercise the actual ROM and image encoder path at the last collection step.

        Returns:
            None: Full/partial raw image policies receive finite, nonempty final
            images in their ordinary shape, together with a bootstrap-preserving flag.
        """
        for key, budget in (("entombed_cooperative_v3", 8), ("space_invaders_v2", 4)):
            for partial in (False, True):
                with self.subTest(game=key, partial=partial):
                    environment = REGISTRY["pettingzoo"](
                        key=key,
                        time_limit=budget,
                        seed=7,
                        partial_observation=partial,
                        trainable_cnn=True,
                        image_encoder_use_cuda=False,
                        centralized_image_encoding=False,
                    )
                    try:
                        initial, _ = environment.reset()
                        shape = np.asarray(initial).shape
                        for _ in range(environment.episode_limit):
                            _, done, info = environment.step([0, 0])
                            if done:
                                break
                        self.assertTrue(done)
                        self.assertEqual(info, {"episode_limit": True})
                        final = np.asarray(environment.get_obs())
                        self.assertEqual(final.shape, shape)
                        self.assertTrue(np.isfinite(final).all())
                        self.assertGreater(float(np.ptp(final)), 0.0)
                    finally:
                        environment.close()


if __name__ == "__main__":
    unittest.main()
