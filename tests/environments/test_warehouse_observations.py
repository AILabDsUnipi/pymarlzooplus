from __future__ import annotations

import unittest
from itertools import product
from typing import Any, Dict, Sequence
from unittest import mock

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils.passive_env_checker import check_observation_space

from pymarlzooplus.envs.gym_wrapper import _GymmaWrapper
from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import (
    Action,
    ObserationType,
    Warehouse,
)


class TestWarehouseObservations(unittest.TestCase):
    """Exercise real Warehouse spaces, messages, and PyMARL observations without rendering.

    Environments belong to each test and are closed through unittest cleanup even
    when an assertion fails. Registered tasks retain Gymnasium's passive checker.
    """

    def assert_dictionary_messages(
        self, environment: Warehouse, observations: Sequence[Dict[str, Any]]
    ) -> None:
        """Check message values at occupied and vacant cells against the advertised spaces.

        Args:
            environment: Reset native Warehouse with the default integer coordinates.
            observations: Agent-ordered dictionaries containing self data and sensor tuples.

        Returns:
            None: Asserts exact communication bits, zero-width encoding, and space membership.
        """
        self.assertTrue(environment.observation_space.contains(observations))
        count = (2 * environment.sensor_range + 1) ** 2
        width = sum(environment.grid_size) + 7 + count * (7 + environment.msg_bits)
        occupied = vacant = 0
        for agent, observation, space in zip(
            environment.agents, observations, environment.observation_space.spaces
        ):
            self.assertEqual(spaces.flatdim(space), width)
            flat = spaces.flatten(space, observation)
            self.assertEqual(flat.shape, (width,))
            self.assertTrue(space.contains(spaces.unflatten(space, flat)))
            for index, (sensor, sensor_space) in enumerate(
                zip(observation["sensors"], space["sensors"].spaces)
            ):
                offset_y, offset_x = divmod(index, 2 * environment.sensor_range + 1)
                x = agent.x + offset_x - environment.sensor_range
                y = agent.y + offset_y - environment.sensor_range
                neighbour = next(
                    (other for other in environment.agents if (other.x, other.y) == (x, y)),
                    None,
                )
                expected = (
                    np.zeros(environment.msg_bits, dtype=np.int8)
                    if neighbour is None
                    else neighbour.message
                )
                np.testing.assert_array_equal(sensor["local_message"], expected)
                message_space = sensor_space["local_message"]
                self.assertEqual(message_space.shape, (environment.msg_bits,))
                self.assertEqual(spaces.flatdim(message_space), environment.msg_bits)
                self.assertTrue(message_space.contains(message_space.sample()))
                if environment.msg_bits == 0:
                    self.assertIsInstance(message_space, spaces.Box)
                    self.assertIsInstance(sensor["local_message"], np.ndarray)
                    self.assertEqual(sensor["local_message"].dtype, np.dtype(np.int8))
                else:
                    self.assertIsInstance(message_space, spaces.MultiBinary)
                occupied += int(neighbour is not None)
                vacant += int(neighbour is None)
        self.assertGreater(occupied, 0)
        self.assertGreater(vacant, 0)

    def test_registered_spaces_reset_step_and_reset_with_and_without_messages(self) -> None:
        """Construct checked tasks in both vector modes and exchange actual binary messages.

        Returns:
            None: Reset and step values belong to their spaces, empty channels add no
                features, positive bits reach neighbouring robots, and budgets truncate.
        """
        for mode in (ObserationType.DICT, ObserationType.FLATTENED):
            for bits in (0, 1, 3):
                for radius in (1, 2):
                    with self.subTest(mode=mode.name, bits=bits, radius=radius):
                        environment = gym.make(
                            "rware-tiny-2ag-hard-v1",
                            observation_type=mode,
                            msg_bits=bits,
                            sensor_range=radius,
                            max_steps=2,
                        )
                        self.addCleanup(environment.close)
                        native = environment.unwrapped
                        check_observation_space(environment.observation_space)
                        observations, info = environment.reset(seed=7)
                        self.assertEqual(info, {})
                        self.assertTrue(environment.observation_space.contains(observations))
                        if mode == ObserationType.DICT:
                            self.assert_dictionary_messages(native, observations)

                        # Neighbours hear both nontrivial messages; other sensor cells are vacant.
                        for index, agent in enumerate(native.agents):
                            agent.x, agent.y = index + 1, 1
                        native._recalc_grid()
                        for step in (1, 2):
                            messages = [
                                [(index + bit + step) % 2 for bit in range(bits)]
                                for index in range(native.n_agents)
                            ]
                            actions = (
                                [[Action.RIGHT.value] + message for message in messages]
                                if bits
                                else [Action.RIGHT.value] * native.n_agents
                            )
                            self.assertTrue(environment.action_space.contains(actions))
                            observations, rewards, terminated, truncated, info = environment.step(
                                actions
                            )
                            self.assertEqual(rewards, [0.0] * native.n_agents)
                            self.assertEqual(terminated, [False] * native.n_agents)
                            self.assertEqual(truncated, [step == 2] * native.n_agents)
                            self.assertEqual(info, {})
                            self.assertTrue(environment.observation_space.contains(observations))
                            if mode == ObserationType.DICT:
                                self.assert_dictionary_messages(native, observations)
                            for agent, message in zip(native.agents, messages):
                                np.testing.assert_array_equal(agent.message, message)
                        observations, _ = environment.reset(seed=19)
                        self.assertTrue(environment.observation_space.contains(observations))
                        if mode == ObserationType.DICT:
                            self.assert_dictionary_messages(native, observations)

    def test_gymma_decodes_each_command_and_message_exactly_once(self) -> None:
        """Check both ends of the policy index range against the native Cartesian product.

        Returns:
            None. Every slot selects its own legal action, invalid slots never reach
            the simulator, and the original policy indices remain intact for replay.
        """
        for bits in (0, 1, 2, 3):
            with self.subTest(bits=bits):
                environment = _GymmaWrapper(
                    "rware:rware-tiny-2ag-hard-v1",
                    time_limit=50,
                    seed=7,
                    msg_bits=bits,
                )
                self.addCleanup(environment.close)
                environment.reset()
                native = environment.original_env.unwrapped
                pairs = list(product(range(5), *([range(2)] * bits)))
                width = len(pairs)
                self.assertEqual(environment.get_env_info()["n_actions"], width)
                self.assertEqual(environment.get_avail_actions(), [[1] * width] * 2)
                with mock.patch.object(native, "step", wraps=native.step) as step:
                    for invalid in (-1, width):
                        with self.assertRaises(ValueError):
                            environment.step([0, invalid])
                    step.assert_not_called()
                    for index, pair in enumerate(pairs):
                        indices = np.array([[index], [width - 1 - index]], dtype=np.int64)
                        original = indices.copy()
                        environment.step(indices)
                        np.testing.assert_array_equal(indices, original)
                        delivered = step.call_args.args[0]
                        self.assertTrue(native.action_space.contains(tuple(delivered)))
                        expected = [pair, pairs[-1 - index]]
                        if not bits:
                            expected = [row[0] for row in expected]
                        np.testing.assert_array_equal(delivered, expected)
                    self.assertEqual(step.call_count, width)

    def test_gymma_dictionary_messages_and_reset(self) -> None:
        """Exercise the structured sensor path through the policy action adapter.

        Returns:
            None. Adjacent robots see the selected messages and reset clears them.
        """
        environment = _GymmaWrapper(
            "rware:rware-tiny-2ag-hard-v1",
            msg_bits=2,
            observation_type=ObserationType.DICT,
        )
        self.addCleanup(environment.close)
        environment.reset()
        native = environment.original_env.unwrapped
        for index, agent in enumerate(native.agents):
            agent.x, agent.y = index + 1, 1
        native._recalc_grid()
        environment.step([13, 14])
        np.testing.assert_array_equal([a.message for a in native.agents], [[0, 1], [1, 0]])
        self.assert_wrapper_observations(environment)
        environment.reset()
        np.testing.assert_array_equal([a.message for a in native.agents], [[0, 0], [0, 0]])
        self.assert_wrapper_observations(environment)

    def test_image_dictionary_carrying_category_tracks_pickup_and_drop(self) -> None:
        """Compare v1 image features with the declared binary carrying category.

        Returns:
            None. Empty and loaded states use opposite one-hot vectors in
            native and Gymma observations without shifting heading or highway.
        """
        env = _GymmaWrapper(
            "rware:rware-small-2ag-v1",
            observation_type=ObserationType.IMAGE_DICT,
            seed=7,
        )
        self.addCleanup(env.close)
        env.reset()
        raw = env.original_env.unwrapped
        robot, other = raw.agents
        robot.x, robot.y = 1, 1
        other.x, other.y = 0, 0
        raw._recalc_grid()
        category = spaces.MultiDiscrete([2])
        for action, loaded in ((Action.NOOP, 0), (Action.TOGGLE_LOAD, 1), (Action.TOGGLE_LOAD, 0)):
            env.step([action.value, Action.NOOP.value])
            self.assertEqual(int(robot.carrying_shelf is not None), loaded)
            features = raw._make_obs(robot)["features"]
            expected = np.concatenate(
                (np.eye(4)[robot.dir.value], [0], spaces.flatten(category, [loaded])),
            )
            np.testing.assert_array_equal(features, expected)
            np.testing.assert_array_equal(env.get_obs_agent(0)[:7], expected)

    def test_image_modes_cannot_silently_hide_messages(self) -> None:
        """Reject direct overrides of the default vector observation mode.

        Returns:
            None. Both image formats fail at construction because they omit the channel.
        """
        for mode in (ObserationType.IMAGE, ObserationType.IMAGE_DICT):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "msg_bits"):
                _GymmaWrapper(
                    "rware:rware-tiny-2ag-hard-v1",
                    msg_bits=1,
                    observation_type=mode,
                )

    def test_empty_messages_match_their_dtype_even_without_gym_wrappers(self) -> None:
        """Catch invalid empty lists and float64 robot messages independently of gym.make.

        Returns:
            None: Occupied and vacant sensors both expose empty int8 arrays on native reset.
        """
        environment = Warehouse(
            **dict(
                gym.spec("rware-tiny-2ag-hard-v1").kwargs,
                observation_type=ObserationType.DICT,
            )
        )
        self.addCleanup(environment.close)
        observations, _ = environment.reset(seed=7)
        for observation in observations:
            for sensor in observation["sensors"]:
                self.assertIsInstance(sensor["local_message"], np.ndarray)
                self.assertEqual(sensor["local_message"].shape, (0,))
                self.assertEqual(sensor["local_message"].dtype, np.dtype(np.int8))
        self.assert_dictionary_messages(environment, observations)

    def assert_wrapper_observations(self, environment: _GymmaWrapper) -> None:
        """Compare cached PyMARL vectors and state with the actual native dictionary values.

        Args:
            environment: Reset or stepped wrapper with native dictionary observations.

        Returns:
            None: Float32 vectors retain every structured feature and agree with agent
                accessors, advertised widths, and the concatenated centralized state.
        """
        native = environment.original_env.unwrapped
        observations = tuple(native._make_obs(agent) for agent in native.agents)
        self.assert_dictionary_messages(native, observations)
        expected = tuple(
            spaces.flatten(space, observation).astype(np.float32)
            for space, observation in zip(native.observation_space.spaces, observations)
        )
        np.testing.assert_array_equal(environment.get_obs(), expected)
        np.testing.assert_array_equal(environment.get_state(), np.concatenate(expected))
        self.assertEqual(environment.get_obs_size(), expected[0].size)
        self.assertEqual(environment.get_state_size(), sum(value.size for value in expected))
        for index, value in enumerate(expected):
            actual = environment.get_obs_agent(index)
            self.assertEqual(actual.dtype, np.dtype(np.float32))
            np.testing.assert_array_equal(actual, value)

    def test_dictionary_wrapper_values_and_native_or_external_truncation(self) -> None:
        """Pass checked dictionary tasks through production Gymma reset, step, and reset.

        Returns:
            None: Both native and wrapper limits preserve final observations and report
                truncation, including larger sensor ranges and different agent counts.
        """
        for key in ("rware-tiny-2ag-hard-v1", "rware-small-3ag-easy-v1"):
            for radius in (1, 2):
                for native_limit in (2, 500):
                    with self.subTest(key=key, radius=radius, native_limit=native_limit):
                        environment = _GymmaWrapper(
                            "rware:" + key,
                            time_limit=3,
                            seed=7,
                            render=False,
                            observation_type=ObserationType.DICT,
                            sensor_range=radius,
                            max_steps=native_limit,
                        )
                        self.addCleanup(environment.close)
                        observations, state = environment.reset()
                        self.assert_wrapper_observations(environment)
                        np.testing.assert_array_equal(observations, environment.get_obs())
                        np.testing.assert_array_equal(state, environment.get_state())
                        length = min(native_limit, environment.episode_limit)
                        for step in range(1, length + 1):
                            reward, done, info = environment.step(
                                [Action.RIGHT.value] * environment.n_agents
                            )
                            self.assertEqual(reward, 0.0)
                            self.assertEqual(done, step == length)
                            self.assertEqual(info, {"episode_limit": step == length})
                            self.assert_wrapper_observations(environment)
                        environment.reset(seed=19)
                        self.assert_wrapper_observations(environment)


if __name__ == "__main__":
    unittest.main()
