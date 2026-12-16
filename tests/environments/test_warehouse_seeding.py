from __future__ import annotations

import unittest
from typing import List, Tuple

import numpy as np

from pymarlzooplus.envs.gym_wrapper import _GymmaWrapper
from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import (
    Action,
    Direction,
    ObserationType,
    RewardType,
    Warehouse,
)


WarehouseState = Tuple[Tuple[Tuple[int, int, int], ...], Tuple[int, ...]]


def warehouse_state(environment: Warehouse) -> WarehouseState:
    """Capture robot poses and ordered requests, including those outside local observations.

    Args:
        environment: Real warehouse whose most recent reset has created robots and shelves.

    Returns:
        WarehouseState: Robot coordinates/headings in agent order and requested shelf IDs.
    """
    return (
        tuple((int(a.x), int(a.y), int(a.dir.value)) for a in environment.agents),
        tuple(int(shelf.id) for shelf in environment.request_queue),
    )


def prepare_delivery(environment: Warehouse) -> int:
    """Place a requested shelf and its carrier one real forward step before a goal.

    Args:
        environment: Freshly reset one-agent warehouse using the global reward rule.

    Returns:
        int: Requested shelf ID that the next forward action should deliver. Only
            geometry and carrying state are arranged; the simulator selects the replacement.
    """
    shelf = environment.request_queue[0]
    agent = environment.agents[0]
    goal_x, goal_y = environment.goals[0]
    agent.x = shelf.x = goal_x
    agent.y = shelf.y = goal_y - 1
    agent.dir = Direction.DOWN
    agent.carrying_shelf = shelf
    environment._recalc_grid()
    return int(shelf.id)


class TestWarehouseSeeding(unittest.TestCase):
    """Check owned RNG behavior in real Warehouse v1 resets, deliveries, and wrapper rollouts."""

    def setUp(self) -> None:
        """Keep deliberate global NumPy interference local to each regression.

        Returns:
            None: Registers restoration of the complete legacy NumPy RNG state.
        """
        self.addCleanup(np.random.set_state, np.random.get_state())

    def make_environment(
        self,
        n_agents: int = 2,
        observation_type: ObserationType = ObserationType.FLATTENED,
    ) -> Warehouse:
        """Construct the real simulator with sufficient shelves and no rendering.

        Args:
            n_agents: Number of robots, using one for controlled delivery regressions.
            observation_type: Native flattened, dictionary, image, or image-dictionary mode.

        Returns:
            Warehouse: Owned environment, closed even if an assertion fails.
        """
        environment = Warehouse(
            shelf_columns=3,
            column_height=8,
            shelf_rows=3,
            n_agents=n_agents,
            msg_bits=0,
            sensor_range=1,
            request_queue_size=5,
            max_inactivity_steps=None,
            max_steps=None,
            reward_type=RewardType.GLOBAL,
            observation_type=observation_type,
        )
        self.addCleanup(environment.close)
        return environment

    def make_wrapper(self, seed: int) -> _GymmaWrapper:
        """Construct a registered Warehouse v1 task through the production PyMARL adapter.

        Args:
            seed: Seed forwarded by the wrapper before its first reset.

        Returns:
            _GymmaWrapper: Owned two-agent task with a short time limit and no rendering.
        """
        environment = _GymmaWrapper(
            key="rware:rware-tiny-2ag-hard-v1", seed=seed, time_limit=10, render=False
        )
        self.addCleanup(environment.close)
        return environment

    def test_explicit_reset_replays_poses_requests_and_observations(self) -> None:
        """Replay a seed after steps and unrelated draws in every native observation mode.

        Returns:
            None: Positions, headings, request order, and all observation contents match.
        """
        for mode in ObserationType:
            with self.subTest(mode=mode):
                environment = self.make_environment(observation_type=mode)
                np.random.seed(101)
                observations, info = environment.reset(seed=7)
                expected = warehouse_state(environment)
                environment.step([Action.LEFT.value] * environment.n_agents)
                np.random.seed(202)
                np.random.random(100)
                repeated, repeated_info = environment.reset(seed=7)
                self.assertEqual(warehouse_state(environment), expected)
                np.testing.assert_equal(repeated, observations)
                self.assertEqual(info, {})
                self.assertEqual(repeated_info, {})

    def test_legacy_seed_and_interleaved_resets_share_the_owned_stream(self) -> None:
        """Match legacy seeding to explicit reset and continue independently of other envs.

        Returns:
            None: seed(None) preserves the stream, reset(None) advances it, and reseeding
                replays the original state without depending on global NumPy calls.
        """
        first, second, unrelated = (self.make_environment() for _ in range(3))
        first.seed(19)
        initial, _ = first.reset()
        np.random.seed(123)
        other_initial, _ = second.reset(seed=19)
        expected = warehouse_state(first)
        self.assertEqual(warehouse_state(second), expected)
        np.testing.assert_equal(initial, other_initial)
        layouts: List[WarehouseState] = []
        for episode in range(6):
            first.seed(None)
            first_observations, _ = first.reset(seed=None)
            np.random.seed(100 + episode)
            np.random.random(100)
            unrelated.reset(seed=episode)
            second_observations, _ = second.reset()
            self.assertEqual(warehouse_state(first), warehouse_state(second))
            np.testing.assert_equal(first_observations, second_observations)
            layouts.append(warehouse_state(first))
        self.assertGreater(len(set(layouts)), 1)
        first.seed(19)
        first.reset()
        self.assertEqual(warehouse_state(first), expected)

    def test_environment_seed_changes_layout_with_global_state_fixed(self) -> None:
        """Make the simulator seed determine sampling even when external randomness repeats.

        Returns:
            None: Different environment seeds produce different full initial states.
        """
        environment = self.make_environment()
        layouts = set()
        for seed in range(8):
            np.random.seed(101)
            environment.reset(seed=seed)
            layouts.add(warehouse_state(environment))
        self.assertGreater(len(layouts), 1)

    def test_environment_does_not_consume_global_numpy_randomness(self) -> None:
        """Keep construction, unseeded/seeded resets, legacy seeding, and delivery isolated.

        Returns:
            None: Every part of the legacy global NumPy RNG state remains unchanged.
        """
        np.random.seed(91)
        before = np.random.get_state()
        environment = self.make_environment(n_agents=1)
        environment.reset()
        environment.reset(seed=7)
        environment.seed(13)
        environment.seed(None)
        environment.reset()
        prepare_delivery(environment)
        _, rewards, _, _, _ = environment.step([Action.FORWARD.value])
        self.assertEqual(rewards, [1.0])
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_delivery_requests_and_following_resets_replay_independently(self) -> None:
        """Isolate request replacement with identical pre-delivery states and different globals.

        Returns:
            None: Real deliveries reward the carrier and replace exactly the delivered
                request. Paired replacements and subsequent unseeded resets remain identical.
        """
        first, second, unrelated = (self.make_environment(n_agents=1) for _ in range(3))
        for seed in (0, 7, 37, 999):
            with self.subTest(seed=seed):
                # Align even the broken baseline's initial state to isolate the step-time draw.
                np.random.seed(17)
                first.reset(seed=seed)
                np.random.seed(17)
                second.reset(seed=seed)
                self.assertEqual(warehouse_state(first), warehouse_state(second))
                before_requests = warehouse_state(first)[1]
                delivered = prepare_delivery(first)
                self.assertEqual(prepare_delivery(second), delivered)
                np.random.seed(101)
                first_obs, first_rewards, first_done, first_truncated, _ = first.step(
                    [Action.FORWARD.value]
                )
                unrelated.reset(seed=seed)
                prepare_delivery(unrelated)
                unrelated.step([Action.FORWARD.value])
                np.random.seed(202)
                second_obs, second_rewards, second_done, second_truncated, _ = second.step(
                    [Action.FORWARD.value]
                )
                self.assertEqual(warehouse_state(first), warehouse_state(second))
                np.testing.assert_equal(first_obs, second_obs)
                self.assertEqual(first_rewards, [1.0])
                self.assertEqual(second_rewards, first_rewards)
                self.assertEqual(first_done, [False])
                self.assertEqual(second_done, first_done)
                self.assertEqual(first_truncated, [False])
                self.assertEqual(second_truncated, first_truncated)
                requests = warehouse_state(first)[1]
                self.assertNotIn(delivered, requests)
                self.assertEqual(len(set(requests)), first.request_queue_size)
                self.assertEqual(set(before_requests) - set(requests), {delivered})
                self.assertEqual(len(set(requests) - set(before_requests)), 1)
                first.reset()
                np.random.random(100)
                second.reset()
                self.assertEqual(warehouse_state(first), warehouse_state(second))

    def test_every_single_agent_hard_task_can_deliver_its_first_request(self) -> None:
        """Drive a requested shelf into a goal and check replenishment in each map size."""
        for size in ("tiny", "small", "medium", "large"):
            wrapper = _GymmaWrapper(key=f"rware:rware-{size}-1ag-hard-v1", seed=17)
            self.addCleanup(wrapper.close)
            wrapper.reset()
            native = wrapper.original_env.unwrapped
            self.assertEqual(len(native.request_queue), 1)
            delivered = prepare_delivery(native)
            _, rewards, _, _, _ = native.step([Action.FORWARD.value])
            self.assertEqual(rewards, [1.0])
            self.assertEqual(len(native.request_queue), 1)
            self.assertNotEqual(native.request_queue[0].id, delivered)


    def test_initial_positions_and_requests_remain_unique_and_valid(self) -> None:
        """Preserve sampling without replacement while selecting robots, headings, and shelves.

        Returns:
            None: Robots occupy distinct in-bounds cells and requests refer to distinct shelves.
        """
        environment = self.make_environment(n_agents=6)
        for seed in range(100):
            with self.subTest(seed=seed):
                environment.reset(seed=seed)
                locations = {(agent.x, agent.y) for agent in environment.agents}
                self.assertEqual(len(locations), environment.n_agents)
                for agent in environment.agents:
                    self.assertTrue(0 <= agent.x < environment.grid_size[1])
                    self.assertTrue(0 <= agent.y < environment.grid_size[0])
                    self.assertIn(agent.dir, tuple(Direction))
                requests = environment.request_queue
                self.assertEqual(
                    len({shelf.id for shelf in requests}), environment.request_queue_size
                )
                self.assertTrue(all(shelf in environment.shelfs for shelf in requests))

    def test_wrapper_seed_controls_complete_rollouts(self) -> None:
        """Replay registered task rollouts with constructor seeds, reset seeds, and global draws.

        Returns:
            None: Real actions preserve matching poses, requests, observations, states,
                rewards, and collection-limit flags until both episodes truncate.
        """
        first, second = self.make_wrapper(53), self.make_wrapper(53)
        for episode, seed in enumerate((None, 7, None, 121)):
            first_obs, first_state = first.reset(seed=seed)
            np.random.seed(200 + episode)
            np.random.random(100)
            second_obs, second_state = second.reset(seed=seed)
            np.testing.assert_equal(first_obs, second_obs)
            np.testing.assert_array_equal(first_state, second_state)
            for step in range(first.episode_limit):
                actions = [step % len(Action), (step + 1) % len(Action)]
                first_transition = first.step(actions)
                np.random.random(17)
                second_transition = second.step(actions)
                self.assertEqual(first_transition, second_transition)
                self.assertEqual(
                    warehouse_state(first.original_env.unwrapped),
                    warehouse_state(second.original_env.unwrapped),
                )
                np.testing.assert_equal(first.get_obs(), second.get_obs())
                np.testing.assert_array_equal(first.get_state(), second.get_state())
                self.assertEqual(first_transition[1], step + 1 == first.episode_limit)
            self.assertEqual(first_transition[2], {"episode_limit": True})


if __name__ == "__main__":
    unittest.main()
