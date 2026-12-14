from __future__ import annotations

import unittest
from typing import List, Tuple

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
    """Exercise owned random streams through the real simulator and PyMARL wrapper."""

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
            grid_dim: Existing square task layout to construct.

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
