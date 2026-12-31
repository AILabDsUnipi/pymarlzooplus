from __future__ import annotations

import copy
import types
import unittest
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from tests.helpers.import_helpers import isolated_project_imports


ROOT = Path(__file__).resolve().parents[2]
packages: Dict[str, types.ModuleType] = {}
# Import the complete simulator core without Gym registration or rendering dependencies.
for name in (
    "pymarlzooplus",
    "pymarlzooplus.envs",
    "pymarlzooplus.envs.multiagent_particle_envs",
    "pymarlzooplus.envs.multiagent_particle_envs.mpe",
):
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
    packages[name] = package
with isolated_project_imports(packages):
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, World


def make_world(
    seed: int = 17,
    movement: Optional[float] = 0.1,
    communication: Optional[float] = 0.2,
    dim_c: int = 3,
) -> World:
    """Build a real two-agent world with deterministic initial states and controls.

    Args:
        seed: Seed for the world's owned random stream.
        movement: Standard deviation of physical-control noise; None disables it.
        communication: Standard deviation of communication noise; None disables it.
        dim_c: Number of communication channels, including zero for an empty channel.

    Returns:
        World: A non-rendered world with collisions disabled to isolate action noise.
            Positions are spaced apart, velocities start at zero, and controls are nonzero.
    """
    world = World()
    world.seed(seed)
    world.dim_c = dim_c
    for index in range(2):
        agent = Agent()
        agent.collide = False
        agent.u_noise = movement
        agent.c_noise = communication
        agent.state.p_pos = np.array([2.0 * index, 0.0])
        agent.state.p_vel = np.zeros(world.dim_p)
        agent.state.c = np.zeros(dim_c)
        agent.action.u = np.array([0.25, -0.5]) * (index + 1)
        agent.action.c = np.linspace(-0.2, 0.3, dim_c) * (index + 1)
        world.agents.append(agent)
    return world


def world_state(world: World) -> np.ndarray:
    """Copy physical and communication outputs for exact trajectory comparisons.

    Args:
        world: Initialized particle world after any number of steps.

    Returns:
        np.ndarray: Float64 array shaped (agents, 2 * dim_p + dim_c), containing each
            agent's position, velocity, and communication in that order.
    """
    return np.stack(
        [
            np.concatenate((agent.state.p_pos, agent.state.p_vel, agent.state.c))
            for agent in world.agents
        ],
    )


class TestMpeSeeding(unittest.TestCase):
    """Exercise owned Gaussian noise through complete production world steps.

    Fixtures own only in-memory worlds; no simulator windows or experiment observers
    are started. Each test restores the global NumPy stream after deliberate interference.
    """

    def setUp(self) -> None:
        """Restore global NumPy state even when a reproducibility assertion fails.

        Returns:
            None: Registers cleanup before any test changes the process-wide generator.
        """
        self.addCleanup(np.random.set_state, np.random.get_state())

    def test_coincident_particles_allow_a_finite_step_and_separation(self) -> None:
        """Check contact at a shared center and immediately after moving apart.

        Returns:
            None. Coincidence adds no directional bias. Once the centers
            separate, the usual soft-contact force acts on each movable body.
        """
        world = make_world(movement=None, communication=None)
        first, second = world.agents
        for agent in world.agents:
            agent.collide = True
            agent.state.p_pos.fill(0.0)
            agent.action.u.fill(0.0)

        with np.errstate(divide="raise", invalid="raise"):
            world.step()
            np.testing.assert_array_equal(first.state.p_pos, [0.0, 0.0])
            np.testing.assert_array_equal(second.state.p_pos, [0.0, 0.0])
            second.movable = False
            force, fixed = world.get_collision_force(first, second)
            np.testing.assert_array_equal(force, [0.0, 0.0])
            self.assertIsNone(fixed)
            first.action.u[0] = 1.0
            world.step()
            self.assertTrue(np.isfinite(world_state(world)).all())
            self.assertAlmostEqual(first.state.p_pos[0], world.dt**2)

        # A tiny nonzero separation still has a well-defined contact normal.
        second.movable = True
        first.state.p_pos[0] = 1e-12
        left, right = world.get_collision_force(first, second)
        overlap = first.size + second.size - first.state.p_pos[0]
        penetration = world.contact_margin * np.logaddexp(0.0, overlap / world.contact_margin)
        expected = world.contact_force * penetration
        np.testing.assert_allclose(left, [expected, 0.0])
        np.testing.assert_array_equal(right, -left)

    def test_rollouts_ignore_global_draws_and_interleaved_worlds(self) -> None:
        """Match every state with each noise source, channel width, and noisy neighbor.

        Returns:
            None: Equal world seeds and controls produce identical finite trajectories
            despite different global seeds, extra global draws, and other world steps.
        """
        for movement, communication in ((0.1, None), (None, 0.2), (0.1, 0.2)):
            for dim_c in (0, 1, 3):
                with self.subTest(movement=movement, communication=communication, dim_c=dim_c):
                    first = make_world(17, movement, communication, dim_c)
                    second = make_world(17, movement, communication, dim_c)
                    neighbor = make_world(seed=91)
                    for step in range(12):
                        np.random.seed(101 + step)
                        first.step()
                        np.random.seed(202 + step)
                        np.random.normal(size=31)
                        neighbor.step()
                        second.step()
                        np.testing.assert_array_equal(world_state(first), world_state(second))
                        self.assertTrue(np.isfinite(world_state(first)).all())

    def test_different_world_seeds_change_each_noise_source(self) -> None:
        """Require both noise streams to depend on the world seed, including seed bounds.

        Returns:
            None: Distinct world seeds yield distinct first-step states even when the
            process-wide generator is reset to the same seed before each world step.
        """
        for movement, communication in ((0.1, None), (None, 0.2), (0.1, 0.2)):
            with self.subTest(movement=movement, communication=communication):
                states = []
                for seed in (0, 17, 23, 2**32 - 1):
                    world = make_world(seed, movement, communication)
                    np.random.seed(101)
                    world.step()
                    states.append(world_state(world))
                for index, state in enumerate(states):
                    for other in states[index + 1:]:
                        self.assertFalse(np.array_equal(state, other))

    def test_reseeding_replays_noise_after_physical_reset(self) -> None:
        """Restart the same world's noise stream after restoring its initial agent states.

        Returns:
            None: Repeated explicit seeds reproduce complete trajectories after intervening
            steps. Another seed changes the trajectory without changing initial conditions.
        """
        for movement, communication in ((0.1, None), (None, 0.2), (0.1, 0.2)):
            with self.subTest(movement=movement, communication=communication):
                world = make_world(17, movement, communication)
                initial_agents = copy.deepcopy(world.agents)
                trajectories = []
                for episode, seed in enumerate((17, 23, 17)):
                    world.agents = copy.deepcopy(initial_agents)
                    world.seed(seed)
                    np.random.seed(101 + episode)
                    states = []
                    for _ in range(8):
                        world.step()
                        states.append(world_state(world))
                    trajectories.append(np.stack(states))
                np.testing.assert_array_equal(trajectories[0], trajectories[2])
                self.assertFalse(np.array_equal(trajectories[0], trajectories[1]))

    def test_physical_reset_without_reseeding_continues_noise(self) -> None:
        """Keep the world stream advancing when scenario state is reset between episodes.

        Returns:
            None: Paired worlds remain equal across resets, while the next episode's noise
            differs from the first. Resetting agent state alone must not rewind the generator.
        """
        first = make_world()
        second = make_world()
        initial_agents = copy.deepcopy(first.agents)
        episodes = []
        for _ in range(3):
            first.agents = copy.deepcopy(initial_agents)
            second.agents = copy.deepcopy(initial_agents)
            states = []
            for _ in range(8):
                first.step()
                np.random.random(19)
                second.step()
                np.testing.assert_array_equal(world_state(first), world_state(second))
                states.append(world_state(first))
            episodes.append(np.stack(states))
        self.assertFalse(np.array_equal(episodes[0], episodes[1]))
        self.assertFalse(np.array_equal(episodes[1], episodes[2]))

    def test_world_lifecycle_does_not_consume_global_numpy_state(self) -> None:
        """Keep construction, explicit seeding, and noisy steps local to the world RNG.

        Returns:
            None: The next process-wide normal draws match an untouched private reference,
            including NumPy's cached Gaussian sample.
        """
        for movement, communication in ((0.1, None), (None, 0.2), (0.1, 0.2), (0, 0)):
            with self.subTest(movement=movement, communication=communication):
                np.random.seed(101)
                np.random.normal()
                reference = np.random.RandomState()
                reference.set_state(np.random.get_state())
                world = make_world(17, movement, communication)
                for _ in range(5):
                    world.step()
                world.seed(23)
                world.step()
                np.testing.assert_array_equal(
                    np.random.normal(size=21),
                    reference.normal(size=21),
                )

    def test_noise_scale_shape_and_action_ownership(self) -> None:
        """Retain Gaussian noise scaling and action shapes without mutating chosen controls.

        Returns:
            None: Doubling either noise scale doubles its physical/communication contribution
            across multiple steps; action arrays, output dimensions, and float64 dtype persist.
        """
        for movement, communication in ((0.1, 0.0), (0.0, 0.2), (0.1, 0.2)):
            for dim_c in (0, 1, 3):
                with self.subTest(movement=movement, communication=communication, dim_c=dim_c):
                    baseline = make_world(17, 0.0, 0.0, dim_c)
                    first = make_world(17, movement, communication, dim_c)
                    doubled = make_world(17, 2 * movement, 2 * communication, dim_c)
                    original = [
                        (agent.action.u.copy(), agent.action.c.copy())
                        for agent in first.agents
                    ]
                    for _ in range(8):
                        baseline.step()
                        first.step()
                        doubled.step()
                        state = world_state(first)
                        np.testing.assert_allclose(
                            world_state(doubled) - world_state(baseline),
                            2 * (state - world_state(baseline)),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        self.assertEqual(state.shape, (2, 4 + dim_c))
                        self.assertEqual(state.dtype, np.dtype("float64"))
                        for agent, (physical, message) in zip(first.agents, original):
                            np.testing.assert_array_equal(agent.action.u, physical)
                            np.testing.assert_array_equal(agent.action.c, message)

    def test_disabled_noise_and_inactive_channels_do_not_draw(self) -> None:
        """Preserve deterministic controls and skip draws for disabled or inactive channels.

        Returns:
            None: None/zero noise produces the unchanged first-step dynamics. Immovable,
            silent agents remain still with zero communication even when scales are nonzero.
            All these cases leave the owned random stream untouched.
        """
        for noise in (None, 0.0, 0.2):
            for dim_c in (0, 1, 3):
                with self.subTest(noise=noise, dim_c=dim_c):
                    world = make_world(17, noise, noise, dim_c)
                    reference = np.random.RandomState(17)
                    original_positions = [agent.state.p_pos.copy() for agent in world.agents]
                    if noise:
                        for agent in world.agents:
                            agent.movable = False
                            agent.silent = True
                    world.step()
                    for agent, position in zip(world.agents, original_positions):
                        if noise:
                            np.testing.assert_array_equal(agent.state.p_pos, position)
                            np.testing.assert_array_equal(agent.state.p_vel, np.zeros(2))
                            np.testing.assert_array_equal(agent.state.c, np.zeros(dim_c))
                        else:
                            np.testing.assert_allclose(agent.state.p_vel, 0.1 * agent.action.u)
                            np.testing.assert_allclose(
                                agent.state.p_pos,
                                position + 0.01 * agent.action.u,
                            )
                            np.testing.assert_array_equal(agent.state.c, agent.action.c)
                    np.testing.assert_array_equal(
                        world.np_random.normal(size=21),
                        reference.normal(size=21),
                    )


if __name__ == "__main__":
    unittest.main()
