from __future__ import annotations

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Action, Agent, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios import sparse_predator_prey


def evade_predators(prey: Agent, world: World) -> Action:
    """Choose a deterministic escape move using only the current particle state.

    Check the usual five moves against predators within 0.6 units. Prefer the
    largest minimum separation after coasting, staying inside the region where
    the original prey incurs no boundary penalty. External forces such as
    collisions are left to the simulator.

    Args:
        prey: Scripted particle with the sparse scenario's movement limits.
        world: Two-dimensional particle world before this step's integration.

    Returns:
        A silent action with the same force scale as a discrete prey action.
        The prey coasts without threats and steers back if drifting out of bounds.
    """
    action = Action()
    action.u = np.zeros(world.dim_p)
    action.c = np.zeros(world.dim_c)

    # With damping d, velocity decays by (1 - d) each step. Summing the
    # geometric series estimates where the prey would stop without more input.
    coast = prey.state.p_pos + prey.state.p_vel * (1 - world.damping) * world.dt / world.damping
    edge = 0.9
    axis = np.argmax(np.abs(coast))
    if abs(coast[axis]) > edge:
        action.u[axis] = -np.sign(coast[axis]) * prey.accel
        return action

    positions = np.array([agent.state.p_pos for agent in world.policy_agents])
    nearby = positions[np.linalg.norm(positions - prey.state.p_pos, axis=1) <= 0.6]
    if len(nearby) == 0:
        return action

    # A single push adds force * dt / mass to velocity before the next
    # damping step. Include idle first so a safe choice always exists and
    # ties (including coincident particles) need no random draw.
    forces = prey.accel * np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
    stops = coast + forces * world.dt**2 / (prey.mass * world.damping)
    safe = np.all(np.abs(stops) <= edge, axis=1)
    # Compare each feasible move with each nearby predator in (x, y).
    distances = np.linalg.norm(stops[safe, None, :] - nearby[None, :, :], axis=2)
    action.u = forces[safe][np.argmax(distances.min(axis=1))]
    return action


class Scenario(sparse_predator_prey.Scenario):
    """Train three predators to capture one scripted prey.

    Inherit the sparse task's physics, observations and simultaneous capture
    rule. Only policy agents contribute rewards to Gymma's team reduction.

    Args:
        mpe_predator_prey_avoid_initial_capture: Redraw complete layouts where at
            least two predators start within capture range of the prey.
    """

    def __init__(self, *, mpe_predator_prey_avoid_initial_capture: bool = False) -> None:
        """Keep the reset rule local to this scenario instance.

        Args:
            mpe_predator_prey_avoid_initial_capture: False preserves every original
                draw. True excludes layouts that already count as a capture.

        Returns:
            None. World creation and later resets use the same rule.
        """
        self.avoid_initial_capture: bool = mpe_predator_prey_avoid_initial_capture

    def make_world(self) -> World:
        """Assign the prey controller before the environment builds agent spaces.

        Returns:
            A fresh four-particle world with three policy agents. Resetting
            positions preserves the prey callback for subsequent episodes.

        Raises:
            RuntimeError: No uncaptured starting layout was found within the draw limit.
        """
        world = super().make_world()
        (prey,) = self.good_agents(world)
        prey.action_callback = evade_predators
        return world

    def reset_world(self, world: World) -> None:
        """Draw a complete starting layout using the world's random stream.

        Args:
            world: The four particles and two landmarks owned by this environment.

        Returns:
            None. Keep the first accepted layout, including starts with one
            nearby predator. Capture is checked normally after the first move.

        Raises:
            RuntimeError: All 64 draws already satisfy the capture rule.
        """
        # Reject the entire draw to preserve the original distribution
        # conditioned on no capture. Never reseed or advance the physics.
        for _ in range(64):
            super().reset_world(world)
            if not self.avoid_initial_capture or not self.is_prey_caught(world.agents[0], world):
                return
        raise RuntimeError("CooperativePredatorPrey drew 64 layouts already in capture range")
