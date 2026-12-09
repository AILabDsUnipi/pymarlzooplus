# defines the scenario upon which the world is built


from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import World


class BaseScenario(object):
    """Interface connecting a task definition to the shared particle simulator."""

    # create elements of the world
    def make_world(self) -> World:
        """Construct and initialize the scenario's agents, landmarks, and world settings.

        Returns:
            World: Initialized world with scenario-specific agents and landmarks.
        """
        raise NotImplementedError()

    # create initial conditions of the world
    def reset_world(self, world: World) -> None:
        """Reset an existing world for the start of a new episode.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels. Accepted for interface compatibility;
                this implementation does not read it directly.

        Returns:
            None: Resets positions, velocities, goals, and communications in the existing world.
        """
        raise NotImplementedError()
