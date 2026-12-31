# defines the scenario upon which the world is built


from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Tuple, Union

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, World

    ParticleInfo = Union[float, ndarray, Tuple[Any, ...], Dict[str, Any]]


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

    def reward(self, agent: Agent, world: World) -> float:
        """Score one agent in the current world.

        Args:
            agent: Policy agent whose reward is requested.
            world: Particle world after the physics and scenario updates.

        Returns:
            The scenario score before any team reward aggregation.

        Raises:
            NotImplementedError: A concrete scenario must define its reward.
        """
        raise NotImplementedError()

    def benchmark_data(self, agent: Agent, world: World) -> ParticleInfo:
        """Report an individual score unless the scenario defines richer metrics.

        Args:
            agent: Policy agent whose diagnostics are requested.
            world: Current particle world, shared by all agents in this step.

        Returns:
            The native reward before the environment sums cooperative scores.
            Scenarios can override this with task-specific metrics such as
            collision counts, communication vectors or landmark distances.
        """
        return self.reward(agent, world)
