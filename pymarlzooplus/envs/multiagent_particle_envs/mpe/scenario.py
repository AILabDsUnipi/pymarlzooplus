# defines the scenario upon which the world is built


from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple, Union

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

    def _reset_scored_layout(
        self,
        world: World,
        draw: Callable[[World], None],
        *,
        name: str,
        avoid_positive_start: bool,
        global_reward: Optional[Callable[[World], float]] = None,
    ) -> None:
        """Draw complete layouts until the selected starting score is admissible.

        Args:
            world: Scenario state and random stream owned by this environment.
            draw: Reset all positions and assignments in the native draw order.
            name: Task name to include if no acceptable layout is found.
            avoid_positive_start: False accepts the first layout without scoring.
            global_reward: Direct team score for tasks with a shared objective.
                Otherwise sum the built-in payoffs of all policy agents.

        Returns:
            None. Keep zero and negative starts without advancing the simulation.

        Raises:
            RuntimeError: All 64 draws already have positive team scores.
        """
        for _ in range(64):
            draw(world)
            if not avoid_positive_start:
                return
            # Sum and mean have the same sign. A single positive payoff can
            # be offset by another agent's penalty, including in ClimbingSpread.
            if global_reward is None:
                score = sum(self.reward(agent, world) for agent in world.policy_agents)
            else:
                score = global_reward(world)
            if score <= 0:
                return
        raise RuntimeError(f"{name} drew 64 layouts with positive starting scores")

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
