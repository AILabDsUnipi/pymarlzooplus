from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Entity, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios import display_colors

if TYPE_CHECKING:
    from numpy import ndarray


class Scenario(BaseScenario):
    """Reward the smaller of two groups occupying the landmarks.

    Args:
        mpe_double_spread_unique_agents: Assign each agent to at most one
            landmark it overlaps. By default both contacts count.
        mpe_double_spread_avoid_positive_start: Require a zero initial occupancy score.
    """

    def __init__(
        self,
        *,
        mpe_double_spread_unique_agents: bool = False,
        mpe_double_spread_avoid_positive_start: bool = False,
    ) -> None:
        """Select independent occupancy and starting layout rules.

        Args:
            mpe_double_spread_unique_agents: Maximize the smaller group
                without assigning the same agent to both landmarks.
            mpe_double_spread_avoid_positive_start: Redraw a layout only if it
                already earns points under the selected occupancy rule.

        Returns:
            None. Other scenarios and the world's physics are unaffected.
        """
        self.unique_agents: bool = mpe_double_spread_unique_agents
        self.avoid_positive_start: bool = mpe_double_spread_avoid_positive_start
        self.landmark_colors = None
        self.colors = None
        self.cooperative = True

    def make_world(self, N: int) -> World:
        """Construct this scenario's agents, landmarks, communication dimensions, and physical
        settings, then reset it.

        Args:
            N: Number of agents sharing the two landmarks.

        Returns:
            World: Initialized world with scenario-specific agents and landmarks.

        Raises:
            RuntimeError: No eligible starting layout was found within the draw limit.
        """
        world = World()
        # set any world properties first
        world.dim_c = 2
        num_agents = N
        num_landmarks = 2
        world.collaborative = True

        # Rendering must not consume NumPy replay draws or move the world's
        # seeded position stream. Colors do not enter observations or rewards.
        self.colors = list(display_colors(num_agents))

        # add agents
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent_{}".format(i)
            agent.collide = False
            agent.silent = True
            agent.size = 0.1
            agent.color = self.colors[i]

        # add landmarks
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        self.landmark_colors = [(0, 0, 1), (1, 0, 0)]
        for i, landmark in enumerate(world.landmarks):
            landmark.size = 0.1
            landmark.name = "landmark %d" % i
            landmark.collide = False
            landmark.movable = False
            landmark.color = self.landmark_colors[i]

        self.reset_world(world)
        return world

    def reset_world(self, world: World) -> None:
        """Draw a DoubleSpread layout under the selected start rule.

        Args:
            world: Existing particles and their seeded random stream.

        Returns:
            None. The default keeps every layout. The opt-in rejects a positive
            occupancy count before any controls or physics are applied.

        Raises:
            RuntimeError: All 64 draws already score above zero.
        """
        self._reset_scored_layout(
            world,
            self._draw_layout,
            name="DoubleSpread",
            avoid_positive_start=self.avoid_positive_start,
            global_reward=self.global_reward,
        )

    @staticmethod
    def _draw_layout(world: World) -> None:
        """Sample one complete DoubleSpread layout in the original order.

        Args:
            world: Particle world whose random stream advances by one layout.

        Returns:
            None. Reset positions, velocities and messages in place.
        """
        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, landmark in enumerate(world.landmarks):
            landmark.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)

    @staticmethod
    def is_collision(agent1: Entity, agent2: Entity) -> bool:
        """Check strict disk overlap using each entity's current radius.

        Args:
            agent1: First particle, normally the agent.
            agent2: Second particle, normally the landmark.

        Returns:
            True when the interiors overlap. Tangency does not count.
        """
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = agent1.size + agent2.size
        return bool(dist < dist_min)

    def reward(self, agent: Agent, world: World) -> float:
        """Return the shared minimum landmark-occupancy count.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated. Accepted for interface compatibility; this
                implementation does not read it directly.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            float: Scenario reward computed from the current particle positions, goals,
                communication, and collision rules.
        """
        return self.global_reward(world)

    def global_reward(self, world: World) -> float:
        """Score simultaneous occupancy of the two landmarks.

        Args:
            world: Current agent and landmark positions and radii.

        Returns:
            The smaller contact count by default. With unique agents, the
            largest count attainable on both landmarks by disjoint groups.
            No assignment persists between steps.
        """
        occupants = [
            {i for i, agent in enumerate(world.agents) if self.is_collision(agent, landmark)}
            for landmark in world.landmarks
        ]
        score = min(len(group) for group in occupants)
        if self.unique_agents:
            first, second = occupants
            # Scoring k requires k contacts per landmark and 2*k distinct
            # agents in the union. Those bounds suffice for two landmarks:
            # use exclusive contacts first, then fill deficits from the overlap.
            score = min(score, len(first | second) // 2)
        return float(score)

    @staticmethod
    def observation(agent: Agent, world: World) -> ndarray:
        """Return own velocity/position and relative landmark and agent locations.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            ndarray: Flattened per-agent observation features in the scenario-defined ordering.
        """
        # get positions of all entities in this agent's reference frame
        entity_pos = []
        for entity in world.landmarks:  # world.entities:
            entity_pos.append(entity.state.p_pos - agent.state.p_pos)

        other_pos = []
        for other in world.agents:
            if other is agent:
                continue
            other_pos.append(other.state.p_pos - agent.state.p_pos)

        return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos)
