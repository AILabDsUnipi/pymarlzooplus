from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios import display_colors

if TYPE_CHECKING:
    from numpy import ndarray


class Scenario(BaseScenario):
    """Cooperative balancing of simultaneous occupancy across landmarks."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Cooperative balancing of simultaneous occupancy across landmarks.

        Returns:
            None: Initializes the instance in place.
        """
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
        """Initialize episode positions, velocities, communications, colors, and role-specific
        goals for this scenario.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            None: Resets positions, velocities, goals, and communications in the existing world.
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
    def is_collision(agent1: Agent, agent2: Agent) -> bool:
        """Return whether the entities' center distance is smaller than the sum of their radii.

        Args:
            agent1 (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            agent2 (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.

        Returns:
            bool: whether the entities' center distance is smaller than the sum of their radii.
        """
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = agent1.size + agent2.size
        return True if dist < dist_min else False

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
        """Count agents overlapping each landmark and return the smallest occupancy count.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            float: Scenario reward computed from the current particle positions, goals,
                communication, and collision rules.
        """
        each = []
        for landmark in world.landmarks:
            each.append(
                sum([1.0 if self.is_collision(agent, landmark) else 0.0 for agent in world.agents])
            )
        return min(each)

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
