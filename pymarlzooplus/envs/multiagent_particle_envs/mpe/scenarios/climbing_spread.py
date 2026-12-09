from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Entity


class Scenario(BaseScenario):
    """Two-agent coordination with unequal landmark coordination payoffs."""

    def make_world(self) -> World:
        """Construct this scenario's agents, landmarks, communication dimensions, and physical
        settings, then reset it.

        Returns:
            World: Initialized world with scenario-specific agents and landmarks.
        """
        world = World()
        # set any world properties first
        world.dim_c = 2
        num_agents = 2
        num_landmarks = 3
        world.collaborative = True
        # add agents
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent %d" % i
            agent.collide = False
            agent.silent = True
            agent.size = 0.15
        # add landmarks
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = "landmark %d" % i
            landmark.collide = False
            landmark.movable = False
        # make initial conditions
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
        # random properties for agents
        for i, agent in enumerate(world.agents):
            agent.color = np.array([0.35, 0.35, 0.85])
        # random properties for landmarks
        for i, landmark in enumerate(world.landmarks):
            landmark.color = np.array([0.25, 0.25, 0.25])
        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, landmark in enumerate(world.landmarks):
            landmark.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)

    def benchmark_data(self, agent: Agent, world: World) -> Tuple[int, int, int, int]:
        """Return task-specific reward, distance, or collision diagnostics for evaluation.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            Tuple[int, int, int, int]: task-specific reward, distance, or collision diagnostics
                for evaluation.
        """
        rew = 0
        collisions = 0
        occupied_landmarks = 0
        min_dists = 0
        for l in world.landmarks:
            dists = [
                np.sqrt(np.sum(np.square(a.state.p_pos - l.state.p_pos))) for a in world.agents
            ]
            min_dists += min(dists)
            rew -= min(dists)
            if min(dists) < 0.1:
                occupied_landmarks += 1
        if agent.collide:
            for a in world.agents:
                if self.is_collision(a, agent):
                    rew -= 1
                    collisions += 1
        return rew, collisions, min_dists, occupied_landmarks

    @staticmethod
    def is_collision(obj1: Entity, obj2: Entity) -> bool:
        """Return whether the entities' center distance is smaller than the sum of their radii.

        Args:
            obj1 (Entity): Particle-world entities whose center distance and radii determine
                collision.
            obj2 (Entity): Particle-world entities whose center distance and radii determine
                collision.

        Returns:
            bool: whether the entities' center distance is smaller than the sum of their radii.
        """
        delta_pos = obj1.state.p_pos - obj2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = 2 * max(obj1.size, obj2.size)
        return True if dist < dist_min else False

    def reward(self, agent: Agent, world: World) -> float:
        """Apply the selected landmark's joint-occupancy payoff or unilateral-occupancy penalty.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            float: Scenario reward computed from the current particle positions, goals,
                communication, and collision rules.
        """
        rew = 0
        other_agent = [a for a in world.agents if a is not agent][0]

        if self.is_collision(agent, world.landmarks[2]):
            if self.is_collision(world.landmarks[2], other_agent):
                rew += 11
            else:
                rew -= 6
        elif self.is_collision(agent, world.landmarks[1]):
            if self.is_collision(world.landmarks[1], other_agent):
                rew += 7
            else:
                rew -= 5
        elif self.is_collision(agent, world.landmarks[0]):
            if self.is_collision(world.landmarks[0], other_agent):
                rew += 5
            else:
                rew -= 0

        return rew

    @staticmethod
    def observation(agent: Agent, world: World) -> ndarray:
        """Return own velocity/position, relative landmarks/agents, and communication features.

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
        # entity colors
        # entity_color = []
        # for entity in world.landmarks:  # world.entities:
        #     entity_color.append(entity.color)
        # communication of all other agents
        comm = []
        other_pos = []
        for other in world.agents:
            if other is agent:
                continue
            comm.append(other.state.c)
            other_pos.append(other.state.p_pos - agent.state.p_pos)
        return np.concatenate(
            [agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + comm
        )
