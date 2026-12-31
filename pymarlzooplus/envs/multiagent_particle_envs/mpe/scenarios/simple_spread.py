from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario

if TYPE_CHECKING:
    from numpy import ndarray


class Scenario(BaseScenario):
    """Cooperative landmark coverage with collision penalties.

    Args:
        mpe_spread_exclude_self_collisions: Count only contacts between distinct
            agents. The original task includes each agent in its own count.
    """

    def __init__(self, *, mpe_spread_exclude_self_collisions: bool = False) -> None:
        """Select the collision rule shared by rewards and benchmark diagnostics.

        Args:
            mpe_spread_exclude_self_collisions: Omit the self penalty when True.

        Returns:
            None. The rule stays fixed across resets of this scenario.
        """
        self.exclude_self_collisions: bool = mpe_spread_exclude_self_collisions

    def make_world(self, n_agents_landmarks: int = 3) -> World:
        """Construct this scenario's agents, landmarks, communication dimensions, and physical
        settings, then reset it.

        Args:
            n_agents_landmarks (int): Number of agents and matching landmarks instantiated by
                the spread scenario. Defaults to ``3``.

        Returns:
            World: Initialized world with scenario-specific agents and landmarks.
        """
        world = World()
        # set any world properties first
        world.dim_c = 2
        num_agents = n_agents_landmarks
        num_landmarks = n_agents_landmarks
        world.collaborative = True
        # add agents
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent %d" % i
            agent.collide = True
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

    def benchmark_data(self, agent: Agent, world: World) -> Tuple[float, int, float, int]:
        """Measure coverage using the same collision rule as the agent reward.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            Individual reward, penalized contacts, total minimum landmark
            distance and number of occupied landmarks.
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
                if self._penalized_contact(a, agent):
                    rew -= 1
                    collisions += 1
        return rew, collisions, min_dists, occupied_landmarks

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

    def _penalized_contact(self, other: Agent, agent: Agent) -> bool:
        """Apply the selected self-contact rule before testing the physical distance.

        Args:
            other: Candidate contact, possibly the agent being scored.
            agent: Agent whose collision penalty is being computed.

        Returns:
            True for a chargeable collision. Identity distinguishes self from
            a different agent occupying exactly the same position.
        """
        if self.exclude_self_collisions and other is agent:
            return False
        return self.is_collision(other, agent)

    def reward(self, agent: Agent, world: World) -> float:
        """Reward landmark coverage through nearest-agent distances and penalize collisions.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            Negative total minimum landmark distance minus one per penalized
            contact, including self unless explicitly excluded.
        """
        rew = 0
        for l in world.landmarks:
            dists = [
                np.sqrt(np.sum(np.square(a.state.p_pos - l.state.p_pos))) for a in world.agents
            ]
            rew -= min(dists)
        if agent.collide:
            for a in world.agents:
                if self._penalized_contact(a, agent):
                    rew -= 1
        return rew

    @staticmethod
    def observation(agent: Agent, world: World) -> ndarray:
        """Return own velocity/position, relative landmarks/agents, and other agents'
        communication.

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
        entity_color = []
        for entity in world.landmarks:  # world.entities:
            entity_color.append(entity.color)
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
