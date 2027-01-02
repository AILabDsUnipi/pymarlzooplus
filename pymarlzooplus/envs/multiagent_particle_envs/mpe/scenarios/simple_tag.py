from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Union

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario

if TYPE_CHECKING:
    from numpy import ndarray


class Scenario(BaseScenario):
    """Predator/prey pursuit with collision rewards and boundary penalties.

    Args:
        mpe_simple_tag_avoid_positive_start: Redraw positive combined scores at reset.
    """

    def __init__(self, *, mpe_simple_tag_avoid_positive_start: bool = False) -> None:
        """Select the starting layout rule for this scenario instance.

        Args:
            mpe_simple_tag_avoid_positive_start: Require a nonpositive sum of
                the two roles' payoffs before the first action.

        Returns:
            None. The default accepts every original layout.
        """
        self.avoid_positive_start: bool = mpe_simple_tag_avoid_positive_start

    def make_world(self) -> World:
        """Construct this scenario's agents, landmarks, communication dimensions, and physical
        settings, then reset it.

        Returns:
            World: Initialized world with scenario-specific agents and landmarks.

        Raises:
            RuntimeError: No eligible starting layout was found within the draw limit.
        """
        world = World()
        # set any world properties first
        world.dim_c = 2
        num_good_agents = 1
        num_adversaries = 3
        num_agents = num_adversaries + num_good_agents
        num_landmarks = 2
        # add agents
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent %d" % i
            agent.collide = True
            agent.silent = True
            agent.adversary = True if i < num_adversaries else False
            agent.size = 0.075 if agent.adversary else 0.05
            agent.accel = 3.0 if agent.adversary else 4.0
            agent.max_speed = 1.0 if agent.adversary else 1.3
        # add landmarks
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = "landmark %d" % i
            landmark.collide = True
            landmark.movable = False
            landmark.size = 0.2
            landmark.boundary = False
        # make initial conditions
        self.reset_world(world)
        return world

    def reset_world(self, world: World) -> None:
        """Draw a SimpleTag layout under the selected start rule.

        Args:
            world: Existing particles and their seeded random stream.

        Returns:
            None. The default keeps every layout. The opt-in rejects a positive
            sum of agent rewards before any controls or physics are applied.

        Raises:
            RuntimeError: All 64 draws already score above zero.
        """
        self._reset_scored_layout(
            world,
            self._draw_layout,
            name="SimpleTag",
            avoid_positive_start=self.avoid_positive_start,
        )

    @staticmethod
    def _draw_layout(world: World) -> None:
        """Sample one complete SimpleTag layout in the original order.

        Args:
            world: Particle world whose random stream advances by one layout.

        Returns:
            None. Reset positions, velocities and messages in place.
        """
        # random properties for agents
        for i, agent in enumerate(world.agents):
            agent.color = (
                np.array([0.35, 0.85, 0.35])
                if not agent.adversary
                else np.array([0.85, 0.35, 0.35])
            )
            # random properties for landmarks
        for i, landmark in enumerate(world.landmarks):
            landmark.color = np.array([0.25, 0.25, 0.25])
        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, landmark in enumerate(world.landmarks):
            if not landmark.boundary:
                landmark.state.p_pos = world.np_random.uniform(-0.9, +0.9, world.dim_p)
                landmark.state.p_vel = np.zeros(world.dim_p)

    def benchmark_data(self, agent: Agent, world: World) -> int:
        """Return task-specific reward, distance, or collision diagnostics for evaluation.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            int: task-specific reward, distance, or collision diagnostics for evaluation.
        """
        # returns data for benchmarking purposes
        if agent.adversary:
            collisions = 0
            for a in self.good_agents(world):
                if self.is_collision(a, agent):
                    collisions += 1
            return collisions
        else:
            return 0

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

    # return all agents that are not adversaries
    @staticmethod
    def good_agents(world: World) -> List[Any]:
        """Return the non-adversarial agents in world order.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            List[Any]: the non-adversarial agents in world order.
        """
        return [agent for agent in world.agents if not agent.adversary]

    # return all adversarial agents
    @staticmethod
    def adversaries(world: World) -> List[Any]:
        """Return the adversarial agents in world order.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            List[Any]: the adversarial agents in world order.
        """
        return [agent for agent in world.agents if agent.adversary]

    def reward(self, agent: Agent, world: World) -> float:
        """Dispatch to prey survival or predator capture rewards.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            float: Scenario reward computed from the current particle positions, goals,
                communication, and collision rules.
        """
        # Agents are rewarded based on minimum agent distance to each landmark
        main_reward = (
            self.adversary_reward(agent, world)
            if agent.adversary
            else self.agent_reward(agent, world)
        )
        return main_reward

    def agent_reward(self, agent: Agent, world: World) -> int:
        """Penalize predator contact and leaving the central play region.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            int: Penalize predator contact and leaving the central play region.
        """
        # Agents are negatively rewarded if caught by adversaries
        rew = 0
        shape = False
        adversaries = self.adversaries(world)
        if shape:  # reward can optionally be shaped (increased reward for increased distance from adversary)
            for adv in adversaries:
                rew += 0.1 * np.sqrt(np.sum(np.square(agent.state.p_pos - adv.state.p_pos)))
        if agent.collide:
            for a in adversaries:
                if self.is_collision(a, agent):
                    rew -= 10

        # agents are penalized for exiting the screen, so that they can be caught by the adversaries
        def bound(x: float) -> Union[float, ndarray]:
            """Compute the increasing boundary penalty from an absolute coordinate magnitude.

            Args:
                x (float): Absolute world-coordinate magnitude used to compute the boundary penalty.

            Returns:
                Union[float, ndarray]: Compute the increasing boundary penalty from an absolute
                    coordinate magnitude.
            """
            if x < 0.9:
                return 0
            if x < 1.0:
                return (x - 0.9) * 10
            return min(np.exp(2 * x - 2), 10)

        for p in range(world.dim_p):
            x = abs(agent.state.p_pos[p])
            rew -= bound(x)

        return rew

    def adversary_reward(self, agent: Agent, world: World) -> int:
        """Reward predator/prey collisions under the configured scenario shaping convention.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            int: Reward predator/prey collisions under the configured scenario shaping
                convention.
        """
        # Adversaries are rewarded for collisions with agents
        rew = 0
        shape = False
        agents = self.good_agents(world)
        adversaries = self.adversaries(world)
        if (
            shape
        ):  # reward can optionally be shaped (decreased reward for increased distance from agents)
            for adv in adversaries:
                rew -= 0.1 * min(
                    [np.sqrt(np.sum(np.square(a.state.p_pos - adv.state.p_pos))) for a in agents]
                )
        if agent.collide:
            for ag in agents:
                for adv in adversaries:
                    if self.is_collision(ag, adv):
                        rew += 10
        return rew

    @staticmethod
    def observation(agent: Agent, world: World) -> ndarray:
        """Return own motion, relative landmarks/agents, and prey velocities.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            ndarray: Flattened per-agent observation features in the scenario-defined ordering.
        """
        # Get positions of all entities in this agent's reference frame
        entity_pos = []
        for entity in world.landmarks:
            if not entity.boundary:
                entity_pos.append(entity.state.p_pos - agent.state.p_pos)
        # communication of all other agents
        comm = []
        other_pos = []
        other_vel = []
        for other in world.agents:
            if other is agent:
                continue
            comm.append(other.state.c)
            other_pos.append(other.state.p_pos - agent.state.p_pos)
            if not other.adversary:
                other_vel.append(other.state.p_vel)
        return np.concatenate(
            [agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + other_vel
        )
