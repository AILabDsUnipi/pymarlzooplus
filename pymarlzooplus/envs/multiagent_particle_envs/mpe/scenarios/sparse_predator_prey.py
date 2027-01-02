from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Union

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario
from pymarlzooplus.utils.environments.predator_prey import (
    CAPTURE_FACTOR,
    PREDATOR_RADIUS,
    PREY_RADIUS,
)

if TYPE_CHECKING:
    from numpy import ndarray


class Scenario(BaseScenario):
    """Reward predators that jointly catch the prey on the same step.

    The registered SparsePredatorPrey task ends on capture. Its capture
    distance exceeds the physical collision radius. Rewards and benchmark
    counts use the same distance as termination.

    Args:
        mpe_sparse_predator_prey_avoid_initial_capture: Redraw captured starts.
    """

    _scenario_name: str = "SparsePredatorPrey"

    def __init__(self, *, mpe_sparse_predator_prey_avoid_initial_capture: bool = False) -> None:
        """Set the initial capture rule independently of episode termination.

        Args:
            mpe_sparse_predator_prey_avoid_initial_capture: Reject layouts with
                at least two predators already in range of the prey.

        Returns:
            None. The default retains every original draw.
        """
        self.avoid_initial_capture: bool = mpe_sparse_predator_prey_avoid_initial_capture

    def make_world(self) -> World:
        """Construct this scenario's agents, landmarks, communication dimensions, and physical
        settings, then reset it.

        Returns:
            World: Initialized world with scenario-specific agents and landmarks.

        Raises:
            RuntimeError: No uncaptured starting layout was found within the draw limit.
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
            agent.size = PREDATOR_RADIUS if agent.adversary else PREY_RADIUS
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
        """Apply the shared capture test before either predator task starts.

        Args:
            world: Three predators and their scripted or policy-controlled prey.

        Returns:
            None. When enabled, accept the first layout with at most one
            predator in range. A capture on the first move still counts.

        Raises:
            RuntimeError: All 64 draws already satisfy the capture rule.
        """
        # A capture is a win for the predators even when the policy controls
        # the prey and the combined reward includes its larger negative payoff.
        for _ in range(64):
            self._draw_layout(world)
            if not self.avoid_initial_capture or not self.is_prey_caught(world.agents[0], world):
                return
        raise RuntimeError(f"{self._scenario_name} drew 64 layouts already in capture range")

    @staticmethod
    def _draw_layout(world: World) -> None:
        """Draw positions for every particle without changing its controller.

        Args:
            world: Particle world with its own random stream.

        Returns:
            None. Reset colors, positions, velocities and communications in place.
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
        """Check the scenario's capture distance after physics has run.

        Args:
            agent1: First member of a predator-prey pair.
            agent2: Other member of the pair.

        Returns:
            True for distances strictly below 1.8 times the sum of the radii
            (0.225 with the default sizes).
        """
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = agent1.size + agent2.size
        return bool(dist < CAPTURE_FACTOR * dist_min)

    def is_prey_caught(self, agent: Agent, world: World) -> bool:
        """Check simultaneous capture by at least two predators.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated. Accepted for interface compatibility; this
                implementation does not read it directly.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            True if two or more predators are in capture range on this step.
        """
        prey = self.good_agents(world)[0]
        return sum([self.is_collision(prey, adv) for adv in self.adversaries(world)]) >= 2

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
        """Dispatch to the prey penalty or sparse cooperative-capture reward.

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

    def done(self, agent: Agent, world: World) -> bool:
        """End the episode when the cooperative prey-capture condition is satisfied.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            bool: End the episode when the cooperative prey-capture condition is satisfied.
        """
        return self.is_prey_caught(agent, world)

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

    def adversary_reward(self, agent: Agent, world: World) -> float:
        """Reward this predator only when cooperative capture occurs and it contacts the prey.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            float: Reward this predator only when cooperative capture occurs and it contacts the
                prey.
        """
        prey = self.good_agents(world)[0]
        # Adversaries are rewarded for collisions with agents
        if self.is_prey_caught(agent, world):
            return 1.0 if self.is_collision(prey, agent) else 0.0
        else:
            return 0.0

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
        # get positions of all entities in this agent's reference frame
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
