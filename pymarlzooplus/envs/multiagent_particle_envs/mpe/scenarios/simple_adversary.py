from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Tuple, Union

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario

if TYPE_CHECKING:
    from numpy import ndarray


class Scenario(BaseScenario):
    """Good agents reach a hidden goal landmark while an adversary tries to infer it.

    Args:
        mpe_simple_adversary_avoid_positive_start: Redraw positive combined scores at reset.
    """

    def __init__(self, *, mpe_simple_adversary_avoid_positive_start: bool = False) -> None:
        """Select the starting layout rule for this scenario instance.

        Args:
            mpe_simple_adversary_avoid_positive_start: Require a nonpositive sum of
                the two roles' payoffs before the first action.

        Returns:
            None. The default accepts every original layout.
        """
        self.avoid_positive_start: bool = mpe_simple_adversary_avoid_positive_start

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
        num_agents = 3
        world.num_agents = num_agents
        num_adversaries = 1
        num_landmarks = num_agents - 1
        # add agents
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent %d" % i
            agent.collide = False
            agent.silent = True
            agent.adversary = True if i < num_adversaries else False
            agent.size = 0.15
        # add landmarks
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = "landmark %d" % i
            landmark.collide = False
            landmark.movable = False
            landmark.size = 0.08
        # make initial conditions
        self.reset_world(world)
        return world

    def reset_world(self, world: World) -> None:
        """Draw a SimpleAdversary layout under the selected start rule.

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
            name="SimpleAdversary",
            avoid_positive_start=self.avoid_positive_start,
        )

    @staticmethod
    def _draw_layout(world: World) -> None:
        """Sample one complete SimpleAdversary layout in the original order.

        Args:
            world: Particle world whose random stream advances by one layout.

        Returns:
            None. Reset positions, velocities and messages in place.
        """
        # random properties for agents
        world.agents[0].color = np.array([0.85, 0.35, 0.35])
        for i in range(1, world.num_agents):
            world.agents[i].color = np.array([0.35, 0.35, 0.85])
        # random properties for landmarks
        for i, landmark in enumerate(world.landmarks):
            landmark.color = np.array([0.15, 0.15, 0.15])
        # set goal landmark
        goal = world.np_random.choice(world.landmarks)
        goal.color = np.array([0.15, 0.65, 0.15])
        for agent in world.agents:
            agent.goal_a = goal
        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, landmark in enumerate(world.landmarks):
            landmark.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)

    @staticmethod
    def benchmark_data(agent: Agent, world: World) -> Union[float, ndarray, Tuple[Any, ...]]:
        """Return task-specific reward, distance, or collision diagnostics for evaluation.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            Union[float, ndarray, Tuple[Any, ...]]: task-specific reward, distance, or collision
                diagnostics for evaluation.
        """
        # returns data for benchmarking purposes
        if agent.adversary:
            return np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos))
        else:
            dists = []
            for l in world.landmarks:
                dists.append(np.sum(np.square(agent.state.p_pos - l.state.p_pos)))
            dists.append(np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos)))
            return tuple(dists)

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
        """Dispatch to the cooperative or adversarial goal-distance objective.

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
        return (
            self.adversary_reward(agent, world)
            if agent.adversary
            else self.agent_reward(agent, world)
        )

    def agent_reward(self, agent: Agent, world: World) -> int:
        """Reward good-agent proximity to the goal and adversary distance from it.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            int: Reward good-agent proximity to the goal and adversary distance from it.
        """
        # Rewarded based on how close any good agent is to the goal landmark, and how far the adversary is from it
        shaped_reward = True
        shaped_adv_reward = True

        # Calculate negative reward for adversary
        adversary_agents = self.adversaries(world)
        if shaped_adv_reward:  # distance-based adversary reward
            adv_rew = sum(
                [
                    np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                    for a in adversary_agents
                ]
            )
        else:  # proximity-based adversary reward (binary)
            adv_rew = 0
            for a in adversary_agents:
                if (
                    np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                    < 2 * a.goal_a.size
                ):
                    adv_rew -= 5

        # Calculate positive reward for agents
        good_agents = self.good_agents(world)
        if shaped_reward:  # distance-based agent reward
            pos_rew = -min(
                [
                    np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                    for a in good_agents
                ]
            )
        else:  # proximity-based agent reward (binary)
            pos_rew = 0
            if (
                min(
                    [
                        np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                        for a in good_agents
                    ]
                )
                < 2 * agent.goal_a.size
            ):
                pos_rew += 5
            pos_rew -= min(
                [
                    np.sqrt(np.sum(np.square(a.state.p_pos - a.goal_a.state.p_pos)))
                    for a in good_agents
                ]
            )
        return pos_rew + adv_rew

    @staticmethod
    def adversary_reward(agent: Agent, world: World) -> Union[float, ndarray]:
        """Reward the adversary for minimizing squared distance to the goal landmark.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels. Accepted for interface compatibility;
                this implementation does not read it directly.

        Returns:
            Union[float, ndarray]: Reward the adversary for minimizing squared distance to the
                goal landmark.
        """
        # Rewarded based on proximity to the goal landmark
        shaped_reward = True
        if shaped_reward:  # distance-based reward
            return -np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos))
        else:  # proximity-based reward (binary)
            adv_rew = 0
            if (
                np.sqrt(np.sum(np.square(agent.state.p_pos - agent.goal_a.state.p_pos)))
                < 2 * agent.goal_a.size
            ):
                adv_rew += 5
            return adv_rew

    @staticmethod
    def observation(agent: Agent, world: World) -> ndarray:
        """Return relative entities; good agents additionally observe the goal-relative position.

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
            entity_pos.append(entity.state.p_pos - agent.state.p_pos)
        # entity colors
        entity_color = []
        for entity in world.landmarks:
            entity_color.append(entity.color)
        # communication of all other agents
        other_pos = []
        for other in world.agents:
            if other is agent:
                continue
            other_pos.append(other.state.p_pos - agent.state.p_pos)

        if not agent.adversary:
            return np.concatenate(
                [agent.goal_a.state.p_pos - agent.state.p_pos] + entity_pos + other_pos
            )
        else:
            return np.concatenate(entity_pos + other_pos)
