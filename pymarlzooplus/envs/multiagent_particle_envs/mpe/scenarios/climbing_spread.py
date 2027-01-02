from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Entity


class Scenario(BaseScenario):
    """Two-agent coordination with unequal landmark payoffs.

    Args:
        mpe_climbing_spread_require_overlap: Require the agent and landmark
            disks to overlap to earn a payoff or incur a lone-agent penalty.
        mpe_climbing_spread_prefer_shared: Give both agents the highest payoff
            among landmarks they occupy together, if any.
        mpe_climbing_spread_avoid_positive_start: Redraw positive team starts.
    """

    def __init__(
        self,
        *,
        mpe_climbing_spread_require_overlap: bool = False,
        mpe_climbing_spread_prefer_shared: bool = False,
        mpe_climbing_spread_avoid_positive_start: bool = False,
    ) -> None:
        """Select the occupancy and scoring rules for this scenario across resets.

        Args:
            mpe_climbing_spread_require_overlap: Use the sum of the radii.
                False keeps the larger entity's diameter as the cutoff.
            mpe_climbing_spread_prefer_shared: Prioritize a shared landmark.
                False keeps each agent's own highest-value landmark first.
            mpe_climbing_spread_avoid_positive_start: Keep a layout only if
                the sum of both payoffs is zero or negative.

        Returns:
            None. Both scoring rules apply when checking initial layouts.
        """
        self.require_overlap: bool = mpe_climbing_spread_require_overlap
        self.prefer_shared: bool = mpe_climbing_spread_prefer_shared
        self.avoid_positive_start: bool = mpe_climbing_spread_avoid_positive_start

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
        """Draw a ClimbingSpread layout under the selected start rule.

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
            name="ClimbingSpread",
            avoid_positive_start=self.avoid_positive_start,
        )

    @staticmethod
    def _draw_layout(world: World) -> None:
        """Sample one complete ClimbingSpread layout in the original order.

        Args:
            world: Particle world whose random stream advances by one layout.

        Returns:
            None. Reset positions, velocities and messages in place.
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
        """Report the original spread diagnostics independently of coordination rewards.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            Spread score, collision count, sum of nearest-agent distances and
            number of landmarks with an agent closer than 0.1. This benchmark
            uses its own fixed distance in both reward modes.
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
    def is_collision(obj1: Entity, obj2: Entity, *, require_overlap: bool = False) -> bool:
        """Check the strict center-distance cutoff for two entities.

        Args:
            obj1: First entity with a position and radius.
            obj2: Second entity with a position and radius.
            require_overlap: Compare with the sum of the radii. By default
                the historical cutoff is twice the larger radius.

        Returns:
            True strictly inside the selected distance. With the bundled
            agent and landmark sizes this means below 0.30 or 0.20 respectively
            for the historical and overlap rules.
        """
        delta_pos = obj1.state.p_pos - obj2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        cutoff = obj1.size + obj2.size if require_overlap else 2 * max(obj1.size, obj2.size)
        return bool(dist < cutoff)

    def reward(self, agent: Agent, world: World) -> float:
        """Score occupied landmarks in descending order of joint payoff.

        Args:
            agent: Agent whose individual payoff is requested.
            world: The two agents and three landmarks at the current step.

        Returns:
            By default the first occupied landmark determines this agent's
            joint or lone payoff. With shared priority, both agents earn the
            best joint payoff available. If none exists, each keeps its
            original lone payoff or zero outside all landmarks.
        """
        other = next(a for a in world.agents if a is not agent)
        # Remember only the first lone payoff while searching for a shared
        # goal. A lower-value solo contact must never erase that penalty.
        first_alone = None
        for index, joint, alone in ((2, 11, -6), (1, 7, -5), (0, 5, 0)):
            landmark = world.landmarks[index]
            if not self.is_collision(agent, landmark, require_overlap=self.require_overlap):
                continue
            if self.is_collision(other, landmark, require_overlap=self.require_overlap):
                return joint
            if not self.prefer_shared:
                return alone
            if first_alone is None:
                first_alone = alone
        return 0 if first_alone is None else first_alone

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
