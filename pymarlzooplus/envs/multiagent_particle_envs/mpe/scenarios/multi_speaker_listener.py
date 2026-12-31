from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, Landmark, World
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios import display_colors

if TYPE_CHECKING:
    from numpy import ndarray


class Scenario(BaseScenario):
    """Multiple paired speakers and listeners navigating to assigned goals.

    Args:
        mpe_multi_speaker_listener_linear_cutoff: Use the actual distance
            to determine whether a listener earns its pair a goal bonus.
    """

    def __init__(self, *, mpe_multi_speaker_listener_linear_cutoff: bool = False) -> None:
        """Select a bonus rule and initialize the pair reward cache.

        Args:
            mpe_multi_speaker_listener_linear_cutoff: True compares lengths.
                False keeps the original squared-distance comparison.

        Returns:
            None. Each scenario caches scores only for its current step.
        """
        self.linear_cutoff: bool = mpe_multi_speaker_listener_linear_cutoff
        self.pair_rewards: Optional[List[float]] = None

    def make_world(self) -> World:
        """Build a world with its own goal rule and initial speaker assignments.

        Returns:
            The initialized world. Its bonus rule stays fixed as listeners
            are reassigned on subsequent resets.
        """
        world = World()
        # calc_rewards also accepts a world directly, independent of the cache.
        world.linear_bonus_cutoff = self.linear_cutoff
        world.dim_c = 5
        num_listeners = 4
        num_speakers = 4
        num_landmarks = 6
        world.landmark_colors = display_colors(num_landmarks)
        world.listeners = []
        for li in range(num_listeners):
            agent = Agent()
            agent.i = li
            agent.name = "agent %i" % agent.i
            agent.listener = True
            agent.collide = False
            agent.size = 0.075
            agent.silent = True
            agent.accel = 1.5
            agent.initial_mass = 1.0
            agent.max_speed = 1.0
            world.listeners.append(agent)
        world.speakers = []
        for si in range(num_speakers):
            agent = Agent()
            agent.i = si + num_listeners
            agent.name = "agent %i" % agent.i
            agent.listener = False
            agent.collide = False
            agent.size = 0.075
            agent.movable = False
            agent.accel = 1.5
            agent.initial_mass = 1.0
            agent.max_speed = 1.0
            world.speakers.append(agent)
        world.agents = world.listeners + world.speakers
        # add landmarks
        world.landmarks = [Landmark() for i in range(num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.i = i + num_listeners + num_speakers
            landmark.name = "landmark %d" % i
            landmark.collide = False
            landmark.movable = False
            landmark.size = 0.04
            landmark.color = world.landmark_colors[i]
        # make initial conditions
        self.reset_world(world)
        self.reset_cached_rewards()
        return world

    def reset_cached_rewards(self) -> None:
        """Invalidate cached pair rewards after the world changes.

        Returns:
            None: No value is returned.
        """
        self.pair_rewards = None

    def post_step(self, world: World) -> None:
        """Clear cached rewards after the shared world step.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels. Accepted for interface compatibility;
                this implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        self.reset_cached_rewards()

    def reset_world(self, world: World) -> None:
        """Initialize episode positions, velocities, communications, colors, and role-specific
        goals for this scenario.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            None: Resets positions, velocities, goals, and communications in the existing world.
        """
        listen_inds = list(range(len(world.listeners)))
        world.np_random.shuffle(listen_inds)  # randomize which listener each episode
        for i, speaker in enumerate(world.speakers):
            li = listen_inds[i]
            speaker.listen_ind = li
            speaker.goal_a = world.listeners[li]
            speaker.goal_b = world.np_random.choice(world.landmarks)
            speaker.color = np.array([0.25, 0.25, 0.25])
            world.listeners[li].color = speaker.goal_b.color + np.array([0.25, 0.25, 0.25])
            world.listeners[li].speak_ind = i

        # set random initial states
        for agent in world.agents:
            agent.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)
        for i, landmark in enumerate(world.landmarks):
            landmark.state.p_pos = world.np_random.uniform(-1, +1, world.dim_p)
            landmark.state.p_vel = np.zeros(world.dim_p)
        self.reset_cached_rewards()

    def benchmark_data(self, agent: Agent, world: World) -> float:
        """Return task-specific reward, distance, or collision diagnostics for evaluation.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            float: task-specific reward, distance, or collision diagnostics for evaluation.
        """
        # returns data for benchmarking purposes
        return self.reward(agent, world)

    @staticmethod
    def calc_rewards(world: World) -> List[float]:
        """Compute the proximity bonus and squared goal cost for each pair.

        Args:
            world: MultiSpeakerListener state with current pair assignments.

        Returns:
            Scores in speaker order. Both members receive their pair's score.
            The linear rule grants the bonus strictly inside 1.5 times the sum
            of radii. The historical rule compares squared distance to that sum
            scaled by 1.5, yielding a larger region for the bundled radii.
        """
        scores = []
        for speaker in world.speakers:
            listener, target = speaker.goal_a, speaker.goal_b
            distance_sq = np.sum(np.square(listener.state.p_pos - target.state.p_pos))
            radius = (listener.size + target.size) * 1.5
            # Square the radius only for the linear rule. The distance cost
            # and the strict comparison stay identical in both modes.
            cutoff = radius * radius if world.linear_bonus_cutoff else radius
            score = -distance_sq
            if distance_sq < cutoff:
                score += 10.0
            scores.append(score)
        return scores

    def reward(self, agent: Agent, world: World) -> float:
        """Return the cached reward for the agent's speaker/listener pair.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            float: Scenario reward computed from the current particle positions, goals,
                communication, and collision rules.
        """
        if self.pair_rewards is None:
            self.pair_rewards = self.calc_rewards(world)
        share_rews = False
        if share_rews:
            return sum(self.pair_rewards)
        if agent.listener:
            return self.pair_rewards[agent.speak_ind]
        else:
            return self.pair_rewards[agent.goal_a.speak_ind]

    @staticmethod
    def observation(agent: Agent, world: World) -> ndarray:
        """Expose speaker identity, messages, and motion to listeners; expose paired-listener
        identity and goal positions to speakers.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.

        Returns:
            ndarray: Flattened per-agent observation features in the scenario-defined ordering.
        """
        if agent.listener:
            obs = []
            # give listener index of their speaker
            obs += [agent.speak_ind == np.arange(len(world.speakers))]
            # give listener communication from its speaker
            obs += [world.speakers[agent.speak_ind].state.c]
            # give to the listener its own position/velocity,
            obs += [agent.state.p_pos, agent.state.p_vel]
            return np.concatenate(obs)
        else:  # speaker
            obs = []
            # give speaker index of their listener
            obs += [agent.listen_ind == np.arange(len(world.listeners))]
            # speaker gets position of listener and goal
            obs += [agent.goal_a.state.p_pos, agent.goal_b.state.p_pos]
            return np.concatenate(obs)
