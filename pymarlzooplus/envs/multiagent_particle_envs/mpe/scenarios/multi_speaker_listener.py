"""Multiple paired speakers and listeners navigating to assigned goals.

Scenario callbacks define task-specific reset, observation, and reward behavior for the shared
particle-world environment.
"""

import numpy as np
import seaborn as sns
from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import World, Agent, Landmark
from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import BaseScenario


class Scenario(BaseScenario):
    """Multiple paired speakers and listeners navigating to assigned goals."""

    def __init__(self):
        """Initialize the per-step speaker/listener reward cache."""
        self.pair_rewards = None

    def make_world(self):
        """Construct this scenario's agents, landmarks, communication dimensions, and physical
        settings, then reset it.
        """
        world = World()
        # set any world properties first
        world.dim_c = 5
        num_listeners = 4
        num_speakers = 4
        num_landmarks = 6
        world.landmark_colors = np.array(sns.color_palette(n_colors=num_landmarks))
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

    def reset_cached_rewards(self):
        """Invalidate cached pair rewards after the world changes."""
        self.pair_rewards = None

    def post_step(self, world):
        """Clear cached rewards after the shared world step."""
        self.reset_cached_rewards()

    def reset_world(self, world):
        """Initialize episode positions, velocities, communications, colors, and role-specific
        goals for this scenario.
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

    def benchmark_data(self, agent, world):
        """Return task-specific reward, distance, or collision diagnostics for evaluation."""
        # returns data for benchmarking purposes
        return self.reward(agent, world)

    @staticmethod
    def calc_rewards(world):
        """Compute each pair's negative squared goal distance with the configured proximity bonus."""
        rews = []
        for speaker in world.speakers:
            dist = np.sum(np.square(speaker.goal_a.state.p_pos - speaker.goal_b.state.p_pos))
            rew = -dist
            if dist < (speaker.goal_a.size + speaker.goal_b.size) * 1.5:
                rew += 10.0
            rews.append(rew)
        return rews

    def reward(self, agent, world):
        """Return the cached reward for the agent's speaker/listener pair."""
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
    def observation(agent, world):
        """Expose speaker identity, messages, and motion to listeners; expose paired-listener
        identity and goal positions to speakers.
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
