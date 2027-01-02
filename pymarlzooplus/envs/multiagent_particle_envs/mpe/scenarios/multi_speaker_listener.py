from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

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
        mpe_multi_speaker_listener_avoid_initial_bonus: Redraw layouts with
            any listener already inside its assigned goal's bonus radius.
    """

    def __init__(
        self,
        *,
        mpe_multi_speaker_listener_linear_cutoff: bool = False,
        mpe_multi_speaker_listener_avoid_initial_bonus: bool = False,
    ) -> None:
        """Select independent bonus and reset rules for this scenario.

        Args:
            mpe_multi_speaker_listener_linear_cutoff: True compares lengths.
                False keeps the original squared-distance comparison.
            mpe_multi_speaker_listener_avoid_initial_bonus: True rejects starts
                that earn a bonus under the chosen rule. False accepts every draw.

        Returns:
            None. A reward request always uses the supplied world.
        """
        self.linear_cutoff: bool = mpe_multi_speaker_listener_linear_cutoff
        self.avoid_initial_bonus: bool = mpe_multi_speaker_listener_avoid_initial_bonus
        self._scored_world: Optional[World] = None

    def make_world(self) -> World:
        """Build a world with its own goal rule and initial speaker assignments.

        Returns:
            The initialized world. Its bonus rule stays fixed as listeners
            are reassigned on subsequent resets.

        Raises:
            RuntimeError: No valid initial layout was found within the draw limit.
        """
        world = World()
        # A caller can use the same scenario to evaluate different worlds.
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
        return world

    @property
    def pair_rewards(self) -> Optional[List[float]]:
        """Read current scores for the last world passed to the reward callback.

        Returns:
            A fresh list in speaker order, or None before scoring and after
            a reset. Training only computes the full list if requested.
        """
        if self._scored_world is None:
            return None
        return self.calc_rewards(self._scored_world)

    def reset_cached_rewards(self) -> None:
        """Release the world used for the pair score diagnostic.

        Returns:
            None. The next reward request selects a world again.
        """
        self._scored_world = None

    def post_step(self, world: World) -> None:
        """Clear the pair score diagnostic after the shared world step.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels. Accepted for interface compatibility;
                this implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        self.reset_cached_rewards()

    def reset_world(self, world: World) -> None:
        """Keep the first complete layout that satisfies the selected start rule.

        Args:
            world: Supplies the random stream, entities and goal bonus rule.

        Returns:
            None. Reset clears the score diagnostic without advancing physics.

        Raises:
            RuntimeError: All 64 draws give at least one pair a starting bonus.
        """
        self.reset_cached_rewards()
        # Redraw assignments as well as positions to sample the original
        # distribution conditioned on no listener starting inside its goal.
        for _ in range(64):
            self._draw_layout(world)
            if not self.avoid_initial_bonus or not any(
                self._goal_status(speaker, world)[1] for speaker in world.speakers
            ):
                return
        raise RuntimeError("MultiSpeakerListener drew 64 layouts with an initial goal bonus")

    @staticmethod
    def _draw_layout(world: World) -> None:
        """Draw one set of partners, targets and positions in the original order.

        Args:
            world: Particle world whose random stream advances by one layout.

        Returns:
            None. Update assignments and colors and clear motion and messages in place.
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

    def benchmark_data(self, agent: Agent, world: World) -> float:
        """Report the current pair reward using the same rule as training.

        Args:
            agent: Either member of the pair.
            world: Current assignments and positions.

        Returns:
            The pair's distance cost and any applicable bonus.
        """
        return self.reward(agent, world)

    @staticmethod
    def _goal_status(speaker: Agent, world: World) -> Tuple[float, bool]:
        """Use the same strict bonus boundary during reset and scoring.

        Args:
            speaker: Pair member holding the listener and landmark references.
            world: Supplies the chosen goal bonus rule.

        Returns:
            Squared distance to the assigned target and whether the bonus applies.
        """
        listener, target = speaker.goal_a, speaker.goal_b
        distance_sq = np.sum(np.square(listener.state.p_pos - target.state.p_pos))
        radius = (listener.size + target.size) * 1.5
        # Square the radius only for the linear rule. The distance cost
        # and the strict comparison stay identical in both modes.
        cutoff = radius * radius if world.linear_bonus_cutoff else radius
        return distance_sq, bool(distance_sq < cutoff)

    @classmethod
    def _pair_reward(cls, speaker: Agent, world: World) -> float:
        """Score one listener at its assigned landmark.

        Args:
            speaker: Pair member holding the listener and landmark references.
            world: Supplies the chosen goal bonus rule.

        Returns:
            Negative squared distance plus ten strictly inside the cutoff.
        """
        distance_sq, bonus = cls._goal_status(speaker, world)
        return 10.0 - distance_sq if bonus else -distance_sq

    @classmethod
    def calc_rewards(cls, world: World) -> List[float]:
        """Compute the proximity bonus and squared goal cost for each pair.

        Args:
            world: MultiSpeakerListener state with current pair assignments.

        Returns:
            Scores in speaker order. Both members receive their pair's score.
            The linear rule grants the bonus strictly inside 1.5 times the sum
            of radii. The historical rule compares squared distance to that sum
            scaled by 1.5, yielding a larger region for the bundled radii.
        """
        return [cls._pair_reward(speaker, world) for speaker in world.speakers]

    def reward(self, agent: Agent, world: World) -> float:
        """Score the agent's pair using its current positions and assignment.

        Args:
            agent: Speaker or listener whose reward is requested.
            world: Current world, also used for subsequent ``pair_rewards`` reads.

        Returns:
            The current pair score, independent of any previous callback.
        """
        # Callers can replace the post-step hook or interleave worlds. Neither
        # case guarantees a callback that invalidates a previous step's scores.
        self._scored_world = world
        speaker = world.speakers[agent.speak_ind] if agent.listener else agent
        return self._pair_reward(speaker, world)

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
