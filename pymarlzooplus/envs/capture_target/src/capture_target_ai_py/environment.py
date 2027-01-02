# Code adapted by:
# https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/capture_target.py

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

try:
    from pymarlzooplus.envs.capture_target.src.capture_target_ai_py import rendering
except Exception as e:
    print(
        "\n#####################################################################################"
        f"\nCannot import 'rendering' from 'capture_target_ai_py' due to the following error: \n\n{e}"
        "\n\nProbably this is a problem of 'pyglet', so rendering will not work."
        "\n#####################################################################################\n"
    )
from pymarlzooplus.envs.capture_target.src.capture_target_ai_py.assets import (
    ACTIONS,
    DIRECTION,
    TRANSLATION_TABLE,
)
from pymarlzooplus.envs.multiagentenv import checked_discrete_actions
from pymarlzooplus.utils.environments.task_settings import validate_capture_probabilities

if TYPE_CHECKING:
    from numpy import ndarray


class CaptureTarget(gym.Env):
    """Cooperative capture task on a wrapping grid with noisy transitions and target flicker.

    Args:
        n_target (int): Number of moving targets present in the environment.
        n_agent (int): Number of agents represented by the joint input or environment.
        grid_dim (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
            ordering used by this operation.
        terminate_step (int): Step or episode counter used by the rollout, state, or
            stopping rule. Defaults to ``60``.
        intermediate_r (bool): Whether to award intermediate distance-based rewards before
            successful capture. Defaults to ``False``.
        target_flick_prob (float): Probability that the target is omitted from a partial
            observation. Defaults to ``0.3``.
        obs_one_hot (bool): Whether discrete observation features are encoded as one-hot
            vectors. Defaults to ``False``.
        tgt_avoid_agent: Escape from pursuers when True, move randomly when False.
        tgt_trans_noise (float): Probability or magnitude of the configured transition or
            observation noise. Defaults to ``0.0``.
        agent_trans_noise (float): Probability or magnitude of the configured transition or
            observation noise. Defaults to ``0.1``.
        avoid_initial_capture: Redraw layouts in which all agents start on their target.
        tgt_wrapped_distance: Measure escape distances across opposite board edges.
        tgt_avoid_all_agents: Score each target move by its distance to the
            nearest agent after that move. Both escape options default to False.

    Attributes:
        np_random (numpy.random.Generator): Owned stream for initial positions, movement
            noise, target decisions, observation flicker, and backend action sampling.
        viewer (Optional[rendering.Viewer]): Owned renderer, created lazily and
            released by close(). Closing preserves the task state for later reuse.
    """

    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 50}

    def __init__(
        self,
        n_target: int,
        n_agent: int,
        grid_dim: Tuple[int, int],
        terminate_step: int = 60,
        intermediate_r: bool = False,
        target_flick_prob: float = 0.3,
        obs_one_hot: bool = False,
        tgt_avoid_agent: bool = True,
        tgt_trans_noise: float = 0.0,
        agent_trans_noise: float = 0.1,
        avoid_initial_capture: bool = False,
        tgt_wrapped_distance: bool = False,
        tgt_avoid_all_agents: bool = False,
    ) -> None:
        """Initialize the configured object state and dimensions.

        Cooperative capture task on a wrapping grid with noisy transitions and target flicker.

        Args:
            n_target (int): Number of moving targets present in the environment.
            n_agent (int): Number of agents represented by the joint input or environment.
            grid_dim (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
                ordering used by this operation.
            terminate_step (int): Step or episode counter used by the rollout, state, or
                stopping rule. Defaults to ``60``.
            intermediate_r (bool): Whether to award intermediate distance-based rewards before
                successful capture. Defaults to ``False``.
            target_flick_prob (float): Probability that the target is omitted from a partial
                observation. Defaults to ``0.3``.
            obs_one_hot (bool): Whether discrete observation features are encoded as one-hot
                vectors. Defaults to ``False``.
            tgt_avoid_agent: Use the escape policy. False chooses uniformly
                among the five directions and ignores both escape options.
            tgt_trans_noise: Probability of a lateral target move in [0, 1].
            agent_trans_noise: Probability of a lateral agent move in [0, 1].
            avoid_initial_capture: True rejects starts that already satisfy
                joint capture. False accepts the first draw.
            tgt_wrapped_distance: Use the shorter displacement along each
                wrapping axis when computing Euclidean distances.
            tgt_avoid_all_agents: Maximize the minimum distance to all agents
                at each candidate cell. False tracks one currently closest agent.

        Returns:
            None: Initializes the instance in place.

        Raises:
            ValueError: A switch is not boolean or a probability is invalid.
        """

        # Establish resource ownership before task validation or allocation can fail.
        self.viewer: Optional[rendering.Viewer] = None
        validate_capture_probabilities(target_flick_prob, agent_trans_noise, tgt_trans_noise)
        if type(obs_one_hot) is not bool:
            raise ValueError("env_args.obs_one_hot must be a boolean")
        if type(tgt_avoid_agent) is not bool:
            raise ValueError("env_args.tgt_avoid_agent must be a boolean")
        if type(avoid_initial_capture) is not bool:
            raise ValueError("env_args.avoid_initial_capture must be a boolean")
        if type(tgt_wrapped_distance) is not bool:
            raise ValueError("env_args.tgt_wrapped_distance must be a boolean")
        if type(tgt_avoid_all_agents) is not bool:
            raise ValueError("env_args.tgt_avoid_all_agents must be a boolean")
        self.avoid_initial_capture: bool = avoid_initial_capture
        self.tgt_wrapped_distance: bool = tgt_wrapped_distance
        self.tgt_avoid_all_agents: bool = tgt_avoid_all_agents

        # env generic settings
        self.n_target = n_target
        self.n_agent = n_agent
        self.multi_task = self.n_target != 1
        self.intermediate_reward = intermediate_r
        self.terminate_step = terminate_step

        # dimensions
        self.x_len, self.y_len = grid_dim
        self.x_mean, self.y_mean = np.mean(np.arange(self.x_len)), np.mean(np.arange(self.y_len))

        # probabilities
        self.target_flick_prob = target_flick_prob
        self.tgt_avoid_agent = tgt_avoid_agent
        self.tgt_trans_noise = tgt_trans_noise
        self.agent_trans_noise = agent_trans_noise

        ## Define the action space
        self.n_action = [len(TRANSLATION_TABLE)] * self.n_agent
        # Check that all agents have the same action space
        for i in range(self.n_agent):
            assert self.n_action[i] == self.n_action[0]
        self.action_space = spaces.MultiDiscrete(self.n_action)

        # Each row contains exactly two positions, the observer and the target.
        width = self.x_len * self.y_len if obs_one_hot else len(grid_dim)
        self.obs_size = [2 * width] * self.n_agent
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.n_agent, self.obs_size[0]), dtype=np.float64
        )

        assert self.n_target == 1 and self.n_agent > 1

        self.obs_one_hot = obs_one_hot

        # All task randomness shares this stream; explicit reseeding restarts it.
        self._seed = 1  # Default seed
        self.np_random, self._seed = seeding.np_random(self._seed)

    def seed(self, seed: Optional[int] = None) -> Optional[int]:
        """Restart the owned random stream when a seed is supplied.

        Reseeding affects subsequent resets, movement noise, target decisions,
        observation flicker, and backend action samples without changing current positions.

        Args:
            seed (Optional[int]): Explicit seed to restart the stream. ``None`` leaves
                the existing generator and its current position unchanged.

        Returns:
            Optional[int]: Stored seed; construction initializes it to one.
        """
        if seed is not None:
            self.np_random, self._seed = seeding.np_random(seed)

        return self._seed

    def action_space_sample(self, idx: int) -> int:
        """Sample a discrete action for the requested action-space index using the environment
        generator.

        Args:
            idx (int): Zero-based entry or graph-node index in the corresponding collection.

        Returns:
            int: Discrete action sampled for the requested entity action space.
        """
        return self.np_random.integers(self.n_action[idx])

    def action_space_batch_sample(self, idx: int) -> ndarray:
        """Sample one discrete action per agent from the requested action-space range.

        Args:
            idx (int): Zero-based entry or graph-node index in the corresponding collection.

        Returns:
            ndarray: One sampled discrete action index per entity in the requested batch.
        """
        return self.np_random.integers(self.n_action[idx], size=self.n_agent)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
        debug: bool = False,
    ) -> Tuple[ndarray, Dict[str, Any]]:
        """Sample initial agent/target positions, reset the horizon counter, and return
        observations and empty info.

        Args:
            seed (Optional[int]): Explicit seed to restart all task randomness before
                sampling positions and observations. ``None`` continues the current stream.
            options (Optional[Dict[str, Any]]): Named configuration values passed to the
                selected component; supported keys depend on that component. Defaults to
                ``None``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            Tuple[ndarray, Dict[str, Any]]: Tuple containing ``obs``, ``{}`` in that order.

        Raises:
            RuntimeError: All 64 draws already satisfy the joint capture rule.
        """

        assert options is None

        if seed is not None:
            self.seed(seed)

        self.step_n = 0
        self.visited = np.zeros(self.n_target)

        for _ in range(64):
            self.target_positions = np.stack([self.rand_position() for _ in range(self.n_target)])
            self.agent_positions = np.stack([self.rand_position() for _ in range(self.n_agent)])
            assert self.target_positions.shape == (self.n_target, 2)
            accepted = not self.avoid_initial_capture or not self.target_captured()
            # Observation flicker shares the position stream. Consume it even on
            # rejected draws to match consecutive unfiltered resets exactly.
            obs = self.get_obs(debug and accepted)
            if accepted:
                break
        else:
            raise RuntimeError("CaptureTarget drew 64 layouts with the target already captured")

        if debug:
            self.render()

        # Dictionary returned just for compatibility with gymnasium
        return obs, {}

    def step(
        self, actions: Union[int, Sequence[int], ndarray], debug: bool = False
    ) -> Tuple[ndarray, List[float], int, List[bool], Dict[str, Any]]:
        """Move agents, then move uncaptured targets, and return shared capture rewards.

        Targets either move randomly or choose evasive moves. Capture is a terminal
        state; the external interaction budget produces per-agent truncation flags.
        Both flags may be set when capture occurs on the last allowed transition.

        Args:
            actions: One discrete direction index per agent in policy order.
                A trailing singleton axis is allowed.
            debug: Render the resulting state and print actions. When the agents
                catch the target before its turn, report the capture directly.

        Returns:
            Tuple[ndarray, List[float], int, List[bool], Dict[str, Any]]: Tuple containing
                final observations, per-agent capture rewards, capture termination,
                per-agent external-budget truncation, and diagnostics in that order.

        Raises:
            ValueError: The joint action is invalid. No step is spent and
                positions and the random stream are unchanged.
        """
        actions = checked_discrete_actions(actions, self.n_agent, len(TRANSLATION_TABLE))
        self.step_n += 1

        self.agent_positions = self.move(
            self.agent_positions, actions, noise=self.agent_trans_noise
        )

        target_directions: Optional[ndarray] = None
        if not self.target_captured():
            if not self.tgt_avoid_agent:
                target_directions = self.np_random.integers(
                    len(TRANSLATION_TABLE), size=self.n_target
                )
            else:
                target_directions = self.get_tgt_moves()
            self.target_positions = self.move(
                self.target_positions, target_directions, noise=self.tgt_trans_noise
            )

        won = self.target_captured()

        r = float(won)

        if debug:
            self.render()
            print(" ")
            print("Actions list:")
            if target_directions is None:
                print("Target captured before moving")
            else:
                print("Target  \t action \t\t{}".format(ACTIONS[target_directions[0]]))
            print(" ")
            print("Agent_0 \t action \t\t{}".format(ACTIONS[actions[0]]))
            print(" ")
            print("Agent_1 \t action \t\t{}".format(ACTIONS[actions[1]]))

        return (
            self.get_obs(debug),
            [r] * self.n_agent,
            int(won),
            [self.step_n >= self.terminate_step] * self.n_agent,
            {},
        )

    def get_obs(self, debug: bool = False) -> ndarray:
        """Concatenate each agent's location with normalized or one-hot target-location features.

        Apply target flicker after encoding. A hidden target has an all-zero
        one-hot vector or a pair of negative coordinates.

        Args:
            debug: Print each agent's location and the target coordinates it
                observes. Hidden targets display [-1, -1] in both encodings.

        Returns:
            ndarray: Concatenate each agent's location with normalized or one-hot
                target-location features.
        """
        if self.obs_one_hot:
            agt_pos_obs = self.one_hot_positions(self.agent_positions)
            tgt_pos_obs = self.one_hot_positions(self.target_positions)
        else:
            agt_pos_obs = self.normalize_positions(self.agent_positions)
            tgt_pos_obs = self.normalize_positions(self.target_positions)

            if self.n_agent > 1 and self.n_target == 1:
                tgt_pos_obs = np.tile(tgt_pos_obs, (self.n_agent, 1))

        # Flicker affects perception only; capture and evasive movement continue
        # to use the true target coordinates.
        tgt_pos_obs = self.flick(tgt_pos_obs, prob=self.target_flick_prob)

        if debug:
            print("Observations list:")
            missing = 0.0 if self.obs_one_hot else -1.0
            for i in range(self.n_agent):
                print("Agent_" + str(i) + " \t self_loc  \t\t{}".format(self.agent_positions[i]))
                print(
                    "          "
                    + " \t tgt_loc  \t\t{}".format(
                        self.target_positions[0]
                        if not np.all(tgt_pos_obs[i] == missing)
                        else np.array([-1, -1])
                    )
                )

        return np.concatenate([agt_pos_obs, tgt_pos_obs], axis=1)

    #################################################################################################
    # Helper functions

    def get_tgt_moves(self, single: bool = True) -> ndarray:
        """Choose an escape direction after the agents finish moving.

        Args:
            single: True uses the configured escape policy. Explicit False
                retains the alternative sum of distances to the first two
                agents. Both use the selected distance metric.

        Returns:
            One direction index in a shape-(1,) array. The environment
            generator chooses uniformly among tied maxima. Movement noise
            is applied later by move().

        Raises:
            AssertionError: The board does not contain exactly one target.
        """
        assert self.target_positions.shape[0] == 1
        moves = self.wrap_positions(DIRECTION + self.target_positions)

        # Compare every agent to every candidate along the two board axes.
        # The shorter offset can cross a different edge on each axis.
        offsets = np.abs(self.agent_positions[:, None, :] - moves[None, :, :])
        if self.tgt_wrapped_distance:
            offsets = np.minimum(offsets, np.array([self.x_len, self.y_len]) - offsets)
        distances = np.linalg.norm(offsets, axis=2)
        if not single:
            scores = distances[0] + distances[1]
        elif self.tgt_avoid_all_agents:
            scores = distances.min(axis=0)
        else:
            # The last candidate is STAY. Its column identifies the nearest
            # agent before the target moves, retaining the original tie order.
            closest = distances[:, -1].argmin()
            scores = distances[closest]
        return self.np_random.choice(np.flatnonzero(scores == scores.max()), size=1)

    def move(
        self, positions: Sequence[Tuple[int, int]], directions: Sequence[int], noise: float = 0.0
    ) -> ndarray:
        """Apply noisy direction translations to positions and wrap the results across grid
        boundaries.

        Args:
            positions (Sequence[Tuple[int, int]]): Ordered collection of grid coordinates used
                as starts, goals, or feature locations.
            directions (Sequence[int]): Movement-direction indices selected for the entities
                being advanced.
            noise (float): Probability or magnitude of the configured transition or observation
                noise. Defaults to ``0.0``.

        Returns:
            ndarray: Apply noisy direction translations to positions and wrap the results across
                grid boundaries.
        """
        translations = np.stack([self.translation(d, noise=noise) for d in directions])
        positions += translations
        return self.wrap_positions(positions)

    def target_captured(self) -> bool:
        """Return whether every agent occupies its corresponding target location.

        Returns:
            bool: whether every agent occupies its corresponding target location.
        """
        return all(
            np.array_equal(a, t)
            for a, t in zip(self.agent_positions, self.respective_target_positions)
        )

    @property
    def respective_target_positions(self) -> Union[ndarray, Iterator[ndarray]]:
        """Pair agents with separate targets or repeat the single shared target position.

        Returns:
            Union[ndarray, Iterator[ndarray]]: Pair agents with separate targets or repeat the
                single shared target position.
        """
        if self.multi_task:
            return self.target_positions
        else:
            return (self.target_positions[0] for _ in range(self.n_agent))

    def rand_position(self) -> ndarray:
        """Sample an integer (x, y) coordinate inside the grid.

        Returns:
            ndarray: Sample an integer (x, y) coordinate inside the grid.
        """
        return np.array([self.np_random.integers(self.x_len), self.np_random.integers(self.y_len)])

    def translation(self, direction: int, noise: float = 0.1) -> ndarray:
        """Sample a displacement from the environment's owned random stream.

        Both agent and target movement use this sampler. Each call consumes a draw,
        including stationary actions and zero noise, so replay requires the same
        sequence of simulator calls as well as the same seed.

        Args:
            direction (int): Action index selecting north, south, west, east, or stay.
            noise (float): Total probability of an unintended lateral move, in [0, 1].
                Each side receives ``noise / 2`` and the intended move receives
                ``1 - noise``. All three outcomes for stay are zero displacement.

        Returns:
            ndarray: Integer (x, y) displacement with shape (2,), borrowed from the
                translation table. Callers must not mutate it.
        """
        return TRANSLATION_TABLE[direction][
            self.np_random.choice(3, p=[noise / 2, 1 - noise, noise / 2])
        ]

    def flick(self, N: ndarray, prob: float = 0.3) -> ndarray:
        """Randomly hide encoded target features using the representation's missing-observation
        convention.

        Args:
            N (ndarray): Target-feature rows to mask; the first axis selects independent
                visibility samples.
            prob (float): Probability of suppressing an entity in the flickering observation.
                Defaults to ``0.3``.

        Returns:
            ndarray: Randomly hide encoded target features using the representation's
                missing-observation convention.
        """
        mask = self.np_random.random(N.shape[0]).reshape(N.shape[0], -1) > prob
        if self.obs_one_hot:
            return N * mask
        else:
            flicker = np.stack([np.array([-1, -1]) for _ in range(N.shape[0])])
        return N * mask + flicker * np.logical_not(mask)

    def normalize_positions(self, positions: Union[Sequence[Tuple[int, int]], ndarray]) -> ndarray:
        """Scale each coordinate by the midpoint of its grid axis.

        Args:
            positions: An (entities, 2) array of integer grid coordinates.

        Returns:
            Floating-point coordinates in [0, 2]. A one-cell axis has only
            coordinate zero, so a unit divisor keeps it at zero.
        """
        scale = (self.x_mean or 1.0, self.y_mean or 1.0)
        return np.asarray(positions) / scale

    def one_hot_positions(self, positions: Sequence[Tuple[int, int]]) -> ndarray:
        """Encode positions as one-hot grid-location observations.

        Args:
            positions (Sequence[Tuple[int, int]]): Ordered collection of grid coordinates used
                as starts, goals, or feature locations.

        Returns:
            ndarray: Encode positions as one-hot grid-location observations.
        """
        one_hot_vector = np.zeros((self.n_agent, self.x_len * self.y_len))
        coordinates = np.asarray(positions)
        index = coordinates[:, 1] * self.x_len + coordinates[:, 0]
        one_hot_vector[np.arange(self.n_agent), index] = 1
        return one_hot_vector

    def wrap_positions(self, positions: Sequence[Tuple[int, int]]) -> ndarray:
        """Wrap x and y coordinates modulo the corresponding grid dimensions.

        Args:
            positions (Sequence[Tuple[int, int]]): Ordered collection of grid coordinates used
                as starts, goals, or feature locations.

        Returns:
            ndarray: Wrap x and y coordinates modulo the corresponding grid dimensions.
        """
        # fix translations which moved positions out of bound.
        X, Y = np.split(positions, 2, axis=1)
        return np.concatenate([X % self.x_len, Y % self.y_len], axis=1)

    def close(self) -> None:
        """Release this environment's viewer before Python tears down OpenGL.

        Returns:
            None: Closes any existing window and clears the viewer reference.
                Safe before the first render, after partial initialization, and
                when called repeatedly through Gymnasium/PyMARL wrappers.

        Raises:
            BaseException: Viewer cleanup errors propagate; the reference remains
                available for retry. A later render can create a fresh viewer
                after successful closure without changing the environment state.
        """
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def render(self, mode: str = "human") -> Union[ndarray, bool]:
        """Lazily create the viewer and render the current world, optionally returning RGB pixels.

        Args:
            mode (str): Operation or rendering mode selected by the caller. Defaults to
                ``'human'``.

        Returns:
            Union[ndarray, bool]: RGB image array in rgb_array mode; otherwise the viewer
                open-state flag after drawing the frame.
        """

        screen_width = 8 * 100
        screen_height = 8 * 100

        scale = 8 / self.y_len

        agent_size = 40.0
        agent_in_size = 35.0
        agent_clrs = [((0.15, 0.15, 0.65), (0.0, 0.4, 0.8)), ((0.15, 0.65, 0.15), (0.0, 0.8, 0.4))]

        target_l = 80.0
        target_w = 26.0
        target_in_l = 70.0
        target_in_w = 16.0
        target_clrs = ((0.65, 0.15, 0.15), (1.0, 0.5, 0.5))

        if self.viewer is None:
            self.viewer = rendering.Viewer(screen_width, screen_height)

            # -------------------draw agents
            self.render_agents = []
            # agent_clrs = [(0.0,153.0/255.0,0.0), (0.0,0.0,153.0/255.0)]
            for i in range(self.n_agent):
                agent = rendering.make_circle(radius=agent_size * scale)
                agent.set_color(*agent_clrs[i][0])
                agent_trans = rendering.Transform(
                    translation=(
                        (self.agent_positions[i][0] + 0.5) * 100 * scale,
                        (self.agent_positions[i][1] + 0.5) * 100 * scale,
                    )
                )
                agent.add_attr(agent_trans)
                self.render_agents.append(agent_trans)
                self.viewer.add_geom(agent)

            # -------------------draw agents contours
            for i in range(self.n_agent):
                agent = rendering.make_circle(radius=agent_in_size * scale)
                agent.set_color(*agent_clrs[i][1])
                agent_trans = rendering.Transform(
                    translation=(
                        (self.agent_positions[i][0] + 0.5) * 100 * scale,
                        (self.agent_positions[i][1] + 0.5) * 100 * scale,
                    )
                )
                agent.add_attr(agent_trans)
                self.render_agents.append(agent_trans)
                self.viewer.add_geom(agent)

            # -------------------draw target
            tgt_l = rendering.FilledPolygon(
                [
                    (-target_w / 2.0 * scale, -target_l / 2.0 * scale),
                    (-target_w / 2.0 * scale, target_l / 2.0 * scale),
                    (target_w / 2.0 * scale, target_l / 2.0 * scale),
                    (target_w / 2.0 * scale, -target_l / 2.0 * scale),
                ]
            )
            tgt_l.set_color(*target_clrs[0])
            self.tgt_l_trans = rendering.Transform(
                translation=tuple((self.target_positions[0] + 0.5) * 100 * scale),
                rotation=np.pi / 4,
            )
            tgt_l.add_attr(self.tgt_l_trans)
            self.viewer.add_geom(tgt_l)

            tgt_r = rendering.FilledPolygon(
                [
                    (-target_w / 2.0 * scale, -target_l / 2.0 * scale),
                    (-target_w / 2.0 * scale, target_l / 2.0 * scale),
                    (target_w / 2.0 * scale, target_l / 2.0 * scale),
                    (target_w / 2.0 * scale, -target_l / 2.0 * scale),
                ]
            )
            tgt_r.set_color(*target_clrs[0])
            self.tgt_r_trans = rendering.Transform(
                translation=tuple((self.target_positions[0] + 0.5) * 100 * scale),
                rotation=-np.pi / 4,
            )
            tgt_r.add_attr(self.tgt_r_trans)
            self.viewer.add_geom(tgt_r)

            # -------------------draw target----contours
            tgt_l = rendering.FilledPolygon(
                [
                    (-target_in_w / 2.0 * scale, -target_in_l / 2.0 * scale),
                    (-target_in_w / 2.0 * scale, target_in_l / 2.0 * scale),
                    (target_in_w / 2.0 * scale, target_in_l / 2.0 * scale),
                    (target_in_w / 2.0 * scale, -target_in_l / 2.0 * scale),
                ]
            )
            tgt_l.set_color(*target_clrs[1])
            self.tgt_lc_trans = rendering.Transform(
                translation=tuple((self.target_positions[0] + 0.5) * 100 * scale),
                rotation=np.pi / 4,
            )
            tgt_l.add_attr(self.tgt_lc_trans)
            self.viewer.add_geom(tgt_l)

            tgt_r = rendering.FilledPolygon(
                [
                    (-target_in_w / 2.0 * scale, -target_in_l / 2.0 * scale),
                    (-target_in_w / 2.0 * scale, target_in_l / 2.0 * scale),
                    (target_in_w / 2.0 * scale, target_in_l / 2.0 * scale),
                    (target_in_w / 2.0 * scale, -target_in_l / 2.0 * scale),
                ]
            )
            tgt_r.set_color(*target_clrs[1])
            self.tgt_rc_trans = rendering.Transform(
                translation=tuple((self.target_positions[0] + 0.5) * 100 * scale),
                rotation=-np.pi / 4,
            )
            tgt_r.add_attr(self.tgt_rc_trans)
            self.viewer.add_geom(tgt_r)

            # -------------------draw line-----------------
            for l in range(1, self.y_len):
                line = rendering.Line((0.0, l * 100 * scale), (screen_width, l * 100 * scale))
                line.linewidth.stroke = 4
                line.set_color(0.50, 0.50, 0.50)
                self.viewer.add_geom(line)

            for l in range(1, self.y_len):
                line = rendering.Line((l * 100 * scale, 0.0), (l * 100 * scale, screen_width))
                line.linewidth.stroke = 4
                line.set_color(0.50, 0.50, 0.50)
                self.viewer.add_geom(line)

        self.tgt_l_trans.set_translation(
            (self.target_positions[0][0] + 0.5) * 100 * scale,
            (self.target_positions[0][1] + 0.5) * 100 * scale,
        )
        self.tgt_r_trans.set_translation(
            (self.target_positions[0][0] + 0.5) * 100 * scale,
            (self.target_positions[0][1] + 0.5) * 100 * scale,
        )
        self.tgt_lc_trans.set_translation(
            (self.target_positions[0][0] + 0.5) * 100 * scale,
            (self.target_positions[0][1] + 0.5) * 100 * scale,
        )
        self.tgt_rc_trans.set_translation(
            (self.target_positions[0][0] + 0.5) * 100 * scale,
            (self.target_positions[0][1] + 0.5) * 100 * scale,
        )

        for i in range(self.n_agent):
            self.render_agents[i].set_translation(
                (self.agent_positions[i][0] + 0.5) * 100 * scale,
                (self.agent_positions[i][1] + 0.5) * 100 * scale,
            )
        for i in range(self.n_agent):
            self.render_agents[i + 2].set_translation(
                (self.agent_positions[i][0] + 0.5) * 100 * scale,
                (self.agent_positions[i][1] + 0.5) * 100 * scale,
            )

        return self.viewer.render(return_rgb_array=mode == "rgb_array")
