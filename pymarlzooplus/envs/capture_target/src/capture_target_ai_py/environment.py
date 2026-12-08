"""Code adapted by:
https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/capture_target.py

Toroidal pursuit dynamics with noisy movement and intermittently visible target observations.
"""

import numpy as np
import gymnasium as gym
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
    TRANSLATION_TABLE,
    ACTIONS,
    DIRECTION,
)


class CaptureTarget(gym.Env):
    """Cooperative capture task on a wrapping grid with noisy transitions and target flicker."""

    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 50}

    def __init__(
        self,
        n_target,
        n_agent,
        grid_dim,
        terminate_step=60,
        intermediate_r=False,
        target_flick_prob=0.3,
        obs_one_hot=False,
        tgt_avoid_agent=True,
        tgt_trans_noise=0.0,
        agent_trans_noise=0.1,
    ):
        """Initialize the configured object state and dimensions.

        Cooperative capture task on a wrapping grid with noisy transitions and target flicker.
        """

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
        self.action_space = spaces.Discrete(self.n_action[0])

        ## Define the observation space
        if obs_one_hot:
            self.obs_size = [
                self.x_len * self.y_len * self.n_agent
            ] * self.n_agent  # agent position and target position
        else:
            self.obs_size = [
                len(grid_dim) * self.n_agent
            ] * self.n_agent  # agent position and target position
        # Check that all agents have the same observation space
        for i in range(self.n_agent):
            assert self.obs_size[i] == self.obs_size[0]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_size[0],), dtype=np.float32
        )

        assert self.n_target == 1 and self.n_agent > 1

        self.obs_one_hot = obs_one_hot
        self.viewer = None

        # Create the seed object to control the randomness of the environment reset()
        self._seed = 1  # Default seed
        self.np_random, self._seed = seeding.np_random(self._seed)

    def seed(self, seed=None):
        """Initialize the environment's random generator from the optional seed."""
        if seed is not None:
            self.np_random, self._seed = seeding.np_random(seed)

        return self._seed

    def action_space_sample(self, idx):
        """Sample a discrete action for the requested action-space index using the environment
        generator.
        """
        return self.np_random.integers(self.n_action[idx])

    def action_space_batch_sample(self, idx):
        """Sample one discrete action per agent from the requested action-space range."""
        return self.np_random.integers(self.n_action[idx], size=self.n_agent)

    def reset(self, seed=None, options=None, debug=False):
        """Sample initial agent/target positions, reset the horizon counter, and return
        observations and empty info.
        """

        assert options is None

        if seed is not None:
            self.seed(seed)

        self.step_n = 0
        self.visited = np.zeros(self.n_target)

        # "game state" is really just the positions of all players and targets
        self.target_positions = np.stack([self.rand_position() for _ in range(self.n_target)])
        self.agent_positions = np.stack([self.rand_position() for _ in range(self.n_agent)])
        assert self.target_positions.shape == (self.n_target, 2)

        obs = self.get_obs(debug)

        if debug:
            self.render()

        # Dictionary returned just for compatibility with gymnasium
        return obs, {}

    def step(self, actions, debug=False):
        """Move agents, then move uncaptured targets, and return shared capture rewards.

        Targets either move randomly or choose evasive moves. Completion is reported on capture
        or the step limit; the Gymnasium truncation list retains the existing false
        placeholders.
        """
        self.step_n += 1
        assert len(actions) == self.n_agent

        self.agent_positions = self.move(
            self.agent_positions, actions, noise=self.agent_trans_noise
        )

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
            print("Target  \t action \t\t{}".format(ACTIONS[target_directions[0]]))
            print(" ")
            print("Agent_0 \t action \t\t{}".format(ACTIONS[actions[0]]))
            print(" ")
            print("Agent_1 \t action \t\t{}".format(ACTIONS[actions[1]]))

        return (
            self.get_obs(debug),
            [r] * self.n_agent,
            int(won or self.step_n >= self.terminate_step),
            [False] * self.n_agent,  # Truncated just for compatibility with gymnasium
            {},
        )

    def get_obs(self, debug=False):
        """Concatenate each agent's location with normalized or one-hot target-location features.

        Apply target flicker after encoding so observations can hide target positions without
        changing the underlying world state.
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
            for i in range(self.n_agent):
                print("Agent_" + str(i) + " \t self_loc  \t\t{}".format(self.agent_positions[i]))
                print(
                    "          "
                    + " \t tgt_loc  \t\t{}".format(
                        self.target_positions[0]
                        if not all(tgt_pos_obs[i] == -1.0)
                        else np.array([-1, -1])
                    )
                )

        return np.concatenate([agt_pos_obs, tgt_pos_obs], axis=1)

    #################################################################################################
    # Helper functions

    def get_tgt_moves(self, single=True):
        """Choose a legal wrapping-grid move maximizing distance from the closest agent or the
        two-agent distance sum.
        """
        assert self.target_positions.shape[0] == 1
        moves = self.wrap_positions(DIRECTION + self.target_positions)
        if single:
            cl_agt_idx = np.linalg.norm(
                self.agent_positions - self.target_positions, axis=1
            ).argmin()
            h = np.linalg.norm(self.agent_positions[cl_agt_idx] - moves, axis=1)
        else:
            h_0 = np.linalg.norm(self.agent_positions[0] - moves, axis=1)
            h_1 = np.linalg.norm(self.agent_positions[1] - moves, axis=1)
            h = h_0 + h_1
        return self.np_random.choice(np.where(h == h.max())[0], size=1)

    def move(self, positions, directions, noise=0.0):
        """Apply noisy direction translations to positions and wrap the results across grid
        boundaries.
        """
        translations = np.stack([self.translation(d, noise=noise) for d in directions])
        positions += translations
        return self.wrap_positions(positions)

    def target_captured(self):
        """Return whether every agent occupies its corresponding target location."""
        return all(
            np.array_equal(a, t)
            for a, t in zip(self.agent_positions, self.respective_target_positions)
        )

    @property
    def respective_target_positions(self):
        """Pair agents with separate targets or repeat the single shared target position."""
        if self.multi_task:
            return self.target_positions
        else:
            return (self.target_positions[0] for _ in range(self.n_agent))

    def rand_position(self):
        """Sample an integer (x, y) coordinate inside the grid."""
        return np.array([self.np_random.integers(self.x_len), self.np_random.integers(self.y_len)])

    @staticmethod
    def translation(direction, noise=0.1):
        """Sample the intended or neighboring direction displacement using the configured
        transition noise.
        """
        return TRANSLATION_TABLE[direction][
            np.random.choice(3, p=[noise / 2, 1 - noise, noise / 2])
        ]

    def flick(self, N, prob=0.3):
        """Randomly hide encoded target features using the representation's missing-observation
        convention.
        """
        mask = self.np_random.random(N.shape[0]).reshape(N.shape[0], -1) > prob
        if self.obs_one_hot:
            return N * mask
        else:
            flicker = np.stack([np.array([-1, -1]) for _ in range(N.shape[0])])
        return N * mask + flicker * np.logical_not(mask)

    def normalize_positions(self, positions):
        """Center and scale positions by the grid midpoint for vector observations."""
        X, Y = np.split(positions, 2, axis=1)
        return np.concatenate([X / self.x_mean, Y / self.y_mean], axis=1)

    def one_hot_positions(self, positions):
        """Encode positions as one-hot grid-location observations."""
        one_hot_vector = np.zeros((self.n_agent, self.x_len * self.y_len))
        index = positions[:, 1] * self.y_len + positions[:, 0]
        one_hot_vector[np.arange(self.n_agent), index] = 1
        return one_hot_vector

    def wrap_positions(self, positions):
        """Wrap x and y coordinates modulo the corresponding grid dimensions."""
        # fix translations which moved positions out of bound.
        X, Y = np.split(positions, 2, axis=1)
        return np.concatenate([X % self.x_len, Y % self.y_len], axis=1)

    def render(self, mode="human"):
        """Lazily create the viewer and render the current world, optionally returning RGB pixels."""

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
