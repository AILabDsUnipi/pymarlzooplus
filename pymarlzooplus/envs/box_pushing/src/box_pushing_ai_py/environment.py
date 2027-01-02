# Code adapted by:
# https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/box_pushing.py

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

try:
    from pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py import rendering
except Exception as e:
    print(
        "\n#####################################################################################"
        f"\nCannot import 'rendering' from 'box_pushing_ai_py' due to the following error: \n\n{e}"
        "\n\nProbably this is a problem of 'pyglet', so rendering will not work."
        "\n#####################################################################################\n"
    )
from pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py.assets import (
    ACTIONS,
    DIRECTION,
    Agent,
    Box,
)
from pymarlzooplus.envs.multiagentenv import checked_discrete_actions

if TYPE_CHECKING:
    from numpy import ndarray


class BoxPushing(gym.Env):
    """Cooperative task where two agents push small boxes independently or a large box together.

    Args:
        n_agent (int): Number of agents represented by the joint input or environment.
        grid_dim (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
            ordering used by this operation.
        terminate_step (int): Step or episode counter used by the rollout, state, or
            stopping rule. Defaults to ``60``.
        random_init (bool): Whether to randomize the corresponding initial layout or player
            state. Defaults to ``True``.
        observe_initial_cell: Show the cell ahead at reset. The default supplies
            the original empty indicator to both agents.
        avoid_initial_overlap: Redraw random starts until the two agents
            occupy distinct cells free of boxes. Fixed layouts stay unchanged.
        simultaneous_moves: Resolve both moves against the starting box
            positions for each step. By default agent zero moves first.
        args (Any): Additional positional arguments forwarded to the wrapped implementation.
            Accepted for interface compatibility; this implementation does not read it
            directly.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder. Accepted for interface compatibility; this implementation
            does not read it directly.

    Attributes:
        viewer (Optional[rendering.Viewer]): Owned renderer, created lazily and
            released by close(). Closing preserves the task state for later reuse.
        np_random (np.random.Generator): Owned stream for random layouts and backend action
            sampling. Initialized before the first agents are created, using default seed 1.
        _seed (int): Seed that initialized the current stream; querying it does not rewind it.
    """

    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 50}

    def __init__(
        self,
        n_agent: int,
        grid_dim: Tuple[int, int],
        terminate_step: int = 60,
        random_init: bool = True,
        *args: Any,
        observe_initial_cell: bool = False,
        avoid_initial_overlap: bool = False,
        simultaneous_moves: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the configured object state and dimensions.

        The environment owns its random stream from construction onward. The default seed
        controls the first agent layout; a later explicit seed restarts subsequent sampling.

        Args:
            n_agent (int): Number of agents represented by the joint input or environment.
            grid_dim (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
                ordering used by this operation.
            terminate_step (int): Step or episode counter used by the rollout, state, or
                stopping rule. Defaults to ``60``.
            random_init (bool): Whether to randomize the corresponding initial layout or player
                state. Defaults to ``True``.
            observe_initial_cell: Use the normal cell sensor before the first
                action. False keeps the original empty indicator at reset.
            avoid_initial_overlap: Redraw overlapping random layouts using the
                same seeded stream. False accepts the first layout.
            simultaneous_moves: Delay small box pushes until both agents have
                acted. False lets the second agent see the first agent's push.
            args (Any): Additional positional arguments forwarded to the wrapped implementation.
                Accepted for interface compatibility; this implementation does not read it
                directly.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            None: Initializes the instance in place.

        Raises:
            ValueError: A reset or movement option is not a boolean.
            RuntimeError: No clear random layout was drawn in 64 attempts.
        """

        # Establish resource ownership before task validation or allocation can fail.
        self.viewer: Optional[rendering.Viewer] = None
        if type(random_init) is not bool:
            raise ValueError("env_args.random_init must be a boolean")
        if type(observe_initial_cell) is not bool:
            raise ValueError("env_args.observe_initial_cell must be a boolean")
        if type(avoid_initial_overlap) is not bool:
            raise ValueError("env_args.avoid_initial_overlap must be a boolean")
        if type(simultaneous_moves) is not bool:
            raise ValueError("env_args.simultaneous_moves must be a boolean")
        self.observe_initial_cell: bool = observe_initial_cell
        self.avoid_initial_overlap: bool = avoid_initial_overlap
        self.simultaneous_moves: bool = simultaneous_moves
        self.n_agent = n_agent

        # "move forward, turn left, turn right, stay"
        # Gymnasium samples joint actions. The PyMARL wrapper reads per-agent widths.
        self.action_space = spaces.Tuple(tuple(spaces.Discrete(4) for _ in range(n_agent)))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_agent, 5), dtype=np.float64)

        self.xlen, self.ylen = grid_dim

        self.random_init = random_init

        # Initialize before create_agents so construction and reset use the same owned stream.
        self._seed: int = 1  # Default seed, retained until the caller explicitly changes it.
        self.np_random, self._seed = seeding.np_random(self._seed)

        self.create_boxes()
        self.create_agents()

        self.terminate_step = terminate_step
        self.pushing_big_box = False

        self.single_small_box = 0.0
        self.both_small_box = 0.0
        self.big_box = 0.0

    def seed(self, seed: Optional[int] = None) -> int:
        """Restart the owned random stream when a seed is supplied, or report its current seed.

        Args:
            seed (Optional[int]): Nonnegative integer that restarts layout and backend-action
                sampling. None preserves the current stream and its position. Defaults to None.

        Returns:
            int: Seed that initialized the current stream. Existing agents and boxes are
                unchanged until reset; NumPy's global generator is never modified.

        Raises:
            gym.error.Error: The supplied seed is not a nonnegative Python integer.
        """
        if seed is not None:
            self.np_random, self._seed = seeding.np_random(seed)
        return self._seed

    @property
    def obs_size(self) -> List[Any]:
        """Return the local observation width for the two agents.

        Returns:
            List[Any]: the local observation width for the two agents.
        """
        return [self.observation_space.shape[1]] * self.n_agent

    @property
    def n_action(self) -> List[Any]:
        """Return the action count for each agent.

        Returns:
            List[Any]: the action count for each agent.
        """
        return [a.n for a in self.action_spaces]

    def action_space_sample(self, i: int) -> int:
        """Sample a discrete action index from the environment's owned random stream.

        Args:
            i (int): Zero-based agent index selecting its discrete action space.

        Returns:
            int: Legal action index for the selected agent. Sampling advances the same stream
                used by random layouts, so replaying a seed also requires the same call order.
        """
        return int(self.np_random.integers(self.action_spaces[i].n))

    @property
    def action_spaces(self) -> List[Any]:
        """Return the discrete action space for each agent.

        Returns:
            List[Any]: the discrete action space for each agent.
        """
        return list(self.action_space.spaces)

    def create_agents(self) -> None:
        """Create agents at random cell centers or the existing fixed-layout coordinates.

        Random starts use every column of the configured grid width and the existing
        bottom three rows. The environment's owned generator samples both positions
        and orientations, so construction and seeded resets follow the same bounds.

        Returns:
            None. Replaces both agents. Fixed starts consume no random draws.
            The opt-in skips full random layouts that overlap a box or teammate.

        Raises:
            RuntimeError: All 64 candidate layouts contain an overlap.
        """
        if self.random_init:
            for _ in range(64):
                # Draw both poses in the original order so each rejected layout
                # advances the stream exactly like one ordinary random reset.
                init_ori = self.np_random.integers(4, size=2)
                init_xs = self.np_random.integers(self.xlen, size=2) + 0.5
                init_ys = self.np_random.integers(3, size=2) + 0.5
                if not self.avoid_initial_overlap:
                    break
                if init_xs[0] == init_xs[1] and init_ys[0] == init_ys[1]:
                    continue
                if not any(
                    box.occupies(x, y)
                    for x, y in zip(init_xs, init_ys)
                    for box in self.boxes
                ):
                    break
            else:
                raise RuntimeError("BoxPushing drew 64 layouts with overlapping agents or boxes")
            A0 = Agent(0, init_xs[0], init_ys[0], init_ori[0], (self.xlen, self.ylen))
            A1 = Agent(1, init_xs[1], init_ys[1], init_ori[1], (self.xlen, self.ylen))
        else:
            if self.ylen >= 8.0:
                A0 = Agent(0, 1.5, 1.5, 1, (self.xlen, self.ylen))
                A1 = Agent(1, self.ylen - 1.5, 1.5, 3, (self.xlen, self.ylen))
            elif self.ylen == 6.0:
                A0 = Agent(0, 0.5, 1.5, 1, (self.xlen, self.ylen))
                A1 = Agent(1, 5.5, 1.5, 3, (self.xlen, self.ylen))
            else:
                A0 = Agent(0, 0.5, 0.5, 1, (self.xlen, self.ylen))
                A1 = Agent(1, 3.5, 0.5, 3, (self.xlen, self.ylen))

        self.agents = [A0, A1]

    def create_boxes(self) -> None:
        """Place the small and large boxes at their configured initial coordinates.

        Returns:
            None: No value is returned.
        """
        if self.ylen >= 8.0:
            SB_0 = Box(0, 1.5, self.ylen / 2 + 0.5, 1.0, 1.0)
            SB_1 = Box(1, self.ylen - 1.5, self.ylen / 2 + 0.5, 1.0, 1.0)
            BB_2 = Box(2, self.ylen / 2.0, self.ylen / 2 + 0.5, 1.0, 2.0)
        elif self.ylen == 6.0:
            SB_0 = Box(0, 0.5, self.ylen / 2 + 0.5, 1.0, 1.0)
            SB_1 = Box(1, 5.5, self.ylen / 2 + 0.5, 1.0, 1.0)
            BB_2 = Box(2, 3.0, self.ylen / 2 + 0.5, 1.0, 2.0)
        else:
            SB_0 = Box(0, 0.5, self.ylen / 2 + 0.5, 1.0, 1.0)
            SB_1 = Box(1, 3.5, self.ylen / 2 + 0.5, 1.0, 1.0)
            BB_2 = Box(2, 2.0, self.ylen / 2 + 0.5, 1.0, 2.0)

        self.boxes = [SB_0, SB_1, BB_2]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
        debug: bool = False,
    ) -> Tuple[ndarray, Dict[str, Any]]:
        """Reset task state, optionally restarting the owned random stream before placing agents.

        Args:
            seed (Optional[int]): Nonnegative integer to replay a seeded layout. None continues
                the existing random stream across episodes without reseeding. Defaults to None.
            options (Optional[Dict[str, Any]]): Reserved Gymnasium reset options; must be None.
            debug (bool): Whether to render the initial state. Defaults to False.

        Returns:
            Tuple[ndarray, Dict[str, Any]]: Initial float64 local observations of shape (2, 5)
                and an empty info dictionary. Random starts advance the environment generator;
                fixed agent and box placements are independent of seed choice.
                With observe_initial_cell enabled the first observation reads
                the starting layout without consuming a step or another draw.

        Raises:
            AssertionError: options is not None.
            gym.error.Error: The supplied seed is not a nonnegative Python integer.
            RuntimeError: All 64 random layouts overlap when avoidance is enabled.
        """

        assert options is None

        if seed is not None:
            self.seed(seed)

        # A delivery may have moved a box away from its starting cell.
        self.create_boxes()
        self.create_agents()
        self.t = 0
        self.count_step = 0
        self.pushing_big_box = False

        if debug:
            self.render()

        # Dictionary returned for compatibility with gymnasium
        return self._getobs(), {}

    def step(
        self, actions: Union[Sequence[int], ndarray], debug: bool = False
    ) -> Tuple[ndarray, List[float], int, List[bool], Dict[str, Any]]:
        """Resolve both actions, score deliveries and observe the resulting board.

        By default agent zero moves first. A small box can advance twice
        but stops at the goal row, where it scores once after both actions.
        With simultaneous_moves enabled, both moves use the starting box
        positions and each small box advances at most once. In both modes
        agents may share cells and a large box requires a joint push from
        its two designated rear cells.

        Args:
            actions: Two discrete action indices in agent order.
            debug: Render the new board and print actions and observations.

        Returns:
            Tuple[ndarray, List[float], int, List[bool], Dict[str, Any]]: Tuple containing
                final observations, per-agent rewards, box-delivery termination,
                per-agent external-budget truncation, and diagnostics in that order.
                A delivery on the last allowed step still represents a terminal state.

        Raises:
            ValueError: The joint action is invalid. No step is spent and the
                agents, boxes and push state are unchanged.
        """

        actions = checked_discrete_actions(actions, self.n_agent, len(ACTIONS))
        rewards = -0.1
        terminate = 0

        self.pushing_big_box = False

        self.count_step += 1

        if (
            (actions[0] == 0)
            and (actions[1] == 0)
            and self.agents[0].ori == 0
            and self.agents[1].ori == 0
            and (
                (
                    self.agents[0].xcoord == self.boxes[2].xcoord - 0.5
                    and self.agents[1].xcoord == self.boxes[2].xcoord + 0.5
                    and self.agents[0].ycoord == self.boxes[2].ycoord - 1.0
                    and self.agents[1].ycoord == self.boxes[2].ycoord - 1.0
                )
                or (
                    self.agents[1].xcoord == self.boxes[2].xcoord - 0.5
                    and self.agents[0].xcoord == self.boxes[2].xcoord + 0.5
                    and self.agents[1].ycoord == self.boxes[2].ycoord - 1.0
                    and self.agents[0].ycoord == self.boxes[2].ycoord - 1.0
                )
            )
        ):
            self.pushing_big_box = True

        # Individual moves depend on boxes and walls only. Deferring just the
        # box updates keeps both decisions on the same board. A set handles
        # two agents pushing the same small box from a shared cell.
        if not self.pushing_big_box:
            pending: Optional[Set[Box]] = set() if self.simultaneous_moves else None
            for idx, agent in enumerate(self.agents):
                rewards += agent.step(actions[idx], self.boxes, pending_pushes=pending)
            if pending is not None:
                for box in pending:
                    box.ycoord += 1.0
        else:
            for agent in self.agents:
                agent.cur_action = 0
                agent.ycoord += 1.0
            self.boxes[2].ycoord += 1.0

        reward = 0.0
        small_box = 0.0

        for idx, box in enumerate(self.boxes):
            if box.ycoord == self.ylen - 0.5:
                terminate = 1
                reward = reward + 10 if idx < 2 else reward + 100
                if idx == 2:
                    self.big_box += 1.0
                else:
                    small_box += 1.0

        if small_box == 1.0:
            self.single_small_box += 1.0
        elif small_box == 2.0:
            self.both_small_box += 1.0

        rewards += reward

        if debug:
            self.render()
            print(" ")
            print("Actions list:")
            print("Agent_0 \t action \t\t{}".format(ACTIONS[self.agents[0].cur_action]))
            print(" ")
            print("Agent_1 \t action \t\t{}".format(ACTIONS[self.agents[1].cur_action]))

        observations = self._getobs(debug)

        return (
            observations,
            [rewards] * self.n_agent,
            int(terminate),
            [self.count_step >= self.terminate_step] * self.n_agent,
            {},
        )

    def _getobs(self, debug: bool = False) -> ndarray:
        """Encode the cell directly ahead of each agent as small box, large box, empty, wall, or
        teammate.

        By default each agent receives the empty indicator at reset. With
        observe_initial_cell enabled, reset and subsequent steps both use
        the current positions and orientations.

        Args:
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            Two five-feature rows, cached as old_observations. Reading the
            cells does not move entities or advance the episode budget.
        """

        if self.t == 0:
            # Only the first observation can use the empty indicator. The
            # episode clock is count_step and advances exclusively in step.
            self.t = 1
            if not self.observe_initial_cell:
                observations = np.zeros((2, self.obs_size[0]))
                observations[:, 2] = 1.0
                self.old_observations = observations
                return observations

        if debug:
            print("")
            print("Observations list:")

        observations = []
        for idx, agent in enumerate(self.agents):
            obs = np.zeros(self.obs_size[0])

            # assume empty front
            obs[2] = 1.0

            dx, dy = DIRECTION[agent.ori]
            x, y = agent.xcoord + dx, agent.ycoord + dy
            if any(box.occupies(x, y) for box in self.boxes[:2]):
                obs[0] = 1.0
                obs[2] = 0.0
            if self.boxes[2].occupies(x, y):
                obs[1] = 1.0
                obs[2] = 0.0

            # observe wall
            if x > self.xlen or x < 0.0 or y > self.ylen or y < 0.0:
                obs[3] = 1.0
                obs[2] = 0.0

            # observe agent
            teammate = self.agents[1 - idx]
            if x == teammate.xcoord and y == teammate.ycoord:
                obs[4] = 1.0
                obs[2] = 0.0

            if debug:
                print("Agent_" + str(idx) + " \t small_box  \t\t{}".format(obs[0]))
                print("          " + " \t large_box \t\t{}".format(obs[1]))
                print("          " + " \t empty \t\t\t{}".format(obs[2]))
                print("          " + " \t wall \t\t\t{}".format(obs[3]))
                print("          " + " \t teammate \t\t{}".format(obs[4]))
                print("")

            observations.append(obs)
        observations = np.array(observations)
        self.old_observations = observations

        return observations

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

        scale = 8 / self.ylen

        agent_size = 30.0
        agent_in_size = 25.0
        agent_clrs = [((0.15, 0.65, 0.15), (0.0, 0.8, 0.4)), ((0.15, 0.15, 0.65), (0.0, 0.4, 0.8))]

        small_box_size = 85.0
        small_box_clrs = [(0.43, 0.28, 0.02), (0.67, 0.43, 0.02)]
        small_box_in_size = 75.0

        big_box_l = 185.0
        big_box_in_l = 175.0
        big_box_w = 85.0
        big_box_in_w = 75.0
        big_box_clrs = [(0.43, 0.28, 0.02), (0.67, 0.43, 0.02)]

        if self.viewer is None:
            self.viewer = rendering.Viewer(screen_width, screen_height)

            # -------------------draw line-----------------
            for l in range(1, self.ylen):
                line = rendering.Line((0.0, l * 100 * scale), (screen_width, l * 100 * scale))
                line.linewidth.stroke = 4
                line.set_color(0.50, 0.50, 0.50)
                self.viewer.add_geom(line)

            for l in range(1, self.ylen):
                line = rendering.Line((l * 100 * scale, 0.0), (l * 100 * scale, screen_width))
                line.linewidth.stroke = 4
                line.set_color(0.50, 0.50, 0.50)
                self.viewer.add_geom(line)

            line = rendering.Line((0.0, 0.0), (0.0, screen_width))
            line.linewidth.stroke = 60
            line.set_color(0.0, 0.0, 0.0)
            self.viewer.add_geom(line)

            line = rendering.Line((0.0, 0.0), (screen_width, 0.0))
            line.linewidth.stroke = 60
            line.set_color(0.0, 0.0, 0.0)
            self.viewer.add_geom(line)

            line = rendering.Line((screen_width, 0.0), (screen_width, screen_width))
            line.linewidth.stroke = 60
            line.set_color(0.0, 0.0, 0.0)
            self.viewer.add_geom(line)

            line = rendering.Line((0.0, screen_width), (screen_width, screen_width))
            line.linewidth.stroke = 60
            line.set_color(0.0, 0.0, 0.0)
            self.viewer.add_geom(line)

            # -------------------draw goal
            goal = rendering.FilledPolygon(
                [
                    (-(screen_width - 8) / 2.0, (-50 + 2) * scale),
                    (-(screen_width - 8) / 2.0, (50 - 2) * scale),
                    ((screen_width - 8) / 2.0, (50 - 2) * scale),
                    ((screen_width - 8) / 2.0, -(50 - 2) * scale),
                ]
            )
            goal.set_color(1.0, 1.0, 0.0)
            goal_trans = rendering.Transform(
                translation=(screen_width / 2.0, (self.ylen - 0.5) * 100 * scale)
            )
            goal.add_attr(goal_trans)
            self.viewer.add_geom(goal)

            # -------------------draw small box
            small_box_0 = rendering.FilledPolygon(
                [
                    (-small_box_size / 2.0 * scale, -small_box_size / 2.0 * scale),
                    (-small_box_size / 2.0 * scale, small_box_size / 2.0 * scale),
                    (small_box_size / 2.0 * scale, small_box_size / 2.0 * scale),
                    (small_box_size / 2.0 * scale, -small_box_size / 2.0 * scale),
                ]
            )
            small_box_0.set_color(*small_box_clrs[0])
            self.small_box_0_trans = rendering.Transform(
                translation=(self.boxes[0].xcoord * 100 * scale, self.boxes[0].ycoord * 100 * scale)
            )
            small_box_0.add_attr(self.small_box_0_trans)
            self.viewer.add_geom(small_box_0)

            small_box_0_in = rendering.FilledPolygon(
                [
                    (-small_box_in_size / 2.0 * scale, -small_box_in_size / 2.0 * scale),
                    (-small_box_in_size / 2.0 * scale, small_box_in_size / 2.0 * scale),
                    (small_box_in_size / 2.0 * scale, small_box_in_size / 2.0 * scale),
                    (small_box_in_size / 2.0 * scale, -small_box_in_size / 2.0 * scale),
                ]
            )
            small_box_0_in.set_color(*small_box_clrs[1])
            self.small_box_0_in_trans = rendering.Transform(
                translation=(self.boxes[0].xcoord * 100 * scale, self.boxes[0].ycoord * 100 * scale)
            )
            small_box_0_in.add_attr(self.small_box_0_in_trans)
            self.viewer.add_geom(small_box_0_in)

            small_box_1 = rendering.FilledPolygon(
                [
                    (-small_box_size / 2.0 * scale, -small_box_size / 2.0 * scale),
                    (-small_box_size / 2.0 * scale, small_box_size / 2.0 * scale),
                    (small_box_size / 2.0 * scale, small_box_size / 2.0 * scale),
                    (small_box_size / 2.0 * scale, -small_box_size / 2.0 * scale),
                ]
            )
            small_box_1.set_color(*small_box_clrs[0])
            self.small_box_1_trans = rendering.Transform(
                translation=(self.boxes[1].xcoord * 100 * scale, self.boxes[1].ycoord * 100 * scale)
            )
            small_box_1.add_attr(self.small_box_1_trans)
            self.viewer.add_geom(small_box_1)

            small_box_1_in = rendering.FilledPolygon(
                [
                    (-small_box_in_size / 2.0 * scale, -small_box_in_size / 2.0 * scale),
                    (-small_box_in_size / 2.0 * scale, small_box_in_size / 2.0 * scale),
                    (small_box_in_size / 2.0 * scale, small_box_in_size / 2.0 * scale),
                    (small_box_in_size / 2.0 * scale, -small_box_in_size / 2.0 * scale),
                ]
            )
            small_box_1_in.set_color(*small_box_clrs[1])
            self.small_box_1_in_trans = rendering.Transform(
                translation=(self.boxes[1].xcoord * 100 * scale, self.boxes[1].ycoord * 100 * scale)
            )
            small_box_1_in.add_attr(self.small_box_1_in_trans)
            self.viewer.add_geom(small_box_1_in)

            # -------------------draw big box
            big_box_2 = rendering.FilledPolygon(
                [
                    (-big_box_l / 2.0 * scale, -big_box_w / 2.0 * scale),
                    (-big_box_l / 2.0 * scale, big_box_w / 2.0 * scale),
                    (big_box_l / 2.0 * scale, big_box_w / 2.0 * scale),
                    (big_box_l / 2.0 * scale, -big_box_w / 2.0 * scale),
                ]
            )
            big_box_2.set_color(*big_box_clrs[0])
            self.big_box_2_trans = rendering.Transform(
                translation=(self.boxes[2].xcoord * 100 * scale, self.boxes[2].ycoord * 100 * scale)
            )
            big_box_2.add_attr(self.big_box_2_trans)
            self.viewer.add_geom(big_box_2)

            big_box_2_in = rendering.FilledPolygon(
                [
                    (-big_box_in_l / 2.0 * scale, -big_box_in_w / 2.0 * scale),
                    (-big_box_in_l / 2.0 * scale, big_box_in_w / 2.0 * scale),
                    (big_box_in_l / 2.0 * scale, big_box_in_w / 2.0 * scale),
                    (big_box_in_l / 2.0 * scale, -big_box_in_w / 2.0 * scale),
                ]
            )
            big_box_2_in.set_color(*big_box_clrs[1])
            self.big_box_2_in_trans = rendering.Transform(
                translation=(self.boxes[2].xcoord * 100 * scale, self.boxes[2].ycoord * 100 * scale)
            )
            big_box_2_in.add_attr(self.big_box_2_in_trans)
            self.viewer.add_geom(big_box_2_in)

            # -------------------draw agent
            agent_0 = rendering.make_circle(radius=agent_size * scale)
            agent_0.set_color(*agent_clrs[0][0])
            self.agent_0_trans = rendering.Transform(
                translation=(
                    self.agents[0].xcoord * 100 * scale,
                    self.agents[0].ycoord * 100 * scale,
                )
            )
            agent_0.add_attr(self.agent_0_trans)
            self.viewer.add_geom(agent_0)

            agent_0_in = rendering.make_circle(radius=agent_in_size * scale)
            agent_0_in.set_color(*agent_clrs[0][1])
            self.agent_0_in_trans = rendering.Transform(
                translation=(
                    self.agents[0].xcoord * 100 * scale,
                    self.agents[0].ycoord * 100 * scale,
                )
            )
            agent_0_in.add_attr(self.agent_0_in_trans)
            self.viewer.add_geom(agent_0_in)

            agent_1 = rendering.make_circle(radius=agent_size * scale)
            agent_1.set_color(*agent_clrs[1][0])
            self.agent_1_trans = rendering.Transform(
                translation=(
                    self.agents[1].xcoord * 100 * scale,
                    self.agents[1].ycoord * 100 * scale,
                )
            )
            agent_1.add_attr(self.agent_1_trans)
            self.viewer.add_geom(agent_1)

            agent_1_in = rendering.make_circle(radius=agent_in_size * scale)
            agent_1_in.set_color(*agent_clrs[1][1])
            self.agent_1_in_trans = rendering.Transform(
                translation=(
                    self.agents[1].xcoord * 100 * scale,
                    self.agents[1].ycoord * 100 * scale,
                )
            )
            agent_1_in.add_attr(self.agent_1_in_trans)
            self.viewer.add_geom(agent_1_in)

            # -------------------draw agent sensor
            sensor_size = 20.0
            sensor_in_size = 14.0
            sensor_clrs = ((0.65, 0.15, 0.15), (1.0, 0.2, 0.2))

            sensor_0 = rendering.FilledPolygon(
                [
                    (-sensor_size / 2.0 * scale, -sensor_size / 2.0 * scale),
                    (-sensor_size / 2.0 * scale, sensor_size / 2.0 * scale),
                    (sensor_size / 2.0 * scale, sensor_size / 2.0 * scale),
                    (sensor_size / 2.0 * scale, -sensor_size / 2.0 * scale),
                ]
            )
            sensor_0.set_color(*sensor_clrs[0])
            self.sensor_0_trans = rendering.Transform(
                translation=(
                    self.agents[0].xcoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[0].ori][0] * scale,
                    self.agents[0].ycoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[0].ori][1] * scale,
                )
            )
            sensor_0.add_attr(self.sensor_0_trans)
            self.viewer.add_geom(sensor_0)

            sensor_0_in = rendering.FilledPolygon(
                [
                    (-sensor_in_size / 2.0 * scale, -sensor_in_size / 2.0 * scale),
                    (-sensor_in_size / 2.0 * scale, sensor_in_size / 2.0 * scale),
                    (sensor_in_size / 2.0 * scale, sensor_in_size / 2.0 * scale),
                    (sensor_in_size / 2.0 * scale, -sensor_in_size / 2.0 * scale),
                ]
            )
            sensor_0_in.set_color(*sensor_clrs[1])
            self.sensor_0_in_trans = rendering.Transform(
                translation=(
                    self.agents[0].xcoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[0].ori][0] * scale,
                    self.agents[0].ycoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[0].ori][1] * scale,
                )
            )
            sensor_0_in.add_attr(self.sensor_0_in_trans)
            self.viewer.add_geom(sensor_0_in)

            sensor_1 = rendering.FilledPolygon(
                [
                    (-sensor_size / 2.0 * scale, -sensor_size / 2.0 * scale),
                    (-sensor_size / 2.0 * scale, sensor_size / 2.0 * scale),
                    (sensor_size / 2.0 * scale, sensor_size / 2.0 * scale),
                    (sensor_size / 2.0 * scale, -sensor_size / 2.0 * scale),
                ]
            )
            sensor_1.set_color(*sensor_clrs[0])
            self.sensor_1_trans = rendering.Transform(
                translation=(
                    self.agents[1].xcoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[1].ori][0] * scale,
                    self.agents[1].ycoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[1].ori][1] * scale,
                )
            )
            sensor_1.add_attr(self.sensor_1_trans)
            self.viewer.add_geom(sensor_1)

            sensor_1_in = rendering.FilledPolygon(
                [
                    (-sensor_in_size / 2.0 * scale, -sensor_in_size / 2.0 * scale),
                    (-sensor_in_size / 2.0 * scale, sensor_in_size / 2.0 * scale),
                    (sensor_in_size / 2.0 * scale, sensor_in_size / 2.0 * scale),
                    (sensor_in_size / 2.0 * scale, -sensor_in_size / 2.0 * scale),
                ]
            )
            sensor_1_in.set_color(*sensor_clrs[1])
            self.sensor_1_in_trans = rendering.Transform(
                translation=(
                    self.agents[1].xcoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[1].ori][0] * scale,
                    self.agents[1].ycoord * 100 * scale
                    + agent_size * DIRECTION[self.agents[1].ori][1] * scale,
                )
            )
            sensor_1_in.add_attr(self.sensor_1_in_trans)
            self.viewer.add_geom(sensor_1_in)

        self.small_box_0_trans.set_translation(
            self.boxes[0].xcoord * 100 * scale, self.boxes[0].ycoord * 100 * scale
        )
        self.small_box_0_in_trans.set_translation(
            self.boxes[0].xcoord * 100 * scale, self.boxes[0].ycoord * 100 * scale
        )
        self.small_box_1_trans.set_translation(
            self.boxes[1].xcoord * 100 * scale, self.boxes[1].ycoord * 100 * scale
        )
        self.small_box_1_in_trans.set_translation(
            self.boxes[1].xcoord * 100 * scale, self.boxes[1].ycoord * 100 * scale
        )
        self.big_box_2_trans.set_translation(
            self.boxes[2].xcoord * 100 * scale, self.boxes[2].ycoord * 100 * scale
        )
        self.big_box_2_in_trans.set_translation(
            self.boxes[2].xcoord * 100 * scale, self.boxes[2].ycoord * 100 * scale
        )

        self.agent_0_trans.set_translation(
            self.agents[0].xcoord * 100 * scale, self.agents[0].ycoord * 100 * scale
        )
        self.agent_0_in_trans.set_translation(
            self.agents[0].xcoord * 100 * scale, self.agents[0].ycoord * 100 * scale
        )
        self.agent_1_trans.set_translation(
            self.agents[1].xcoord * 100 * scale, self.agents[1].ycoord * 100 * scale
        )
        self.agent_1_in_trans.set_translation(
            self.agents[1].xcoord * 100 * scale, self.agents[1].ycoord * 100 * scale
        )

        self.sensor_0_trans.set_translation(
            self.agents[0].xcoord * 100 * scale
            + agent_size * DIRECTION[self.agents[0].ori][0] * scale,
            self.agents[0].ycoord * 100 * scale
            + agent_size * DIRECTION[self.agents[0].ori][1] * scale,
        )
        self.sensor_0_trans.set_rotation(0.0)
        self.sensor_0_in_trans.set_translation(
            self.agents[0].xcoord * 100 * scale
            + agent_size * DIRECTION[self.agents[0].ori][0] * scale,
            self.agents[0].ycoord * 100 * scale
            + agent_size * DIRECTION[self.agents[0].ori][1] * scale,
        )
        self.sensor_0_in_trans.set_rotation(0.0)

        self.sensor_1_trans.set_translation(
            self.agents[1].xcoord * 100 * scale
            + agent_size * DIRECTION[self.agents[1].ori][0] * scale,
            self.agents[1].ycoord * 100 * scale
            + agent_size * DIRECTION[self.agents[1].ori][1] * scale,
        )
        self.sensor_1_trans.set_rotation(0.0)
        self.sensor_1_in_trans.set_translation(
            self.agents[1].xcoord * 100 * scale
            + agent_size * DIRECTION[self.agents[1].ori][0] * scale,
            self.agents[1].ycoord * 100 * scale
            + agent_size * DIRECTION[self.agents[1].ori][1] * scale,
        )
        self.sensor_1_in_trans.set_rotation(0.0)

        return self.viewer.render(return_rgb_array=mode == "rgb_array")
