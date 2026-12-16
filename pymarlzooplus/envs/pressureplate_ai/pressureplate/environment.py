from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

from pymarlzooplus.envs.pressureplate_ai.pressureplate.assets import LINEAR

if TYPE_CHECKING:
    from numpy import ndarray


# Global elements
_LAYER_AGENTS = 0
_LAYER_WALLS = 1
_LAYER_DOORS = 2
_LAYER_PLATES = 3
_LAYER_GOAL = 4


class Actions(IntEnum):
    """Discrete grid movement and no-op action identifiers."""

    Up = 0
    Down = 1
    Left = 2
    Right = 3
    Noop = 4


class Entity:
    """Grid entity with an identifier and Cartesian cell coordinates.

    Args:
        _id (int): Unique integer identifier assigned to the environment entity.
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    def __init__(self, _id: int, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Grid entity with an identifier and Cartesian cell coordinates.

        Args:
            _id (int): Unique integer identifier assigned to the environment entity.
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        self.id = _id
        self.x = x
        self.y = y


class Agent(Entity):
    """Movable player assigned to a pressure plate or final goal.

    Args:
        _id (int): Unique integer identifier assigned to the environment entity.
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    def __init__(self, _id: int, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Movable player assigned to a pressure plate or final goal.

        Args:
            _id (int): Unique integer identifier assigned to the environment entity.
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(_id, x, y)


class Plate(Entity):
    """Pressure plate activated only by its designated agent.

    Args:
        _id (int): Unique integer identifier assigned to the environment entity.
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    def __init__(self, _id: int, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Pressure plate activated only by its designated agent.

        Args:
            _id (int): Unique integer identifier assigned to the environment entity.
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(_id, x, y)
        self.pressed = False


class Door(Entity):
    """Passage whose open state follows its corresponding pressure plate.

    Args:
        _id (int): Unique integer identifier assigned to the environment entity.
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    def __init__(self, _id: int, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Passage whose open state follows its corresponding pressure plate.

        Args:
            _id (int): Unique integer identifier assigned to the environment entity.
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(_id, x, y)
        self.open = False


class Wall(Entity):
    """Static impassable grid cell.

    Args:
        _id (int): Unique integer identifier assigned to the environment entity.
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    def __init__(self, _id: int, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Static impassable grid cell.

        Args:
            _id (int): Unique integer identifier assigned to the environment entity.
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(_id, x, y)


class Goal(Entity):
    """Goal location retaining whether the task has been completed.

    Args:
        _id (int): Unique integer identifier assigned to the environment entity.
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    def __init__(self, _id: int, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Goal location retaining whether the task has been completed.

        Args:
            _id (int): Unique integer identifier assigned to the environment entity.
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(_id, x, y)
        self.achieved = False


class PressurePlate(gym.Env):
    """Cooperative navigation task where agents hold doors open using their assigned plates.

    Args:
        height (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
        width (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
        n_agents (int): Number of agents represented by the joint input or environment.
        sensor_range (int): Observation radius around an agent, measured in grid cells.
        layout (Sequence[Sequence[str]]): Row-major terrain cells or layout symbols defining
            walkable and occupied locations.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        height: float,
        width: float,
        n_agents: int,
        sensor_range: int,
        layout: Sequence[Sequence[str]],
    ) -> None:
        """Initialize the configured object state and dimensions.

        Cooperative navigation task where agents hold doors open using their assigned plates.

        Args:
            height (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            width (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            n_agents (int): Number of agents represented by the joint input or environment.
            sensor_range (int): Observation radius around an agent, measured in grid cells.
            layout (Sequence[Sequence[str]]): Row-major terrain cells or layout symbols defining
                walkable and occupied locations.

        Returns:
            None: Initializes the instance in place.
        """
        self.grid_size = (height, width)
        self.n_agents = n_agents
        self.sensor_range = sensor_range

        self.grid = np.zeros((5, *self.grid_size))

        self.action_space = spaces.Tuple(tuple(n_agents * [spaces.Discrete(len(Actions))]))

        self.action_space_dim = (sensor_range + 1) * (sensor_range + 1) * 4 + 2

        self.observation_space = spaces.Tuple(
            tuple(
                n_agents
                * [
                    spaces.Box(
                        low=np.zeros(self.action_space_dim, dtype=np.float32),
                        high=np.array(
                            [1] * (self.action_space_dim - 2) + [width - 1, height - 1],
                            dtype=np.float32,
                        ),
                    )
                ]
            )
        )
        self.agents = []
        self.plates = []
        self.walls = []
        self.doors = []
        self.goal = None

        self._rendering_initialized = False

        if layout == "linear":
            if self.n_agents == 4:
                self.layout = LINEAR["FOUR_PLAYERS"]

            elif self.n_agents == 5:
                self.layout = LINEAR["FIVE_PLAYERS"]

            elif self.n_agents == 6:
                self.layout = LINEAR["SIX_PLAYERS"]
            else:
                raise ValueError(f"Number of agents given ({self.n_agents}) is not supported.")

        self.max_dist = np.linalg.norm(np.array([0, 0]) - np.array([2, 8]), 1)
        self.agent_order = list(range(n_agents))
        self.viewer = None

        self.room_boundaries = np.unique(np.array(self.layout["WALLS"])[:, 1]).tolist()[::-1]
        self.room_boundaries.append(-1)

        # Create the seed object to control the randomness of the environment reset()
        self._seed = 1  # Default seed
        self.np_random, self._seed = seeding.np_random(self._seed)

    def seed(self, seed: Optional[int] = None) -> Optional[int]:
        """Initialize the environment's random generator from the optional seed.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``None``.

        Returns:
            Optional[int]: Stored seed used for environment initialization; None permits random
                seed selection.
        """
        if seed is not None:
            self.np_random, self._seed = seeding.np_random(seed)
            self.agent_order = list(range(self.n_agents))

        return self._seed

    def step(
        self, actions: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Tuple[Any, ...], List[Any], List[bool], List[bool], Dict[str, Any]]:
        """Apply agent moves in randomized order, update designated plates and doors, and return
        local observations and rewards.

        Reaching the goal with any agent marks the shared goal as achieved; all agents receive
        that completion flag.

        Args:
            actions (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Tuple[Any, ...], List[Any], List[bool], List[bool], Dict[str, Any]]: Tuple
                containing ``self._get_obs()``, ``self._get_rewards()``, ``[self.goal.achieved]
                * self.n_agents``, ``[False] * self.n_agents``, ``{}`` in that order.
        """
        self.np_random.shuffle(self.agent_order)

        for i in self.agent_order:
            # cur position
            proposed_pos = [self.agents[i].x, self.agents[i].y]

            # actions: DOWN, UP, LEFT, RIGHT
            if actions[i] == 0:
                proposed_pos[1] -= 1
                if not self._detect_collision(proposed_pos):
                    self.agents[i].y -= 1

            elif actions[i] == 1:
                proposed_pos[1] += 1
                if not self._detect_collision(proposed_pos):
                    self.agents[i].y += 1

            elif actions[i] == 2:
                proposed_pos[0] -= 1
                if not self._detect_collision(proposed_pos):
                    self.agents[i].x -= 1

            elif actions[i] == 3:
                proposed_pos[0] += 1
                if not self._detect_collision(proposed_pos):
                    self.agents[i].x += 1

            else:
                # NOOP
                pass

        # Publish one consistent occupancy layer after all sequential moves resolve.
        self.grid[_LAYER_AGENTS].fill(0)
        for agent in self.agents:
            self.grid[_LAYER_AGENTS, agent.y, agent.x] = 1

        # check if a plate was pressed by the right agent
        # Door state follows occupancy by the assigned agent, so another agent
        # standing on a plate cannot substitute for its owner.
        for i, plate in enumerate(self.plates):
            if not plate.pressed:
                if [plate.x, plate.y] == [self.agents[plate.id].x, self.agents[plate.id].y]:
                    plate.pressed = True
                    self.doors[plate.id].open = True

            else:
                if [plate.x, plate.y] != [self.agents[plate.id].x, self.agents[plate.id].y]:
                    plate.pressed = False
                    self.doors[plate.id].open = False

        # Detecting goal completion
        # Completion occurs when at least one agent reaches the goal coordinates.
        r = []  # boolean of n_agents' positions
        for agent in self.agents:
            r.append([agent.x, agent.y] == [self.goal.x, self.goal.y])
        got_goal = np.sum(r) > 0

        if got_goal:
            self.goal.achieved = True

        return (
            self._get_obs(),
            self._get_rewards(),
            [self.goal.achieved] * self.n_agents,
            [False] * self.n_agents,  # Just for compatibility with gymnasium
            {},
        )

    def _detect_collision(self, proposed_position: Tuple[int, int]) -> bool:
        """Need to check for collision with (1) grid edge, (2) walls, (3) closed doors (4) other agents

        Args:
            proposed_position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.

        Returns:
            bool: Need to check for collision with (1) grid edge, (2) walls, (3) closed doors
                (4) other agents
        """
        # Grid edge
        if np.any(
            [
                proposed_position[0] < 0,
                proposed_position[1] < 0,
                proposed_position[0] >= self.grid_size[1],
                proposed_position[1] >= self.grid_size[0],
            ]
        ):
            return True

        # Walls
        for wall in self.walls:
            if proposed_position == [wall.x, wall.y]:
                return True

        # Closed Door
        for door in self.doors:
            if not door.open:
                for j in range(len(door.x)):
                    if proposed_position == [door.x[j], door.y[j]]:
                        return True

        # Other agents
        for agent in self.agents:
            if proposed_position == [agent.x, agent.y]:
                return True

        return False

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        """Recreate agents, walls, doors, plates, and goal from the configured layout and return
        initial observations.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``None``.
            options (Optional[Dict[str, Any]]): Named configuration values passed to the
                selected component; supported keys depend on that component. Defaults to
                ``None``.

        Returns:
            Tuple[Tuple[Any, ...], Dict[str, Any]]: Tuple containing ``self._get_obs()``, ``{}``
                in that order.
        """

        # Options are used just for compatibility with gymnasium
        assert options is None, "Options must be None"

        if seed is not None:
            # setting seed
            super().reset(seed=seed, options=options)
            self.agent_order = list(range(self.n_agents))

        # Grid wipe
        self.grid = np.zeros((5, *self.grid_size))

        # Agents
        self.agents = []
        for i in range(self.n_agents):
            self.agents.append(
                Agent(
                    i,
                    self.layout["AGENTS"][self.agent_order[i]][0],
                    self.layout["AGENTS"][self.agent_order[i]][1],
                )
            )
            self.grid[
                _LAYER_AGENTS,
                self.layout["AGENTS"][self.agent_order[i]][1],
                self.layout["AGENTS"][self.agent_order[i]][0],
            ] = 1

        # Walls
        self.walls = []
        for i, wall in enumerate(self.layout["WALLS"]):
            self.walls.append(Wall(i, wall[0], wall[1]))
            self.grid[_LAYER_WALLS, wall[1], wall[0]] = 1

        # Doors
        self.doors = []
        for i, door in enumerate(self.layout["DOORS"]):
            self.doors.append(Door(i, door[0], door[1]))
            for j in range(len(door[0])):
                self.grid[_LAYER_DOORS, door[1][j], door[0][j]] = 1

        # Plate
        self.plates = []
        for i, plate in enumerate(self.layout["PLATES"]):
            self.plates.append(Plate(i, plate[0], plate[1]))
            self.grid[_LAYER_PLATES, plate[1], plate[0]] = 1

        # Goal
        self.goal = []
        self.goal = Goal("goal", self.layout["GOAL"][0][0], self.layout["GOAL"][0][1])
        self.grid[_LAYER_GOAL, self.layout["GOAL"][0][1], self.layout["GOAL"][0][0]] = 1

        # Dictionary returned just for compatibility with gymnasium
        return self._get_obs(), {}

    def _get_obs(self) -> Tuple[Any, ...]:
        """Return per-agent local grid observations and associated positional features.

        Returns:
            Tuple[Any, ...]: per-agent local grid observations and associated positional
                features.
        """
        obs = []

        for agent in self.agents:
            x, y = agent.x, agent.y
            pad = self.sensor_range // 2

            x_left = max(0, x - pad)
            x_right = min(self.grid_size[1] - 1, x + pad)
            y_up = max(0, y - pad)
            y_down = min(self.grid_size[0] - 1, y + pad)

            x_left_padding = pad - (x - x_left)
            x_right_padding = pad - (x_right - x)
            y_up_padding = pad - (y - y_up)
            y_down_padding = pad - (y_down - y)

            # When the agent's vision, as defined by self.sensor_range, goes off of the grid, we
            # pad the grid-version of the observation. For all objects but walls, we pad with zeros.
            # For walls, we pad with ones, as edges of the grid act in the same way as walls.
            # For padding, we follow a simple pattern: pad left, pad right, pad up, pad down
            # Agents
            _agents = self.grid[_LAYER_AGENTS, y_up : y_down + 1, x_left : x_right + 1]

            _agents = np.concatenate(
                (np.zeros((_agents.shape[0], x_left_padding)), _agents), axis=1
            )
            _agents = np.concatenate(
                (_agents, np.zeros((_agents.shape[0], x_right_padding))), axis=1
            )
            _agents = np.concatenate((np.zeros((y_up_padding, _agents.shape[1])), _agents), axis=0)
            _agents = np.concatenate(
                (_agents, np.zeros((y_down_padding, _agents.shape[1]))), axis=0
            )
            _agents = _agents.reshape(-1)

            # Walls
            _walls = self.grid[_LAYER_WALLS, y_up : y_down + 1, x_left : x_right + 1]

            _walls = np.concatenate((np.ones((_walls.shape[0], x_left_padding)), _walls), axis=1)
            _walls = np.concatenate((_walls, np.ones((_walls.shape[0], x_right_padding))), axis=1)
            _walls = np.concatenate((np.ones((y_up_padding, _walls.shape[1])), _walls), axis=0)
            _walls = np.concatenate((_walls, np.ones((y_down_padding, _walls.shape[1]))), axis=0)
            _walls = _walls.reshape(-1)

            # Doors
            _doors = self.grid[_LAYER_DOORS, y_up : y_down + 1, x_left : x_right + 1]

            _doors = np.concatenate((np.zeros((_doors.shape[0], x_left_padding)), _doors), axis=1)
            _doors = np.concatenate((_doors, np.zeros((_doors.shape[0], x_right_padding))), axis=1)
            _doors = np.concatenate((np.zeros((y_up_padding, _doors.shape[1])), _doors), axis=0)
            _doors = np.concatenate((_doors, np.zeros((y_down_padding, _doors.shape[1]))), axis=0)
            _doors = _doors.reshape(-1)

            # Plate
            _plates = self.grid[_LAYER_PLATES, y_up : y_down + 1, x_left : x_right + 1]

            _plates = np.concatenate(
                (np.zeros((_plates.shape[0], x_left_padding)), _plates), axis=1
            )
            _plates = np.concatenate(
                (_plates, np.zeros((_plates.shape[0], x_right_padding))), axis=1
            )
            _plates = np.concatenate((np.zeros((y_up_padding, _plates.shape[1])), _plates), axis=0)
            _plates = np.concatenate(
                (_plates, np.zeros((y_down_padding, _plates.shape[1]))), axis=0
            )
            _plates = _plates.reshape(-1)

            # Goal
            _goal = self.grid[_LAYER_GOAL, y_up : y_down + 1, x_left : x_right + 1]

            _goal = np.concatenate((np.zeros((_goal.shape[0], x_left_padding)), _goal), axis=1)
            _goal = np.concatenate((_goal, np.zeros((_goal.shape[0], x_right_padding))), axis=1)
            _goal = np.concatenate((np.zeros((y_up_padding, _goal.shape[1])), _goal), axis=0)
            _goal = np.concatenate((_goal, np.zeros((y_down_padding, _goal.shape[1]))), axis=0)
            _goal = _goal.reshape(-1)

            # Concat
            obs.append(
                np.concatenate(
                    (_agents, _plates, _doors, _goal, np.array([x, y])), axis=0, dtype=np.float32
                )
            )

        return tuple(obs)

    def _get_flat_grid(self) -> ndarray:
        """Encode current entities and door/plate state into the global grid representation.

        Returns:
            ndarray: Encode current entities and door/plate state into the global grid
                representation.
        """
        grid = np.zeros(self.grid_size)

        # Plate
        for plate in self.plates:
            grid[plate.y, plate.x] = 2

        # Walls
        for wall in self.walls:
            grid[wall.y, wall.x] = 3

        # Doors
        for door in self.doors:
            if door.open:
                grid[door.y, door.x] = 0
            else:
                grid[door.y, door.x] = 4

        # Goal
        grid[self.goal.y, self.goal.x] = 5

        # Agents
        for agent in self.agents:
            grid[agent.y, agent.x] = 1

        return grid

    def _get_rewards(self) -> List[Any]:
        """Shape each agent's reward using its current room and distance to its assigned plate or
        final goal.

        Returns:
            List[Any]: Rewards aligned with the sampled transitions; singleton trailing axes
                support broadcasting across agents.
        """
        rewards = []

        # The last agent's desired location is the goal instead of a plate, so we use an if/else block
        # to break between the two cases
        for i, agent in enumerate(self.agents):
            if i == len(self.agents) - 1:
                plate_loc = self.goal.x, self.goal.y
            else:
                plate_loc = self.plates[i].x, self.plates[i].y

            curr_room = self._get_curr_room_reward(agent.y)

            agent_loc = agent.x, agent.y

            if i == curr_room:
                reward = (
                    -np.linalg.norm((np.array(plate_loc) - np.array(agent_loc)), 1) / self.max_dist
                )
            else:
                reward = -len(self.room_boundaries) + 1 + curr_room

            rewards.append(reward)
        return rewards

    def _get_curr_room_reward(self, agent_y: int) -> int:
        """Map a vertical agent coordinate to its room index using the layout boundaries.

        Args:
            agent_y (int): Grid-axis coordinate used to place an entity or split candidate
                positions.

        Returns:
            int: Map a vertical agent coordinate to its room index using the layout boundaries.
        """
        curr_room = None
        for i, room_level in enumerate(self.room_boundaries):
            if agent_y > room_level:
                curr_room = i
                break

        return curr_room

    def _init_render(self) -> None:
        """Create the rendering viewer using the environment's grid dimensions.

        Returns:
            None: No value is returned.
        """
        from pymarlzooplus.envs.pressureplate_ai.pressureplate.rendering import Viewer

        self.viewer = Viewer(self.grid_size)
        self._rendering_initialized = True

    def render(self, mode: str = "human") -> Union[ndarray, bool]:
        """Lazily create the viewer and render the current world, optionally returning RGB pixels.

        Args:
            mode (str): Operation or rendering mode selected by the caller. Defaults to
                ``'human'``.

        Returns:
            Union[ndarray, bool]: RGB image array in rgb_array mode; otherwise the viewer
                open-state flag after drawing the frame.
        """
        if not self._rendering_initialized:
            self._init_render()
        return self.viewer.render(self, mode == "rgb_array")

    def close(self) -> None:
        """Close an existing rendering window and release viewer state.

        Returns:
            None: Closes the wrapped environment or rendering resources.
        """
        if self.viewer:
            self.viewer.close()
