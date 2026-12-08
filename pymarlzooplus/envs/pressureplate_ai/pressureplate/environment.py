"""Pressure Plate grid dynamics linking designated agents, plates, doors, and the final goal."""

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
import numpy as np
from enum import IntEnum
from .assets import LINEAR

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
    """Grid entity with an identifier and Cartesian cell coordinates."""

    def __init__(self, _id, x, y):
        """Initialize the configured object state and dimensions.

        Grid entity with an identifier and Cartesian cell coordinates.
        """
        self.id = _id
        self.x = x
        self.y = y


class Agent(Entity):
    """Movable player assigned to a pressure plate or final goal."""

    def __init__(self, _id, x, y):
        """Initialize the configured object state and dimensions.

        Movable player assigned to a pressure plate or final goal.
        """
        super().__init__(_id, x, y)


class Plate(Entity):
    """Pressure plate activated only by its designated agent."""

    def __init__(self, _id, x, y):
        """Initialize the configured object state and dimensions.

        Pressure plate activated only by its designated agent.
        """
        super().__init__(_id, x, y)
        self.pressed = False


class Door(Entity):
    """Passage whose open state follows its corresponding pressure plate."""

    def __init__(self, _id, x, y):
        """Initialize the configured object state and dimensions.

        Passage whose open state follows its corresponding pressure plate.
        """
        super().__init__(_id, x, y)
        self.open = False


class Wall(Entity):
    """Static impassable grid cell."""

    def __init__(self, _id, x, y):
        """Initialize the configured object state and dimensions.

        Static impassable grid cell.
        """
        super().__init__(_id, x, y)


class Goal(Entity):
    """Goal location retaining whether the task has been completed."""

    def __init__(self, _id, x, y):
        """Initialize the configured object state and dimensions.

        Goal location retaining whether the task has been completed.
        """
        super().__init__(_id, x, y)
        self.achieved = False


class PressurePlate(gym.Env):
    """Cooperative navigation task where agents hold doors open using their assigned plates."""

    metadata = {"render.modes": ["human"]}

    def __init__(self, height, width, n_agents, sensor_range, layout):
        """Initialize the configured object state and dimensions.

        Cooperative navigation task where agents hold doors open using their assigned plates.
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
                        np.array([0] * self.action_space_dim), np.array([1] * self.action_space_dim)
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

    def seed(self, seed=None):
        """Initialize the environment's random generator from the optional seed."""
        if seed is not None:
            self.np_random, self._seed = seeding.np_random(seed)

        return self._seed

    def step(self, actions):
        """Apply agent moves in randomized order, update designated plates and doors, and return
        local observations and rewards.

        Reaching the goal with any agent marks the shared goal as achieved; all agents receive
        that completion flag.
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

    def _detect_collision(self, proposed_position):
        """Need to check for collision with (1) grid edge, (2) walls, (3) closed doors (4) other agents"""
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

    def reset(self, seed=None, options=None):
        """Recreate agents, walls, doors, plates, and goal from the configured layout and return
        initial observations.
        """

        # Options are used just for compatibility with gymnasium
        assert options is None, "Options must be None"

        if seed is not None:
            # setting seed
            super().reset(seed=seed, options=options)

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

    def _get_obs(self):
        """Return per-agent local grid observations and associated positional features."""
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

    def _get_flat_grid(self):
        """Encode current entities and door/plate state into the global grid representation."""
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

    def _get_rewards(self):
        """Shape each agent's reward using its current room and distance to its assigned plate or
        final goal.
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

    def _get_curr_room_reward(self, agent_y):
        """Map a vertical agent coordinate to its room index using the layout boundaries."""
        curr_room = None
        for i, room_level in enumerate(self.room_boundaries):
            if agent_y > room_level:
                curr_room = i
                break

        return curr_room

    def _init_render(self):
        """Create the rendering viewer using the environment's grid dimensions."""
        from .rendering import Viewer

        self.viewer = Viewer(self.grid_size)
        self._rendering_initialized = True

    def render(self, mode="human"):
        """Lazily create the viewer and render the current world, optionally returning RGB pixels."""
        if not self._rendering_initialized:
            self._init_render()
        return self.viewer.render(self, mode == "rgb_array")

    def close(self):
        """Close an existing rendering window and release viewer state."""
        if self.viewer:
            self.viewer.close()
