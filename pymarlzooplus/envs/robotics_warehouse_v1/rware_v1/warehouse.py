from __future__ import annotations

from collections import OrderedDict
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

if TYPE_CHECKING:
    from gymnasium.spaces import Space
    from numpy import integer, ndarray


_AXIS_Z = 0
_AXIS_Y = 1
_AXIS_X = 2

_COLLISION_LAYERS = 2

_LAYER_AGENTS = 0
_LAYER_SHELFS = 1


class MultiBinaryAllowZero(gym.spaces.MultiBinary):
    """Multi-binary Gym space that also accepts zero communication bits.

    Args:
        n (Union[int, Sequence[int]]): Number of binary message bits or the message-array
            dimensions; zero allows an empty channel.
        dtype (Any): NumPy-compatible dtype specifier for the binary space elements,
            normally np.int8. Defaults to ``np.int8``.
    """

    def __init__(self, n: Union[int, Sequence[int]], dtype: Any = np.int8) -> None:
        """Initialize a binary message space, including the zero-length case.

        Args:
            n (Union[int, Sequence[int]]): Number of binary message bits or the message-array
                dimensions; zero allows an empty channel.
            dtype (Any): NumPy-compatible dtype specifier for the binary space elements,
                normally np.int8. Defaults to ``np.int8``.

        Returns:
            None: Initializes the instance in place.
        """
        # If n==0, we bypass MultiBinary.__init__ since it enforces n>0.
        if isinstance(n, int) and n == 0:
            # Directly call Space.__init__ with shape (0,)
            gym.spaces.Space.__init__(self, shape=(0,), dtype=dtype)
            self.n = 0  # custom attribute for number of binaries
        else:
            super().__init__(n)

    def sample(self, mask: Optional[Any] = None) -> ndarray:
        """Sample binary messages or return an empty array when the message width is zero.

        Args:
            mask (Optional[Any]): Binary communication vector or sampling mask for the
                corresponding message space. Defaults to ``None``.

        Returns:
            ndarray: Sample binary messages or return an empty array when the message width is
                zero.
        """

        # 'mask' is used just for compatibility with gymnasium
        assert mask is None

        if self.n == 0:
            return np.empty((0,), dtype=self.dtype)
        return super().sample()

    def contains(self, x: ndarray) -> bool:
        """Check the input against the binary space, treating an empty vector as valid for zero
        bits.

        Args:
            x (ndarray): Binary communication vector or sampling mask for the corresponding
                message space.

        Returns:
            bool: Check the input against the binary space, treating an empty vector as valid
                for zero bits.
        """
        if self.n == 0:
            return isinstance(x, np.ndarray) and x.shape == (0,)
        return super().contains(x)

    @property
    def is_np_flattenable(self) -> bool:
        """Report that this space supports NumPy flattening.

        Returns:
            bool: Report that this space supports NumPy flattening.
        """
        # Allow flattening for an empty space.
        return True

    def flatten(self, x: ndarray) -> ndarray:
        """Flatten a binary message, preserving an empty vector for zero-width messages.

        Args:
            x (ndarray): Binary communication vector or sampling mask for the corresponding
                message space.

        Returns:
            ndarray: Flatten a binary message, preserving an empty vector for zero-width
                messages.
        """
        if self.n == 0:
            return np.empty((0,), dtype=self.dtype)
        return np.asarray(x).flatten()

    def unflatten(self, x: ndarray) -> ndarray:
        """Restore the binary-space shape, including zero-length message vectors.

        Args:
            x (ndarray): Binary communication vector or sampling mask for the corresponding
                message space.

        Returns:
            ndarray: Restore the binary-space shape, including zero-length message vectors.
        """
        if self.n == 0:
            return np.empty((0,), dtype=self.dtype)
        return np.asarray(x).reshape(self.shape)


class _VectorWriter:
    """Sequential writer assembling fixed-size flattened observation vectors.

    Args:
        size (int): Number of scalar features allocated in the flat observation vector.
    """

    def __init__(self, size: int) -> None:
        """Allocate a zero observation vector and initialize its write cursor.

        Args:
            size (int): Number of scalar features allocated in the flat observation vector.

        Returns:
            None: Initializes the instance in place.
        """
        self.vector = np.zeros(size, dtype=np.float32)
        self.idx = 0

    def write(self, data: Iterable[float]) -> None:
        """Write successive feature values at the cursor and advance it.

        Args:
            data (Iterable[float]): Consecutive scalar features written into the preallocated
                observation vector.

        Returns:
            None: No value is returned.
        """
        data_size = len(data)
        self.vector[self.idx : self.idx + data_size] = data
        self.idx += data_size

    def skip(self, bits: int) -> None:
        """Advance over zero-filled feature slots without writing values.

        Args:
            bits (int): Number of binary positions used in the encoded value.

        Returns:
            None: No value is returned.
        """
        self.idx += bits


class Action(Enum):
    """Warehouse movement, rotation, no-op, and shelf-toggle actions."""

    NOOP = 0
    FORWARD = 1
    LEFT = 2
    RIGHT = 3
    TOGGLE_LOAD = 4


class Direction(Enum):
    """Agent heading identifiers used for relative movement."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


class RewardType(Enum):
    """Team, individual, and two-stage shelf-delivery reward modes."""

    GLOBAL = 0
    INDIVIDUAL = 1
    TWO_STAGE = 2


class ObserationType(Enum):
    """Supported flattened, dictionary, and image observation representations."""

    DICT = 0
    FLATTENED = 1
    IMAGE = 2
    IMAGE_DICT = 3


class ImageLayer(Enum):
    """Semantic channels available in warehouse image observations."""

    SHELVES = 0  # binary layer indicating shelves (also indicates carried shelves)
    REQUESTS = 1  # binary layer indicating requested shelves
    AGENTS = (
        2  # binary layer indicating agents in the environment (no way to distinguish agents)
    )
    AGENT_DIRECTION = (
        3  # layer indicating agent directions as int (see Direction enum + 1 for values)
    )
    AGENT_LOAD = 4  # binary layer indicating agents with load
    GOALS = 5  # binary layer indicating goal/ delivery locations
    ACCESSIBLE = (
        6  # binary layer indicating accessible cells (all but occupied cells/ out of map)
    )


class Entity:
    """Base warehouse object with a unique identifier and grid coordinates.

    Args:
        id_ (int): Unique integer identifier assigned to the environment entity.
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    def __init__(self, id_: int, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Base warehouse object with a unique identifier and grid coordinates.

        Args:
            id_ (int): Unique integer identifier assigned to the environment entity.
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        self.id = id_
        self.prev_x = None
        self.prev_y = None
        self.x = x
        self.y = y


class Agent(Entity):
    """Warehouse robot tracking heading, messages, carried shelf, and requested movement.

    Args:
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
        dir_ (Direction): Initial warehouse heading used to interpret turn and forward
            actions.
        msg_bits (int): Number of binary communication bits appended to each warehouse agent
            action.
    """

    counter = 0

    def __init__(self, x: int, y: int, dir_: Direction, msg_bits: int) -> None:
        """Initialize the configured object state and dimensions.

        Warehouse robot tracking heading, messages, carried shelf, and requested movement.

        Args:
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.
            dir_ (Direction): Initial warehouse heading used to interpret turn and forward
                actions.
            msg_bits (int): Number of binary communication bits appended to each warehouse agent
                action.

        Returns:
            None: Initializes the instance in place.
        """
        Agent.counter += 1
        super().__init__(Agent.counter, x, y)
        self.dir = dir_
        self.message = np.zeros(msg_bits)
        self.req_action: Optional[Action] = None
        self.carrying_shelf: Optional[Shelf] = None
        self.canceled_action = None
        self.has_delivered = False

    @property
    def collision_layers(self) -> Union[Tuple[int, int], Tuple[int]]:
        """Return occupied collision layers, adding the shelf layer when carrying a shelf.

        Returns:
            Union[Tuple[int, int], Tuple[int]]: occupied collision layers, adding the shelf
                layer when carrying a shelf.
        """
        if self.loaded:
            return _LAYER_AGENTS, _LAYER_SHELFS
        else:
            return (_LAYER_AGENTS,)

    def req_location(self, grid_size: Tuple[int, int]) -> Tuple[int, int]:
        """Compute the requested destination from heading and action, clamped to grid boundaries.

        Args:
            grid_size (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
                ordering used by this operation.

        Returns:
            Tuple[int, int]: Tuple containing ``min(grid_size[1] - 1, self.x + 1)``, ``self.y``
                in that order.
        """
        if self.req_action != Action.FORWARD:
            return self.x, self.y
        elif self.dir == Direction.UP:
            return self.x, max(0, self.y - 1)
        elif self.dir == Direction.DOWN:
            return self.x, min(grid_size[0] - 1, self.y + 1)
        elif self.dir == Direction.LEFT:
            return max(0, self.x - 1), self.y
        elif self.dir == Direction.RIGHT:
            return min(grid_size[1] - 1, self.x + 1), self.y

        raise ValueError(f"Direction is {self.dir}. Should be one of {[v for v in Direction]}")

    def req_direction(self) -> Direction:
        """Compute the requested heading after a left/right turn, preserving it for other actions.

        Returns:
            Direction: Compute the requested heading after a left/right turn, preserving it for
                other actions.
        """
        wraplist = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
        if self.req_action == Action.RIGHT:
            return wraplist[(wraplist.index(self.dir) + 1) % len(wraplist)]
        elif self.req_action == Action.LEFT:
            return wraplist[(wraplist.index(self.dir) - 1) % len(wraplist)]
        else:
            return self.dir


class Shelf(Entity):
    """Transportable shelf with a separate occupancy layer.

    Args:
        x (int): Cartesian grid coordinate of the environment entity.
        y (int): Cartesian grid coordinate of the environment entity.
    """

    counter = 0

    def __init__(self, x: int, y: int) -> None:
        """Initialize the configured object state and dimensions.

        Transportable shelf with a separate occupancy layer.

        Args:
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            None: Initializes the instance in place.
        """
        Shelf.counter += 1
        super().__init__(Shelf.counter, x, y)

    @property
    def collision_layers(self) -> Tuple[int]:
        """Return the shelf occupancy layer used for collision checks.

        Returns:
            Tuple[int]: the shelf occupancy layer used for collision checks.
        """
        return (_LAYER_SHELFS,)


class Warehouse(gym.Env):
    """Multi-agent warehouse with requested-shelf delivery and simultaneous collision resolution.

    Agents use (x, y) coordinates while occupancy arrays use [layer, y, x]. Movement requests
    form a directed graph so chains and cycles can be resolved before positions are committed.

    Args:
        shelf_columns (int): Number of shelf columns, shelf rows, or cells in each shelf
            column.
        column_height (int): Number of shelf columns, shelf rows, or cells in each shelf
            column.
        shelf_rows (int): Number of shelf columns, shelf rows, or cells in each shelf
            column.
        n_agents (int): Number of agents represented by the joint input or environment.
        msg_bits (int): Number of binary communication bits appended to each warehouse agent
            action.
        sensor_range (int): Observation radius around an agent, measured in grid cells.
        request_queue_size (int): Number of simultaneously requested shelves in the delivery
            task.
        max_inactivity_steps (Optional[int]): Maximum steps without a successful delivery
            before the warehouse episode ends.
        max_steps (Optional[int]): Maximum number of environment transitions before the
            episode is truncated.
        reward_type (RewardType): Warehouse reward allocation rule for successful shelf
            deliveries.
        layout (Optional[str]): Text map containing shelf, goal, and free-space characters;
            None generates a layout from dimensions. Defaults to ``None``.
        observation_type (ObserationType): Warehouse observation representation selected by
            the bundled observation-mode enum. Defaults to ``ObserationType.FLATTENED``.
        image_observation_layers (Sequence[ImageLayer]): Ordered warehouse feature channels
            included in image observations. Defaults to ``(ImageLayer.SHELVES,
            ImageLayer.REQUESTS, ImageLayer.AGENTS, ImageLayer.GOALS,
            ImageLayer.ACCESSIBLE)``.
        image_observation_directional (bool): Whether spatial observations are rotated to
            align with the agent heading. Defaults to ``True``.
        normalised_coordinates (bool): Whether location features are scaled by the grid
            dimensions. Defaults to ``False``.

    Attributes:
        np_random (np.random.Generator): Gymnasium-owned stream for robot positions,
            headings, and initial/replacement requests. Explicit reset or legacy seeds
            restart this stream; unseeded resets continue it without using global NumPy state.
    """

    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(
        self,
        shelf_columns: int,
        column_height: int,
        shelf_rows: int,
        n_agents: int,
        msg_bits: int,
        sensor_range: int,
        request_queue_size: int,
        max_inactivity_steps: Optional[int],
        max_steps: Optional[int],
        reward_type: RewardType,
        layout: Optional[str] = None,
        observation_type: ObserationType = ObserationType.FLATTENED,
        image_observation_layers: Sequence[ImageLayer] = (
            ImageLayer.SHELVES,
            ImageLayer.REQUESTS,
            ImageLayer.AGENTS,
            ImageLayer.GOALS,
            ImageLayer.ACCESSIBLE,
        ),
        image_observation_directional: bool = True,
        normalised_coordinates: bool = False,
    ) -> None:
        """The robotic warehouse environment

        Creates a grid world where multiple agents (robots)
        are supposed to collect shelfs, bring them to a goal
        and then return them.
        .. note:
            The grid looks like this:

            shelf
            columns
                vv
            ----------
            -XX-XX-XX-        ^
            -XX-XX-XX-  Column Height
            -XX-XX-XX-        v
            ----------
            -XX----XX-   <            -XX----XX-   <- Shelf Rows
            -XX----XX-   </
            ----------
            ----GG----

            G: is the goal positions where agents are rewarded if
            they bring the correct shelfs.

            The final grid size will be
            height: (column_height + 1) * shelf_rows + 2
            width: (2 + 1) * shelf_columns + 1

            The bottom-middle column will be removed to allow for
            robot queuing next to the goal locations

        :param shelf_columns: Number of columns in the warehouse
        :type shelf_columns: int
        :param column_height: Column height in the warehouse
        :type column_height: int
        :param shelf_rows: Number of columns in the warehouse
        :type shelf_rows: int
        :param n_agents: Number of spawned and controlled agents
        :type n_agents: int
        :param msg_bits: Number of communication bits for each agent
        :type msg_bits: int
        :param sensor_range: Range of each agents observation
        :type sensor_range: int
        :param request_queue_size: How many shelfs are simultaneously requested
        :type request_queue_size: int
        :param max_inactivity: Number of steps without a delivered shelf until environment finishes
        :type max_inactivity: Optional[int]
        :param reward_type: Specifies if agents are rewarded individually or globally
        :type reward_type: RewardType
        :param layout: A string for a custom warehouse layout. X are shelve locations, dots are corridors, and g are the goal locations. Ignores shelf_columns, shelf_height and shelf_rows when used.
        :type layout: str
        :param observation_type: Specifies type of observations
        :param image_observation_layers: Specifies types of layers observed if image-observations
            are used
        :type image_observation_layers: List[ImageLayer]
        :param image_observation_directional: Specifies whether image observations should be
            rotated to be directional (agent perspective) if image-observations are used
        :type image_observation_directional: bool
        :param normalised_coordinates: Specifies whether absolute coordinates should be normalised
            with respect to total warehouse size
        :type normalised_coordinates: bool

        Args:
            shelf_columns (int): Number of shelf columns, shelf rows, or cells in each shelf
                column.
            column_height (int): Number of shelf columns, shelf rows, or cells in each shelf
                column.
            shelf_rows (int): Number of shelf columns, shelf rows, or cells in each shelf
                column.
            n_agents (int): Number of agents represented by the joint input or environment.
            msg_bits (int): Number of binary communication bits appended to each warehouse agent
                action.
            sensor_range (int): Observation radius around an agent, measured in grid cells.
            request_queue_size (int): Number of simultaneously requested shelves in the delivery
                task.
            max_inactivity_steps (Optional[int]): Maximum steps without a successful delivery
                before the warehouse episode ends.
            max_steps (Optional[int]): Maximum number of environment transitions before the
                episode is truncated.
            reward_type (RewardType): Warehouse reward allocation rule for successful shelf
                deliveries.
            layout (Optional[str]): Text map containing shelf, goal, and free-space characters;
                None generates a layout from dimensions. Defaults to ``None``.
            observation_type (ObserationType): Warehouse observation representation selected by
                the bundled observation-mode enum. Defaults to ``ObserationType.FLATTENED``.
            image_observation_layers (Sequence[ImageLayer]): Ordered warehouse feature channels
                included in image observations. Defaults to ``(ImageLayer.SHELVES,
                ImageLayer.REQUESTS, ImageLayer.AGENTS, ImageLayer.GOALS,
                ImageLayer.ACCESSIBLE)``.
            image_observation_directional (bool): Whether spatial observations are rotated to
                align with the agent heading. Defaults to ``True``.
            normalised_coordinates (bool): Whether location features are scaled by the grid
                dimensions. Defaults to ``False``.

        Returns:
            None: Initializes the instance in place.
        """

        self.goals: List[Tuple[int, int]] = []

        if not layout:
            self._make_layout_from_params(shelf_columns, shelf_rows, column_height)
        else:
            self._make_layout_from_str(layout)

        self.n_agents = n_agents
        self.msg_bits = msg_bits
        self.sensor_range = sensor_range
        self.max_inactivity_steps: Optional[int] = max_inactivity_steps
        self.reward_type = reward_type
        self.reward_range = (0, 1)

        self._cur_inactive_steps = None
        self._cur_steps = 0
        self.max_steps = max_steps

        self.normalised_coordinates = normalised_coordinates

        sa_action_space = [len(Action), *msg_bits * (2,)]
        if len(sa_action_space) == 1:
            sa_action_space = spaces.Discrete(sa_action_space[0])
        else:
            sa_action_space = spaces.MultiDiscrete(sa_action_space)
        self.action_space = spaces.Tuple(tuple(n_agents * [sa_action_space]))

        self.request_queue_size = request_queue_size
        self.request_queue = []

        self.agents: List[Agent] = []

        # default values:
        self.fast_obs = None
        self.image_obs = None
        self.image_dict_obs = None
        self.observation_space = None
        if observation_type == ObserationType.IMAGE:
            self.observation_space = self._use_image_obs(
                image_observation_layers, image_observation_directional
            )
        elif observation_type == ObserationType.IMAGE_DICT:
            self.observation_space = self._use_image_dict_obs(
                image_observation_layers, image_observation_directional
            )

        else:
            # used for the DICT observation type and needed as preceding stype to generate
            # FLATTENED observations as well
            self.observation_space = self._use_slow_obs()

            # for performance reasons, we
            # can flatten the obs vector
            if observation_type == ObserationType.FLATTENED:
                self.observation_space = self._use_fast_obs()

        self.global_image = None
        self.renderer = None

    def _make_layout_from_params(
        self, shelf_columns: int, shelf_rows: int, column_height: int
    ) -> None:
        """Generate shelf blocks, highway cells, and delivery goals from the warehouse dimensions.

        Args:
            shelf_columns (int): Number of shelf columns, shelf rows, or cells in each shelf
                column.
            shelf_rows (int): Number of shelf columns, shelf rows, or cells in each shelf
                column.
            column_height (int): Number of shelf columns, shelf rows, or cells in each shelf
                column.

        Returns:
            None: No value is returned.
        """
        assert shelf_columns % 2 == 1, "Only odd number of shelf columns is supported"

        self.grid_size = (
            (column_height + 1) * shelf_rows + 2,
            (2 + 1) * shelf_columns + 1,
        )
        self.column_height = column_height
        self.grid = np.zeros((_COLLISION_LAYERS, *self.grid_size), dtype=np.int32)
        self.goals = [
            (self.grid_size[1] // 2 - 1, self.grid_size[0] - 1),
            (self.grid_size[1] // 2, self.grid_size[0] - 1),
        ]

        self.highways = np.zeros(self.grid_size, dtype=np.int32)

        highway_func = lambda x, y: (
            (x % 3 == 0)  # vertical highways
            or (y % (self.column_height + 1) == 0)  # horizontal highways
            or (y == self.grid_size[0] - 1)  # delivery row
            or (  # remove a box for queuing
                (y > self.grid_size[0] - (self.column_height + 3))
                and ((x == self.grid_size[1] // 2 - 1) or (x == self.grid_size[1] // 2))
            )
        )
        for x in range(self.grid_size[1]):
            for y in range(self.grid_size[0]):
                self.highways[y, x] = highway_func(x, y)

    def _make_layout_from_str(self, layout: str) -> None:
        """Parse a textual warehouse layout into dimensions, shelf locations, highways, and goals.

        Args:
            layout (str): Text map containing shelf, goal, and free-space characters; None
                generates a layout from dimensions.

        Returns:
            None: No value is returned.
        """
        layout = layout.strip()
        layout = layout.replace(" ", "")
        grid_height = layout.count("\n") + 1
        lines = layout.split("\n")
        grid_width = len(lines[0])
        for line in lines:
            assert len(line) == grid_width, "Layout must be rectangular"

        self.grid_size = (grid_height, grid_width)
        self.grid = np.zeros((_COLLISION_LAYERS, *self.grid_size), dtype=np.int32)
        self.highways = np.zeros(self.grid_size, dtype=np.int32)

        for y, line in enumerate(lines):
            for x, char in enumerate(line):
                assert char.lower() in "gx."
                if char.lower() == "g":
                    self.goals.append((x, y))
                    self.highways[y, x] = 1
                elif char.lower() == ".":
                    self.highways[y, x] = 1

        assert len(self.goals) >= 1, "At least one goal is required"

    def _use_image_obs(
        self, image_observation_layers: Sequence[ImageLayer], directional: bool = True
    ) -> Space:
        """Set image observation space
        :param image_observation_layers (List[ImageLayer]): list of layers to use as image channels
        :param directional (bool): flag whether observations should be directional (pointing in
            the direction of agent or north-wise)

        Args:
            image_observation_layers (Sequence[ImageLayer]): Ordered warehouse feature channels
                included in the image observation.
            directional (bool): Whether spatial observations are rotated to align with the agent
                heading. Defaults to ``True``.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        self.image_obs = True
        self.fast_obs = False
        self.image_dict_obs = True
        self.image_observation_directional = directional
        self.image_observation_layers = image_observation_layers

        observation_shape = (1 + 2 * self.sensor_range, 1 + 2 * self.sensor_range)

        layers_min = []
        layers_max = []
        for layer in image_observation_layers:
            if layer == ImageLayer.AGENT_DIRECTION:
                # directions as int
                layer_min = np.zeros(observation_shape, dtype=np.float32)
                layer_max = np.ones(observation_shape, dtype=np.float32) * max(
                    [d.value + 1 for d in Direction]
                )
            else:
                # binary layer
                layer_min = np.zeros(observation_shape, dtype=np.float32)
                layer_max = np.ones(observation_shape, dtype=np.float32)
            layers_min.append(layer_min)
            layers_max.append(layer_max)

        # total observation
        min_obs = np.stack(layers_min)
        max_obs = np.stack(layers_max)
        return spaces.Tuple(
            tuple([spaces.Box(min_obs, max_obs, dtype=np.float32)] * self.n_agents)
        )

    def _use_image_dict_obs(
        self, image_observation_layers: Sequence[ImageLayer], directional: bool = True
    ) -> Space:
        """Get image dictionary observation with image and flattened feature vector
        :param image_observation_layers (List[ImageLayer]): list of layers to use as image channels
        :param directional (bool): flag whether observations should be directional (pointing in
            the direction of agent or north-wise)

        Args:
            image_observation_layers (Sequence[ImageLayer]): Ordered warehouse feature channels
                included in the image observation.
            directional (bool): Whether spatial observations are rotated to align with the agent
                heading. Defaults to ``True``.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        image_obs_space = self._use_image_obs(image_observation_layers, directional)[0]
        self.image_obs = False
        self.image_dict_obs = True
        feature_space = spaces.Dict(
            OrderedDict(
                {
                    "direction": spaces.Discrete(4),
                    "on_highway": spaces.MultiBinary(1),
                    "carrying_shelf": spaces.MultiDiscrete([2]),
                }
            )
        )

        feature_flat_dim = spaces.flatdim(feature_space)
        feature_space = spaces.Box(
            low=-float("inf"),
            high=float("inf"),
            shape=(feature_flat_dim,),
            dtype=np.float32,
        )

        return spaces.Tuple(
            tuple(
                [
                    spaces.Dict({"image": image_obs_space, "features": feature_space})
                    for _ in range(self.n_agents)
                ]
            )
        )

    def _use_slow_obs(self) -> Space:
        """Construct nested dictionary observation spaces for agent state and nearby entities.

        A disabled message channel uses an empty int8 Box, which contributes zero
        flattened features and passes Gymnasium's recursive space checks. MultiBinary
        requires strictly positive dimensions, including for its subclasses.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        self.fast_obs = False

        # Match Gymnasium flatten: coordinate categories, carrying category, heading, road.
        location_width = 2 if self.normalised_coordinates else sum(self.grid_size)
        self._obs_bits_for_self = location_width + 2 + len(Direction) + 1
        self._obs_bits_per_agent = 1 + len(Direction) + self.msg_bits
        self._obs_bits_per_shelf = 2
        self._obs_bits_for_requests = 2

        self._obs_sensor_locations = (1 + 2 * self.sensor_range) ** 2

        self._obs_length = (
            self._obs_bits_for_self
            + self._obs_sensor_locations * self._obs_bits_per_agent
            + self._obs_sensor_locations * self._obs_bits_per_shelf
        )

        if self.normalised_coordinates:
            location_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(2,),
                dtype=np.float32,
            )
        else:
            location_space = spaces.MultiDiscrete([self.grid_size[1], self.grid_size[0]])

        return spaces.Tuple(
            tuple(
                [
                    spaces.Dict(
                        OrderedDict(
                            {
                                "self": spaces.Dict(
                                    OrderedDict(
                                        {
                                            "location": location_space,
                                            "carrying_shelf": spaces.MultiDiscrete([2]),
                                            "direction": spaces.Discrete(4),
                                            "on_highway": spaces.MultiBinary(1),
                                        }
                                    )
                                ),
                                "sensors": spaces.Tuple(
                                    self._obs_sensor_locations
                                    * (
                                        spaces.Dict(
                                            OrderedDict(
                                                {
                                                    "has_agent": spaces.MultiBinary(1),
                                                    "direction": spaces.Discrete(4),
                                                    "local_message": (
                                                        spaces.Box(
                                                            low=0,
                                                            high=1,
                                                            shape=(0,),
                                                            dtype=np.int8,
                                                        )
                                                        if self.msg_bits == 0
                                                        else MultiBinaryAllowZero(self.msg_bits)
                                                    ),
                                                    "has_shelf": spaces.MultiBinary(1),
                                                    "shelf_requested": spaces.MultiBinary(1),
                                                }
                                            )
                                        ),
                                    )
                                ),
                            }
                        )
                    )
                    for _ in range(self.n_agents)
                ]
            )
        )

    def _use_fast_obs(self) -> Optional[Space]:
        """Construct flattened observation spaces and cache their fixed vector widths.

        Returns:
            Optional[Space]: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        if self.fast_obs:
            return

        self.fast_obs = True
        ma_spaces = []

        _observation_space = self.observation_space.spaces

        for sa_obs in _observation_space:
            flatdim = spaces.flatdim(sa_obs)
            ma_spaces += [
                spaces.Box(
                    low=-float("inf"),
                    high=float("inf"),
                    shape=(flatdim,),
                    dtype=np.float32,
                )
            ]

        return spaces.Tuple(tuple(ma_spaces))

    def _is_highway(self, x: int, y: int) -> integer:
        """Return whether Cartesian cell (x, y) belongs to a warehouse highway.

        Args:
            x (int): Cartesian grid coordinate of the environment entity.
            y (int): Cartesian grid coordinate of the environment entity.

        Returns:
            integer: NumPy integer highway indicator at Cartesian cell (x, y); nonzero means the
                cell is a highway.
        """
        return self.highways[y, x]

    def _make_img_obs(self, agent: Agent) -> ndarray:
        """Crop the selected image channels around an agent and optionally rotate them to its
        heading.

        Args:
            agent (Agent): Warehouse robot whose orientation, carrying state, and neighborhood
                are encoded.

        Returns:
            ndarray: Crop the selected image channels around an agent and optionally rotate them
                to its heading.
        """
        # write image observations
        if agent.id == 1:
            layers = []
            # first agent's observation --> update global observation layers
            for layer_type in self.image_observation_layers:
                if layer_type == ImageLayer.SHELVES:
                    layer = self.grid[_LAYER_SHELFS].copy().astype(np.float32)
                    # set all occupied shelf cells to 1.0 (instead of shelf ID)
                    layer[layer > 0.0] = 1.0
                elif layer_type == ImageLayer.REQUESTS:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for requested_shelf in self.request_queue:
                        layer[requested_shelf.y, requested_shelf.x] = 1.0
                elif layer_type == ImageLayer.AGENTS:
                    layer = self.grid[_LAYER_AGENTS].copy().astype(np.float32)
                    # set all occupied agent cells to 1.0 (instead of agent ID)
                    layer[layer > 0.0] = 1.0
                elif layer_type == ImageLayer.AGENT_DIRECTION:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for ag in self.agents:
                        agent_direction = ag.dir.value + 1
                        layer[ag.x, ag.y] = float(agent_direction)
                elif layer_type == ImageLayer.AGENT_LOAD:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for ag in self.agents:
                        if ag.carrying_shelf is not None:
                            layer[ag.x, ag.y] = 1.0
                elif layer_type == ImageLayer.GOALS:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for goal_y, goal_x in self.goals:
                        layer[goal_x, goal_y] = 1.0
                elif layer_type == ImageLayer.ACCESSIBLE:
                    layer = np.ones(self.grid_size, dtype=np.float32)
                    for ag in self.agents:
                        layer[ag.y, ag.x] = 0.0
                # pad with 0s for out-of-map cells
                layer = np.pad(layer, self.sensor_range, mode="constant")
                layers.append(layer)
            self.global_layers = np.stack(layers)

        # global information was generated --> get information for agent
        start_x = agent.y
        end_x = agent.y + 2 * self.sensor_range + 1
        start_y = agent.x
        end_y = agent.x + 2 * self.sensor_range + 1
        obs = self.global_layers[:, start_x:end_x, start_y:end_y]

        if self.image_observation_directional:
            # rotate image to be in direction of agent
            if agent.dir == Direction.DOWN:
                # rotate by 180 degrees (clockwise)
                obs = np.rot90(obs, k=2, axes=(1, 2))
            elif agent.dir == Direction.LEFT:
                # rotate by 90 degrees (clockwise)
                obs = np.rot90(obs, k=3, axes=(1, 2))
            elif agent.dir == Direction.RIGHT:
                # rotate by 270 degrees (clockwise)
                obs = np.rot90(obs, k=1, axes=(1, 2))
            # no rotation needed for the UP direction
        return obs

    def _make_obs(self, agent: Agent) -> Union[ndarray, Dict[str, Any]]:
        """Encode an agent's state and nearby robots/shelves using the configured observation
        representation.

        Dictionary, flattened-vector, image, and combined image/feature paths expose the same
        underlying warehouse state. Dictionary sensors use owned empty int8 arrays when
        communication is disabled, matching their zero-width Box even at vacant cells.
        Positive-width messages retain their existing binary values and ownership.

        Args:
            agent (Agent): Warehouse robot whose orientation, carrying state, and neighborhood
                are encoded.

        Returns:
            Union[ndarray, Dict[str, Any]]: Flat or image observation array, or structured
                observation mapping, according to observation_type.
        """
        if self.image_obs:
            return self._make_img_obs(agent)
        elif self.image_dict_obs:
            image_obs = self._make_img_obs(agent)
            feature_obs = _VectorWriter(
                self.observation_space[agent.id - 1]["features"].shape[0]
            )
            direction = np.zeros(4)
            direction[agent.dir.value] = 1.0
            feature_obs.write(direction)
            feature_obs.write(
                [int(self._is_highway(agent.x, agent.y)), int(agent.carrying_shelf is not None)]
            )
            return {
                "image": image_obs,
                "features": feature_obs.vector,
            }

        min_x = agent.x - self.sensor_range
        max_x = agent.x + self.sensor_range + 1

        min_y = agent.y - self.sensor_range
        max_y = agent.y + self.sensor_range + 1

        # sensors
        if (
            (min_x < 0)
            or (min_y < 0)
            or (max_x > self.grid_size[1])
            or (max_y > self.grid_size[0])
        ):
            padded_agents = np.pad(self.grid[_LAYER_AGENTS], self.sensor_range, mode="constant")
            padded_shelfs = np.pad(self.grid[_LAYER_SHELFS], self.sensor_range, mode="constant")
            # + self.sensor_range due to padding
            min_x += self.sensor_range
            max_x += self.sensor_range
            min_y += self.sensor_range
            max_y += self.sensor_range

        else:
            padded_agents = self.grid[_LAYER_AGENTS]
            padded_shelfs = self.grid[_LAYER_SHELFS]

        agents = padded_agents[min_y:max_y, min_x:max_x].reshape(-1)
        shelfs = padded_shelfs[min_y:max_y, min_x:max_x].reshape(-1)

        if self.fast_obs:
            # write flattened observations
            obs = _VectorWriter(self.observation_space[agent.id - 1].shape[0])

            if self.normalised_coordinates:
                obs.write([
                    agent.x / (self.grid_size[1] - 1),
                    agent.y / (self.grid_size[0] - 1),
                ])
            else:
                # MultiDiscrete flattening emits a separate one-hot for each coordinate.
                axes = ((agent.x, self.grid_size[1]), (agent.y, self.grid_size[0]))
                for coordinate, size in axes:
                    obs.skip(coordinate)
                    obs.write([1.0])
                    obs.skip(size - coordinate - 1)
            carrying = int(agent.carrying_shelf is not None)
            obs.write([1 - carrying, carrying])
            direction = np.zeros(4)
            direction[agent.dir.value] = 1.0
            obs.write(direction)
            obs.write([int(self._is_highway(agent.x, agent.y))])

            for i, (id_agent, id_shelf) in enumerate(zip(agents, shelfs)):
                if id_agent == 0:
                    obs.skip(1)
                    obs.write([1.0])
                    obs.skip(3 + self.msg_bits)
                else:
                    obs.write([1.0])
                    direction = np.zeros(4)
                    direction[self.agents[id_agent - 1].dir.value] = 1.0
                    obs.write(direction)
                    if self.msg_bits > 0:
                        obs.write(self.agents[id_agent - 1].message)
                if id_shelf == 0:
                    obs.skip(2)
                else:
                    obs.write([1.0, int(self.shelfs[id_shelf - 1] in self.request_queue)])

            return obs.vector

        # write dictionary observations
        obs = {}
        if self.normalised_coordinates:
            agent_x = agent.x / (self.grid_size[1] - 1)
            agent_y = agent.y / (self.grid_size[0] - 1)
        else:
            agent_x = agent.x
            agent_y = agent.y
        # --- self data
        obs["self"] = {
            "location": np.array(
                [agent_x, agent_y],
                dtype=np.float32 if self.normalised_coordinates else np.int64,
            ),
            "carrying_shelf": [int(agent.carrying_shelf is not None)],
            "direction": agent.dir.value,
            "on_highway": [int(self._is_highway(agent.x, agent.y))],
        }
        # --- sensor data
        obs["sensors"] = tuple({} for _ in range(self._obs_sensor_locations))

        # find neighboring agents
        for i, id_ in enumerate(agents):
            if id_ == 0:
                obs["sensors"][i]["has_agent"] = [0]
                obs["sensors"][i]["direction"] = 0
            else:
                obs["sensors"][i]["has_agent"] = [1]
                obs["sensors"][i]["direction"] = self.agents[id_ - 1].dir.value

            if self.msg_bits == 0:
                # Both occupied and vacant cells must match the empty Box's int8 dtype.
                obs["sensors"][i]["local_message"] = np.empty((0,), dtype=np.int8)
            elif id_ == 0:
                obs["sensors"][i]["local_message"] = self.msg_bits * [0]
            else:
                obs["sensors"][i]["local_message"] = self.agents[id_ - 1].message

        # find neighboring shelfs:
        for i, id_ in enumerate(shelfs):
            if id_ == 0:
                obs["sensors"][i]["has_shelf"] = [0]
                obs["sensors"][i]["shelf_requested"] = [0]
            else:
                obs["sensors"][i]["has_shelf"] = [1]
                obs["sensors"][i]["shelf_requested"] = [
                    int(self.shelfs[id_ - 1] in self.request_queue)
                ]

        return obs

    def _recalc_grid(self) -> None:
        """Rebuild agent and shelf occupancy layers from current entity coordinates.

        Returns:
            None: No value is returned.
        """
        self.grid[:] = 0
        for s in self.shelfs:
            self.grid[_LAYER_SHELFS, s.y, s.x] = s.id

        for a in self.agents:
            self.grid[_LAYER_AGENTS, a.y, a.x] = a.id

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Tuple[Union[ndarray, Dict[str, Any]], ...], Dict[str, Any]]:
        """Recreate shelves, sample robot positions/headings and delivery requests, and return
        initial observations and info.

        All draws use the environment's own generator, including later request replacements
        during step(). Positions and initial requests are sampled without replacement.

        Args:
            seed (Optional[int]): Nonnegative integer that restarts the owned stream before
                sampling. None continues the current stream, lazily creating it if needed.
                Defaults to None. Unrelated NumPy draws and other environments have no effect.
            options (Optional[Dict[str, Any]]): Reserved Gymnasium options; must be None.

        Returns:
            Tuple[Tuple[Union[ndarray, Dict[str, Any]], ...], Dict[str, Any]]: Observations
                in agent order using the configured representation, and an empty info dict.

        Raises:
            AssertionError: Options is not None.
            gym.error.Error: The supplied seed is not a nonnegative Python integer.
        """

        # Options are used just for compatibility with gymnasium
        assert options is None, "Options must be None"

        if seed is not None:
            # setting seed
            super().reset(seed=seed, options=options)

        Shelf.counter = 0
        Agent.counter = 0
        self._cur_inactive_steps = 0
        self._cur_steps = 0

        # make the shelfs
        self.shelfs = [
            Shelf(x, y)
            for y, x in zip(
                np.indices(self.grid_size)[0].reshape(-1),
                np.indices(self.grid_size)[1].reshape(-1),
            )
            if not self._is_highway(x, y)
        ]

        # spawn agents at random locations
        agent_locs = self.np_random.choice(
            np.arange(self.grid_size[0] * self.grid_size[1]),
            size=self.n_agents,
            replace=False,
        )
        agent_locs = np.unravel_index(agent_locs, self.grid_size)
        # and direction
        agent_dirs = self.np_random.choice(np.array([d for d in Direction]), size=self.n_agents)
        self.agents = [
            Agent(x, y, dir_, self.msg_bits) for y, x, dir_ in zip(*agent_locs, agent_dirs)
        ]

        self._recalc_grid()

        self.request_queue = list(
            self.np_random.choice(
                np.array(self.shelfs),
                size=self.request_queue_size,
                replace=False,
            )
        )

        # Dictionary returned just for compatibility with gymnasium
        return tuple([self._make_obs(agent) for agent in self.agents]), {}

    def step(
        self, actions: List[Action]
    ) -> Tuple[List[np.ndarray], List[float], List[bool], List[bool], Dict]:
        """Resolve requested moves jointly, update carried shelves, and reward requested-shelf
        deliveries.

        Movement chains and cycles are selected before positions change; direct two-agent swaps
        are rejected. Delivered requests are replaced, and horizon/inactivity counters determine
        episode completion. Replacement requests advance the same owned random stream as reset,
        so replaying a seed and actions reproduces deliveries independently of global NumPy draws.

        Args:
            actions (List[Action]): Discrete action or joint action in the action ordering
                exposed by this environment.

        Returns:
            Tuple[List[np.ndarray], List[float], List[bool], List[bool], Dict]: Tuple containing
                ``new_obs``, ``list(rewards)``, ``dones``, ``truncated``, ``info`` in that
                order.
        """
        assert len(actions) == len(self.agents)

        for agent, action in zip(self.agents, actions):
            if self.msg_bits > 0:
                agent.req_action = Action(action[0])
                agent.message[:] = action[1:]
            else:
                agent.req_action = Action(action)

        commited_agents = set()

        # Nodes are occupied/requested cells and edges are proposed moves. Resolve
        # connected movement dependencies before mutating any agent position.
        G = nx.DiGraph()

        for agent in self.agents:
            start = agent.x, agent.y
            target = agent.req_location(self.grid_size)

            if (
                agent.carrying_shelf
                and start != target
                and self.grid[_LAYER_SHELFS, target[1], target[0]]
                and not (
                    self.grid[_LAYER_AGENTS, target[1], target[0]]
                    and self.agents[
                        self.grid[_LAYER_AGENTS, target[1], target[0]] - 1
                    ].carrying_shelf
                )
            ):
                # there's a standing shelf at the target location,
                # our agent is carrying a shelf, so there's no way
                # this movement can succeed. Cancel it.
                agent.req_action = Action.NOOP
                G.add_edge(start, start)
            else:
                G.add_edge(start, target)

        wcomps = [G.subgraph(c).copy() for c in nx.weakly_connected_components(G)]

        for comp in wcomps:
            try:
                # if we find a cycle in this component, we have to
                # commit all nodes in that cycle, and nothing else
                cycle = nx.algorithms.find_cycle(comp)
                # Longer cycles can rotate through vacated cells simultaneously. A direct
                # two-agent swap would pass robots through each other and is rejected.
                if len(cycle) == 2:
                    # we have a situation like this: [A] <-> [B]
                    # which is physically impossible. so skip
                    continue
                for edge in cycle:
                    start_node = edge[0]
                    agent_id = self.grid[_LAYER_AGENTS, start_node[1], start_node[0]]
                    if agent_id > 0:
                        commited_agents.add(agent_id)
            except nx.NetworkXNoCycle:
                longest_path = nx.algorithms.dag_longest_path(comp)
                for x, y in longest_path:
                    agent_id = self.grid[_LAYER_AGENTS, y, x]
                    if agent_id:
                        commited_agents.add(agent_id)

        commited_agents = set([self.agents[id_ - 1] for id_ in commited_agents])
        failed_agents = set(self.agents) - commited_agents

        for agent in failed_agents:
            assert agent.req_action == Action.FORWARD
            agent.req_action = Action.NOOP

        rewards = np.zeros(self.n_agents)

        for agent in self.agents:
            agent.prev_x, agent.prev_y = agent.x, agent.y

            if agent.req_action == Action.FORWARD:
                agent.x, agent.y = agent.req_location(self.grid_size)
                if agent.carrying_shelf:
                    agent.carrying_shelf.x, agent.carrying_shelf.y = agent.x, agent.y
            elif agent.req_action in [Action.LEFT, Action.RIGHT]:
                agent.dir = agent.req_direction()
            elif agent.req_action == Action.TOGGLE_LOAD and not agent.carrying_shelf:
                shelf_id = self.grid[_LAYER_SHELFS, agent.y, agent.x]
                if shelf_id:
                    agent.carrying_shelf = self.shelfs[shelf_id - 1]
            elif agent.req_action == Action.TOGGLE_LOAD and agent.carrying_shelf:
                if not self._is_highway(agent.x, agent.y):
                    agent.carrying_shelf = None
                    if agent.has_delivered and self.reward_type == RewardType.TWO_STAGE:
                        rewards[agent.id - 1] += 0.5

                    agent.has_delivered = False

        self._recalc_grid()

        shelf_delivered = False
        for y, x in self.goals:
            shelf_id = self.grid[_LAYER_SHELFS, x, y]
            if not shelf_id:
                continue
            shelf = self.shelfs[shelf_id - 1]

            if shelf not in self.request_queue:
                continue
            # a shelf was successfully derived.
            shelf_delivered = True
            # remove from queue and replace it
            candidates = np.array([s for s in self.shelfs if s not in self.request_queue])
            new_request = self.np_random.choice(candidates)
            self.request_queue[self.request_queue.index(shelf)] = new_request
            # also reward the agents
            if self.reward_type == RewardType.GLOBAL:
                rewards += 1
            elif self.reward_type == RewardType.INDIVIDUAL:
                agent_id = self.grid[_LAYER_AGENTS, x, y]
                rewards[agent_id - 1] += 1
            elif self.reward_type == RewardType.TWO_STAGE:
                agent_id = self.grid[_LAYER_AGENTS, x, y]
                self.agents[agent_id - 1].has_delivered = True
                rewards[agent_id - 1] += 0.5

        if shelf_delivered:
            self._cur_inactive_steps = 0
        else:
            self._cur_inactive_steps += 1
        self._cur_steps += 1

        # Shelf requests are replenished, so this is a continuing task. Interaction
        # and inactivity budgets stop collection without making the last state terminal.
        limit_reached = bool(
            (self.max_inactivity_steps and self._cur_inactive_steps >= self.max_inactivity_steps)
            or (self.max_steps and self._cur_steps >= self.max_steps)
        )
        dones = [False] * self.n_agents
        truncated = [limit_reached] * self.n_agents

        new_obs = [self._make_obs(agent) for agent in self.agents]
        info = {}
        return new_obs, list(rewards), dones, truncated, info

    def render(self, mode: str = "human") -> Union[ndarray, bool]:
        """Lazily create the viewer and render the current world, optionally returning RGB pixels.

        Args:
            mode (str): Operation or rendering mode selected by the caller. Defaults to
                ``'human'``.

        Returns:
            Union[ndarray, bool]: RGB image array in rgb_array mode; otherwise the viewer
                open-state flag after drawing the frame.
        """
        if not self.renderer:
            from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.rendering import (
                Viewer,
            )

            self.renderer = Viewer(self.grid_size)
        return self.renderer.render(self, return_rgb_array=mode == "rgb_array")

    def close(self) -> None:
        """Close an existing rendering window and release viewer state.

        Returns:
            None: Closes the wrapped environment or rendering resources.
        """
        if self.renderer:
            self.renderer.close()

    def seed(self, seed: Optional[int] = None) -> None:
        """Restart the owned stream through the legacy seeding API without resetting the task.

        A following reset() uses this stream just as reset(seed=seed) would. Request
        replacements during step() also use it; global NumPy randomness is unaffected.

        Args:
            seed (Optional[int]): Nonnegative integer that restarts subsequent sampling.
                None leaves the current generator and its position unchanged. Defaults to None.

        Returns:
            None: Replaces only the generator; this call leaves the current task state unchanged.

        Raises:
            gym.error.Error: The supplied seed is not a nonnegative Python integer.
        """
        if seed is not None:
            self._np_random, seed = seeding.np_random(seed)

    def get_global_image(
        self,
        image_layers: Sequence[ImageLayer] = (
            ImageLayer.SHELVES,
            ImageLayer.GOALS,
        ),
        recompute: bool = False,
        pad_to_shape: Optional[Tuple[int, int]] = None,
    ) -> ndarray:
        """Get global image observation
        :param image_layers: image layers to include in global image
        :param recompute: bool whether image should be recomputed or taken from last computation
            (for default params, image will be constant for environment so no recomputation needed
             but if agent or request information is included, then should be recomputed)
         :param pad_to_shape: if given than pad environment global image shape into this
             shape (if doesn't fit throw exception)

        Args:
            image_layers (Sequence[ImageLayer]): Ordered warehouse feature channels included in
                the image observation. Defaults to ``(ImageLayer.SHELVES, ImageLayer.GOALS)``.
            recompute (bool): Whether to enable the named diagnostic, rendering, recomputation,
                or plotting behavior. Defaults to ``False``.
            pad_to_shape (Optional[Tuple[int, int]]): Two-dimensional grid or image extent in
                the coordinate ordering used by this operation. Defaults to ``None``.

        Returns:
            ndarray: Get global image observation :param image_layers: image layers to include
                in global image :param recompute: bool whether image should be recomputed or
                taken from last computation     (for default params, image will be constant for
                environment so no recomputation needed      but if agent or request information
                is included, then should be recomputed)  :param pad_to_shape: if given than pad
                environment global image shape into this      shape (if doesn't fit throw
                exception)
        """
        if recompute or self.global_image is None:
            layers = []
            for layer_type in image_layers:
                if layer_type == ImageLayer.SHELVES:
                    layer = self.grid[_LAYER_SHELFS].copy().astype(np.float32)
                    # set all occupied shelf cells to 1.0 (instead of shelf ID)
                    layer[layer > 0.0] = 1.0
                elif layer_type == ImageLayer.REQUESTS:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for requested_shelf in self.request_queue:
                        layer[requested_shelf.y, requested_shelf.x] = 1.0
                elif layer_type == ImageLayer.AGENTS:
                    layer = self.grid[_LAYER_AGENTS].copy().astype(np.float32)
                    # set all occupied agent cells to 1.0 (instead of agent ID)
                    layer[layer > 0.0] = 1.0
                elif layer_type == ImageLayer.AGENT_DIRECTION:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for ag in self.agents:
                        agent_direction = ag.dir.value + 1
                        layer[ag.x, ag.y] = float(agent_direction)
                elif layer_type == ImageLayer.AGENT_LOAD:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for ag in self.agents:
                        if ag.carrying_shelf is not None:
                            layer[ag.x, ag.y] = 1.0
                elif layer_type == ImageLayer.GOALS:
                    layer = np.zeros(self.grid_size, dtype=np.float32)
                    for goal_y, goal_x in self.goals:
                        layer[goal_x, goal_y] = 1.0
                elif layer_type == ImageLayer.ACCESSIBLE:
                    layer = np.ones(self.grid_size, dtype=np.float32)
                    for ag in self.agents:
                        layer[ag.y, ag.x] = 0.0
                layers.append(layer)
            self.global_image = np.stack(layers)
            if pad_to_shape is not None:
                padding_dims = [
                    pad_dim - global_dim
                    for pad_dim, global_dim in zip(pad_to_shape, self.global_image.shape)
                ]
                assert all([dim >= 0 for dim in padding_dims])
                pad_before = [pad_dim // 2 for pad_dim in padding_dims]
                pad_after = [
                    pad_dim // 2 if pad_dim % 2 == 0 else pad_dim // 2 + 1
                    for pad_dim in padding_dims
                ]
                self.global_image = np.pad(
                    self.global_image,
                    pad_width=tuple(zip(pad_before, pad_after)),
                    mode="constant",
                    constant_values=0,
                )
        return self.global_image


if __name__ == "__main__":
    import time

    from tqdm import tqdm

    _env = Warehouse(9, 8, 3, 10, 3, 1, 5, None, None, RewardType.GLOBAL)

    _env.reset()
    _env.render()

    for _ in tqdm(range(1000000)):
        time.sleep(0.05)
        _env.render()
        _actions = _env.action_space.sample()
        _env.step(_actions)
