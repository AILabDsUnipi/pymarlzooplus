from __future__ import annotations

from enum import Enum
from numbers import Integral
from typing import TYPE_CHECKING, FrozenSet, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from rware.warehouse import Agent as ExternalAgent
    from rware.warehouse import Shelf as ExternalShelf
    from rware.warehouse import Warehouse as ExternalWarehouse

    from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import (
        Agent,
        Shelf,
        Warehouse,
    )
    from pymarlzooplus.envs.rware_v2 import ImageWarehouse

    WarehouseBackend = Union[Warehouse, ExternalWarehouse]
    Robot = Union[Agent, ExternalAgent]
    Request = Union[Shelf, ExternalShelf]


def validate_request_capacity(warehouse: WarehouseBackend, mode: str) -> None:
    """Check that every delivered request can be replaced on the actual map.

    Args:
        warehouse: A constructed RWARE instance with layout and robot count set.
        mode: Validated Gymma replacement rule, "off_goal" or "original".

    Returns:
        None. Explicit queue sizes are never silently reduced.

    Raises:
        ValueError: The map has too few shelves to keep the queue replenished.
    """
    # Each non-highway cell spawns one shelf. With k occupied bays, up to
    # k - 1 shelves may already be on goals and outside the queue when the
    # current request is filled. A shelf on a goal must have a carrier.
    shelves = int(np.count_nonzero(warehouse.highways == 0))
    reserve = min(warehouse.n_agents, len(warehouse.goals)) if mode == "off_goal" else 1
    maximum = shelves - reserve
    if warehouse.request_queue_size > maximum:
        raise ValueError(
            f"request_queue_size={warehouse.request_queue_size} exceeds the maximum "
            f"{maximum} for rware_request_replacement='{mode}' with {shelves} shelves"
        )


class OffGoalRequests(list):
    """Keep RWARE's ordered request queue free of newly requested goal shelves.

    Both simulators process bays sequentially. They draw a shelf outside the
    current queue and assign it to the delivered slot before checking the next
    bay. A shelf delivered earlier can therefore be selected again. A shelf
    already sitting on a later bay can even earn an extra reward in this step.
    Intercept that one write so all subsequent checks, observations and time
    limits use the corrected queue. The original mode uses an ordinary list.

    Args:
        warehouse: A freshly reset RWARE simulator. It owns this episode's
            shelves, request order and NumPy generator.

    Attributes:
        _shelves: Live shelf objects in native order, including carried shelves.
        _goals: Delivery coordinates in the simulator's (x, y) convention.
        _rng: The simulator's existing generator, shared with checkpoint capture.
    """

    def __init__(self, warehouse: WarehouseBackend) -> None:
        """Attach this episode's shelf references without changing initial requests.

        Args:
            warehouse: Reset instance whose native initial queue has just been drawn.

        Returns:
            None. No random numbers are consumed.
        """
        super().__init__(warehouse.request_queue)
        self._shelves: Sequence[Request] = warehouse.shelfs
        self._goals: FrozenSet[Tuple[int, int]] = frozenset(warehouse.goals)
        self._rng: np.random.Generator = warehouse.np_random

    def __setitem__(self, index: int, shelf: Request) -> None:
        """Accept each native replacement unless it is sitting on a goal.

        Args:
            index: Queue slot being replenished by a native delivery.
            shelf: Candidate selected by RWARE from all unrequested shelves.

        Returns:
            None. Only the delivered slot changes. A valid proposal keeps
            the exact native draw and generator state.
        """
        if (shelf.x, shelf.y) in self._goals:
            # One uniform redraw over the eligible subset is enough. Conditional
            # on being valid, the first uniform proposal is already uniform over
            # this same subset. This preserves the distribution without retries.
            # The delivered shelf still occupies its slot during selection.
            eligible = [
                candidate
                for candidate in self._shelves
                if candidate not in self and (candidate.x, candidate.y) not in self._goals
            ]
            shelf = self._rng.choice(eligible)
        super().__setitem__(index, shelf)


def _warehouse_layers(warehouse: WarehouseBackend, layers: Sequence[Enum]) -> np.ndarray:
    """Render the ordered warehouse channels for a single joint state.

    Args:
        warehouse: RWARE v1 or v2 after its native occupancy grid was rebuilt.
        layers: Native ImageLayer members from the matching simulator version.

    Returns:
        A new float32 array with axes (channel, row, column). Headings use
        native direction codes plus one, leaving zero for unoccupied cells.

    Raises:
        ValueError: A layer name is unknown.
    """
    image = np.zeros((len(layers), *warehouse.grid_size), dtype=np.float32)
    # Both versions store robots first, shelves second. They use distinct
    # ImageLayer enums with the same names. Both grids have shape (rows, cols).
    robots, shelves = warehouse.grid
    for plane, channel in zip(image, layers):
        if channel.name == "SHELVES":
            plane[:] = shelves > 0
        elif channel.name == "REQUESTS":
            for shelf in warehouse.request_queue:
                plane[shelf.y, shelf.x] = 1
        elif channel.name == "AGENTS":
            plane[:] = robots > 0
        elif channel.name == "AGENT_DIRECTION":
            # The released implementations transpose these two robot layers.
            # On rectangular maps even a legal position can then be out of range.
            for robot in warehouse.agents:
                plane[robot.y, robot.x] = robot.dir.value + 1
        elif channel.name == "AGENT_LOAD":
            for robot in warehouse.agents:
                if robot.carrying_shelf is not None:
                    plane[robot.y, robot.x] = 1
        elif channel.name == "GOALS":
            for x, y in warehouse.goals:
                plane[y, x] = 1
        elif channel.name == "ACCESSIBLE":
            plane[:] = robots == 0
        else:
            raise ValueError(f"Unknown image layer type: {channel}")
    return image


def warehouse_agent_image(warehouse: WarehouseBackend, agent: Robot) -> np.ndarray:
    """Crop one local image from the shared, padded warehouse layers.

    Args:
        warehouse: Simulator collecting observations in native agent order.
        agent: Observer with Cartesian coordinates (x, y) and a native heading.

    Returns:
        Owned float32 channels of shape (layers, 2 * radius + 1, 2 * radius + 1).
        Out-of-map cells are zero. Rotation preserves absolute heading codes.
    """
    radius = warehouse.sensor_range
    if agent.id == 1:
        # Both resets and steps query robot one first. Pad once for all robots.
        layers = _warehouse_layers(warehouse, warehouse.image_observation_layers)
        warehouse.global_layers = np.pad(layers, ((0, 0), (radius, radius), (radius, radius)))
    side = 2 * radius + 1
    view = warehouse.global_layers[:, agent.y : agent.y + side, agent.x : agent.x + side]
    if warehouse.image_observation_directional:
        turns = {"UP": 0, "RIGHT": 1, "DOWN": 2, "LEFT": 3}[agent.dir.name]
        if turns:
            view = np.rot90(view, k=turns, axes=(1, 2))
    # Neighboring crops overlap the same full-map storage. Copy only the
    # final crop, after rotation, to isolate observers and eliminate negative
    # strides that prevent direct conversion of a rotated view to a tensor.
    return view.copy()


def warehouse_global_image(
    warehouse: Union[Warehouse, ImageWarehouse],
    layers: Sequence[Enum],
    recompute: bool,
    pad_to_shape: Optional[Tuple[int, ...]],
) -> np.ndarray:
    """Build the unrotated warehouse snapshot with the same axes as local views.

    Args:
        warehouse: Simulator owning the snapshot.
        layers: Ordered native layer identifiers.
        recompute: Force an update of the stored snapshot.
        pad_to_shape: Target spatial shape, optionally prefixed by a channel count.

    Returns:
        The float32 snapshot for this grid, ordered layers and padded shape.

    Raises:
        ValueError: The target has invalid dimensions or is smaller than the image.
    """
    requested = tuple(layers)
    shape = (len(requested), *warehouse.grid_size)
    target = shape
    if pad_to_shape is not None:
        if len(pad_to_shape) not in (2, 3) or any(
            isinstance(n, bool) or not isinstance(n, Integral) for n in pad_to_shape
        ):
            raise ValueError("pad_to_shape requires two or three integer dimensions")
        # Two dimensions describe just the spatial plane. Preserve callers
        # that also reserve channels for a fixed-size network input.
        target = tuple(int(n) for n in pad_to_shape)
        if len(target) == 2:
            target = (shape[0], *target)
        if any(size < need for size, need in zip(target, shape)):
            raise ValueError(f"pad_to_shape {target} cannot contain warehouse image {shape}")

    # _recalc_grid clears the image on reset and step. Between transitions
    # two queries can ask for different layer orders with identical shapes.
    cached = warehouse.global_image
    if (
        not recompute
        and cached is not None
        and cached.shape == target
        and warehouse.global_image_layers == requested
    ):
        return cached

    image = _warehouse_layers(warehouse, requested)
    if target != shape:
        padding = [size - need for size, need in zip(target, shape)]
        image = np.pad(image, [(n // 2, n - n // 2) for n in padding])
    warehouse.global_image_layers = requested
    warehouse.global_image = image
    return image
