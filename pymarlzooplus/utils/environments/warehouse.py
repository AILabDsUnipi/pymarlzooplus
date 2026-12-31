from __future__ import annotations

from typing import TYPE_CHECKING, FrozenSet, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from rware.warehouse import Shelf as ExternalShelf
    from rware.warehouse import Warehouse as ExternalWarehouse

    from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import (
        Shelf,
        Warehouse,
    )

    WarehouseBackend = Union[Warehouse, ExternalWarehouse]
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
