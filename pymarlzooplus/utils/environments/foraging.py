from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from gymnasium.spaces import Box
    from numpy import ndarray


Cell = Tuple[int, int]

# Both LBF versions have their own Action enum. Use their shared names so
# this resolver can be used without importing either simulator.
_DELTAS = {
    "NONE": (0, 0),
    "LOAD": (0, 0),
    "NORTH": (-1, 0),
    "SOUTH": (1, 0),
    "WEST": (0, -1),
    "EAST": (0, 1),
}


def foraging_moves(positions: Sequence[Cell], actions: Sequence[Enum]) -> Dict[int, Cell]:
    """Resolve simultaneous LBF moves, including chains behind blocked players.

    Args:
        positions: Distinct starting (row, column) cells in player order.
        actions: One native action per player. Each simulator's individual
            legality checks must have converted invalid actions to NONE.

    Returns:
        Destination by index for players who move. Waiting, loading and
        blocked players keep their original positions. Neither input changes.
    """
    targets = []
    for (row, column), action in zip(positions, actions):
        dr, dc = _DELTAS[action.name]
        targets.append((row + dr, column + dc))

    # Everyone proposing a contested cell stays put. Each remaining target
    # has a single claimant, so we can follow dependencies backwards.
    counts = Counter(targets)
    incoming: Dict[Cell, int] = {}
    blocked = []
    for index, (start, target) in enumerate(zip(positions, targets)):
        if start == target or counts[target] > 1:
            blocked.append(start)
        else:
            incoming[target] = index

    # A player whose move failed still occupies its starting cell. Mark the
    # player behind it as blocked too, until no dependent moves remain.
    # Swaps and cycles have no stationary endpoint and therefore survive.
    while blocked:
        follower = incoming.pop(blocked.pop(), None)
        if follower is not None:
            blocked.append(positions[follower])
    return {index: target for target, index in incoming.items()}


def limit_foraging_sight(
    vector: ndarray,
    *,
    max_num_food: int,
    n_agents: int,
    sight: int,
) -> ndarray:
    """Keep vector teammate records inside the observer's square sight window.

    Args:
        vector: One flat float32 LBF v3 observation. Food triples precede
            the observer and teammates, each with a row, column and optional level.
        max_num_food: Number of food slots including vacant ones.
        n_agents: Number of player slots including the observer and padding.
        sight: Maximum row and column displacement in cells, inclusive.

    Returns:
        The original vector when no record leaks beyond the radius. Otherwise
        a copy of the same shape and dtype with visible teammates in native
        order followed by vacant slots. No simulator state is read or changed.
    """
    offset = 3 * max_num_food
    players = vector[offset:].reshape(n_agents, -1)
    positions = players[:, :2]
    # lbforaging 2.0.0 admits local coordinates in [0, 2 * sight]. At the
    # upper and left borders, clipping shifts the observer away from the
    # middle. For example, at row 0 with sight 2, local row 4 is four cells
    # away. Subtraction cancels the shared shift, including at a corner.
    occupied = positions[:, 0] >= 0
    outside = (abs(positions - positions[0]) > sight).any(axis=1)
    if not (occupied & outside).any():
        return vector

    # Preserve the food prefix exactly. Compact player records so that a gap
    # cannot reveal the presence or ordering of an out-of-sight player.
    visible = players[occupied & ~outside]
    result = vector.copy()
    slots = result[offset:].reshape(players.shape)
    slots[: len(visible)] = visible
    slots[len(visible) :] = (-1, -1, 0)[: players.shape[1]]
    return result


def foraging_grid_space(
    sight: int,
    observe_agent_levels: bool,
    player_limits: ndarray,
    food_limits: Optional[ndarray],
) -> Box:
    """Declare one player's centered observation grid for either LBF version.

    Args:
        sight: Cells visible on each side of the observer, including diagonals.
        observe_agent_levels: Encode strength when true and occupancy otherwise.
        player_limits: Maximum strength for each player, in simulator order.
        food_limits: Maximum level per food slot, or None to derive a bound
            from the weakest three players as the simulator does at reset.

    Returns:
        A float32 Box with axes (layer, row, column). All layers start at zero.
        Players and food have independent level bounds. Access is binary.
    """
    import numpy as np
    from gymnasium.spaces import Box

    players = max(player_limits) if observe_agent_levels else 1
    food = max(food_limits) if food_limits is not None else sum(sorted(player_limits)[:3])
    side = 2 * sight + 1
    high = np.empty((3, side, side), dtype=np.float32)
    high[:] = np.asarray([players, food, 1], dtype=np.float32)[:, None, None]
    return Box(low=np.zeros_like(high), high=high, dtype=np.float32)
