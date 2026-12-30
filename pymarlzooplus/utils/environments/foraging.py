from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Dict, Sequence, Tuple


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
