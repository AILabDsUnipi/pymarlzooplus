from __future__ import annotations

import copy
import itertools
from typing import TYPE_CHECKING, Any, List, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray


class Direction(object):
    """The four possible directions a player can be facing."""

    NORTH = (0, -1)
    SOUTH = (0, 1)
    EAST = (1, 0)
    WEST = (-1, 0)
    ALL_DIRECTIONS = INDEX_TO_DIRECTION = [NORTH, SOUTH, EAST, WEST]
    DIRECTION_TO_INDEX = {a: i for i, a in enumerate(INDEX_TO_DIRECTION)}
    OPPOSITE_DIRECTIONS = {NORTH: SOUTH, SOUTH: NORTH, EAST: WEST, WEST: EAST}
    DIRECTION_TO_NAME = {
        d: name for d, name in zip([NORTH, SOUTH, EAST, WEST], ["NORTH", "SOUTH", "EAST", "WEST"])
    }

    @staticmethod
    def get_adjacent_directions(direction: Tuple[int, int]) -> List[Any]:
        """Returns the directions within 90 degrees of the given direction.

        direction: One of the Directions, except not Direction.STAY.

        Args:
            direction (Tuple[int, int]): Cardinal orientation vector indicating the direction
                the player faces.

        Returns:
            List[Any]: Returns the directions within 90 degrees of the given direction.
        """
        if direction in [Direction.NORTH, Direction.SOUTH]:
            return [Direction.EAST, Direction.WEST]
        elif direction in [Direction.EAST, Direction.WEST]:
            return [Direction.NORTH, Direction.SOUTH]
        raise ValueError("Invalid direction: %s" % direction)


class Action(object):
    """The six actions available in the OvercookedGridworld.

    Includes definitions of the actions as well as utility functions for
    manipulating them or applying them.
    """

    STAY = (0, 0)
    INTERACT = "interact"
    ALL_ACTIONS = INDEX_TO_ACTION = Direction.INDEX_TO_DIRECTION + [
        STAY,
        INTERACT,
    ]
    INDEX_TO_ACTION_INDEX_PAIRS = [
        v for v in itertools.product(range(len(INDEX_TO_ACTION)), repeat=2)
    ]
    ACTION_TO_INDEX = {a: i for i, a in enumerate(INDEX_TO_ACTION)}
    MOTION_ACTIONS = Direction.ALL_DIRECTIONS + [STAY]
    ACTION_TO_CHAR = {
        Direction.NORTH: "↑",
        Direction.SOUTH: "↓",
        Direction.EAST: "→",
        Direction.WEST: "←",
        STAY: "stay",
        INTERACT: INTERACT,
    }
    NUM_ACTIONS = len(ALL_ACTIONS)

    @staticmethod
    def move_in_direction(point: Tuple[int, int], direction: Tuple[int, int]) -> Tuple[int, int]:
        """Takes a step in the given direction and returns the new point.

        point: Tuple (x, y) representing a point in the x-y plane.
        direction: One of the Directions.

        Args:
            point (Tuple[int, int]): Grid position used by movement, distance, or
                feature-location calculations.
            direction (Tuple[int, int]): Cardinal orientation vector indicating the direction
                the player faces.

        Returns:
            Tuple[int, int]: Tuple containing ``x + dx``, ``y + dy`` in that order.
        """
        assert direction in Action.MOTION_ACTIONS
        x, y = point
        dx, dy = direction
        return x + dx, y + dy

    @staticmethod
    def determine_action_for_change_in_pos(
        old_pos: Tuple[int, int], new_pos: Tuple[int, int]
    ) -> Union[Tuple[int, int], str]:
        """Determines an action that will enable the intended transition

        Args:
            old_pos (Tuple[int, int]): Grid position used by movement, distance, or
                feature-location calculations.
            new_pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            Union[Tuple[int, int], str]: Selected action: a cardinal/STAY displacement tuple or
                the interaction string.
        """
        if old_pos == new_pos:
            return Action.STAY
        new_x, new_y = new_pos
        old_x, old_y = old_pos
        direction = (new_x - old_x, new_y - old_y)
        assert direction in Direction.ALL_DIRECTIONS
        return direction

    @staticmethod
    def sample(action_probs: ndarray) -> Union[Tuple[int, int], str]:
        """Sample an action object from probabilities ordered by ALL_ACTIONS.

        Args:
            action_probs (ndarray): Categorical probabilities in the environment action
                ordering; entries must sum to one.

        Returns:
            Union[Tuple[int, int], str]: Selected action: a cardinal/STAY displacement tuple or
                the interaction string.
        """
        return np.random.choice(np.array(Action.ALL_ACTIONS, dtype=object), p=action_probs)

    @staticmethod
    def argmax(action_probs: ndarray) -> Union[Tuple[int, int], str]:
        """Return the action with maximum probability, using NumPy's first-maximum tie convention.

        Args:
            action_probs (ndarray): Categorical probabilities in the environment action
                ordering; entries must sum to one.

        Returns:
            Union[Tuple[int, int], str]: Selected action: a cardinal/STAY displacement tuple or
                the interaction string.
        """
        action_idx = np.argmax(action_probs)
        return Action.INDEX_TO_ACTION[action_idx]

    @staticmethod
    def remove_indices_and_renormalize(
        probs: ndarray, indices: Sequence[int], eps: float = 0.0
    ) -> ndarray:
        """Copy probabilities, replace selected entries with eps, and renormalize the remaining
        mass.

        Args:
            probs (ndarray): Categorical action probabilities, ordered according to the
                environment action list.
            indices (Sequence[int]): Indices selecting entries in the corresponding trajectory,
                action, or value collection.
            eps (float): Small numerical stabilizer or exploration probability, as used in the
                expression below. Defaults to ``0.0``.

        Returns:
            ndarray: Copy probabilities, replace selected entries with eps, and renormalize the
                remaining mass.
        """
        probs = copy.deepcopy(probs)
        if len(np.array(probs).shape) > 1:
            probs = np.array(probs)
            for row_idx, row in enumerate(indices):
                for idx in indices:
                    probs[row_idx][idx] = eps
            norm_probs = probs.T / np.sum(probs, axis=1)
            return norm_probs.T
        else:
            for idx in indices:
                probs[idx] = eps
            return probs / sum(probs)

    @staticmethod
    def to_char(action: Union[Tuple[int, int], str]) -> str:
        """Map a valid action to its display character.

        Args:
            action (Union[Tuple[int, int], str]): Movement vector or the interaction action in
                the Overcooked action vocabulary.

        Returns:
            str: Display character associated with the selected action.
        """
        assert action in Action.ALL_ACTIONS
        return Action.ACTION_TO_CHAR[action]

    @staticmethod
    def joint_action_to_char(
        joint_action: Tuple[Union[Tuple[int, int], str], ...],
    ) -> Tuple[Any, ...]:
        """Convert each player's action into a tuple of display characters.

        Args:
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.

        Returns:
            Tuple[Any, ...]: Convert each player's action into a tuple of display characters.
        """
        assert all([a in Action.ALL_ACTIONS for a in joint_action])
        return tuple(Action.to_char(a) for a in joint_action)

    @staticmethod
    def uniform_probs_over_actions() -> ndarray:
        """Return a uniform probability vector over all supported actions.

        Returns:
            ndarray: a uniform probability vector over all supported actions.
        """
        num_acts = len(Action.ALL_ACTIONS)
        return np.ones(num_acts) / num_acts
