# Code adapted from:
# https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/box_pushing.py

from __future__ import annotations

from typing import Optional, Sequence, Set, Tuple

import numpy as np


ACTIONS = ["Move_Forward", "Turn_L", "Turn_R", "Stay"]

DIRECTION = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])


class Agent(object):
    """Oriented pushing agent tracking position, action, and grid boundaries.

    Args:
        idx (int): Zero-based entry or graph-node index in the corresponding collection.
        init_x (float): Initial coordinate or geometric extent in box-pushing world units,
            including half-cell offsets.
        init_y (float): Initial coordinate or geometric extent in box-pushing world units,
            including half-cell offsets.
        init_ori (int): Initial orientation index into the box-pushing direction table.
        grid_dim (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
            ordering used by this operation.
        speed (float): Rendering playback rate used to control the delay between frames.
            Defaults to ``1.0``.
    """

    def __init__(
        self,
        idx: int,
        init_x: float,
        init_y: float,
        init_ori: int,
        grid_dim: Tuple[int, int],
        speed: float = 1.0,
    ) -> None:
        """Initialize the configured object state and dimensions.

        Oriented pushing agent tracking position, action, and grid boundaries.

        Args:
            idx (int): Zero-based entry or graph-node index in the corresponding collection.
            init_x (float): Initial coordinate or geometric extent in box-pushing world units,
                including half-cell offsets.
            init_y (float): Initial coordinate or geometric extent in box-pushing world units,
                including half-cell offsets.
            init_ori (int): Initial orientation index into the box-pushing direction table.
            grid_dim (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
                ordering used by this operation.
            speed (float): Rendering playback rate used to control the delay between frames.
                Defaults to ``1.0``.

        Returns:
            None: Initializes the instance in place.
        """

        self.idx = idx
        self.xcoord = init_x
        self.ycoord = init_y
        self.ori = init_ori
        self.direct = np.array([0.0, 0.0])

        self.cur_action = None
        self.speed = speed

        self.xlen, self.ylen = grid_dim

    def step(
        self,
        action: int,
        boxes: Sequence[Box],
        *,
        pending_pushes: Optional[Set[Box]] = None,
    ) -> float:
        """Apply one individual action after the environment checks for a joint push.

        Args:
            action: Move forward, turn left, turn right or stay (indices 0 through 3).
            boxes: Live boxes. A northward move can advance a small box
                one cell up to the goal row.
            pending_pushes: When supplied, record a pushed box here for the
                environment to move once after both agents act. Otherwise
                move the box immediately, as in the original sequential rule.

        Returns:
            A single -5 penalty if the destination is blocked, otherwise zero.
            The environment accounts for the team step cost separately.

        Raises:
            AssertionError: The action exceeds the last action index.
        """

        assert action < 4, "The action received is out of range"

        self.cur_action = action

        if action == 0:
            dx, dy = DIRECTION[self.ori]
            x, y = self.xcoord + dx, self.ycoord + dy
            # A teammate may have pushed a box onto this agent. Checking the
            # starting cell after a rollback would charge a second collision.
            if not (0.5 <= x <= self.xlen - 0.5 and 0.5 <= y <= self.ylen - 0.5):
                return -5.0
            for box in boxes:
                if box.occupies(x, y):
                    if self.ori != 0 or box.idx == 2:
                        return -5.0
                    # The first agent may have just delivered this box. Let
                    # the second agent finish moving without pushing it off
                    # the board before the environment scores both actions.
                    if box.ycoord == self.ylen - 0.5:
                        break
                    if pending_pushes is None:
                        box.ycoord += dy
                    else:
                        pending_pushes.add(box)
                    break
            self.xcoord, self.ycoord = x, y
        elif action == 1:
            if self.ori == 0:
                self.ori = 3
            else:
                self.ori -= 1

        elif action == 2:
            if self.ori == 3:
                self.ori = 0
            else:
                self.ori += 1

        return 0.0


class Box(object):
    """Movable box geometry identified by index and its footprint dimensions.

    Args:
        idx (int): Zero-based entry or graph-node index in the corresponding collection.
        init_x (float): Initial coordinate or geometric extent in box-pushing world units,
            including half-cell offsets.
        init_y (float): Initial coordinate or geometric extent in box-pushing world units,
            including half-cell offsets.
        size_h (float): Initial coordinate or geometric extent in box-pushing world units,
            including half-cell offsets.
        size_w (float): Initial coordinate or geometric extent in box-pushing world units,
            including half-cell offsets.
    """

    def __init__(
        self, idx: int, init_x: float, init_y: float, size_h: float, size_w: float
    ) -> None:
        """Initialize the configured object state and dimensions.

        Movable box geometry identified by index and its footprint dimensions.

        Args:
            idx (int): Zero-based entry or graph-node index in the corresponding collection.
            init_x (float): Initial coordinate or geometric extent in box-pushing world units,
                including half-cell offsets.
            init_y (float): Initial coordinate or geometric extent in box-pushing world units,
                including half-cell offsets.
            size_h (float): Initial coordinate or geometric extent in box-pushing world units,
                including half-cell offsets.
            size_w (float): Initial coordinate or geometric extent in box-pushing world units,
                including half-cell offsets.

        Returns:
            None: Initializes the instance in place.
        """
        self.idx = idx
        self.xcoord = init_x
        self.ycoord = init_y
        self.h = size_h
        self.w = size_w

    def occupies(self, x: float, y: float) -> bool:
        """Check a cell center against this box's footprint.

        Args:
            x: Horizontal coordinate of the cell center.
            y: Vertical coordinate of the cell center.

        Returns:
            True for the small box's single cell or either half of the large box.
        """
        return bool(abs(x - self.xcoord) < self.w / 2 and abs(y - self.ycoord) < self.h / 2)
