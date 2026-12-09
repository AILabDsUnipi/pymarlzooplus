# Code adapted from:
# https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/box_pushing.py

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray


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
        self, action: Union[int, Sequence[int], ndarray], boxes: Sequence[Tuple[int, int]]
    ) -> float:
        """Apply a movement/turn/no-op action and return collision penalties.

        Small boxes can be pushed forward in the supported direction; cooperative large-box
        movement is handled by the environment before individual movement.

        Args:
            action (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.
            boxes (Sequence[Tuple[int, int]]): Current box coordinates used by movement and
                occupancy checks.

        Returns:
            float: Apply a movement/turn/no-op action and return collision penalties.
        """

        assert action < 4, "The action received is out of range"

        reward = 0.0

        self.cur_action = action

        if action == 0:
            move = DIRECTION[self.ori]
            self.xcoord += move[0]
            self.ycoord += move[1]

            # check if touch the wall
            if (
                self.xcoord > self.xlen - 0.5
                or self.xcoord < 0.5
                or self.ycoord > self.ylen - 0.5
                or self.ycoord < 0.5
            ):
                self.xcoord -= move[0]
                self.ycoord -= move[1]
                reward += -5.0
            # check if push small box
            for box in boxes:
                if (
                    box.xcoord == self.xcoord
                    or box.xcoord == self.xcoord - 0.5
                    or box.xcoord == self.xcoord + 0.5
                ) and box.ycoord == self.ycoord:
                    if self.ori == 0 and box.idx != 2:
                        box.xcoord += move[0]
                        box.ycoord += move[1]
                    else:
                        self.xcoord -= move[0]
                        self.ycoord -= move[1]
                        reward += -5.0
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

        return reward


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
