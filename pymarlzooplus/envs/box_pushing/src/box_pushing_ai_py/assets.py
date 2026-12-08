"""Code adapted from:
https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/box_pushing.py

Agent movement, orientations, and box geometry for the cooperative pushing task.
"""

import numpy as np


ACTIONS = ["Move_Forward", "Turn_L", "Turn_R", "Stay"]

DIRECTION = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])


class Agent(object):
    """Oriented pushing agent tracking position, action, and grid boundaries."""

    def __init__(self, idx, init_x, init_y, init_ori, grid_dim, speed=1.0):
        """Initialize the configured object state and dimensions.

        Oriented pushing agent tracking position, action, and grid boundaries.
        """

        self.idx = idx
        self.xcoord = init_x
        self.ycoord = init_y
        self.ori = init_ori
        self.direct = np.array([0.0, 0.0])

        self.cur_action = None
        self.speed = speed

        self.xlen, self.ylen = grid_dim

    def step(self, action, boxes):
        """Apply a movement/turn/no-op action and return collision penalties.

        Small boxes can be pushed forward in the supported direction; cooperative large-box
        movement is handled by the environment before individual movement.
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
    """Movable box geometry identified by index and its footprint dimensions."""

    def __init__(self, idx, init_x, init_y, size_h, size_w):
        """Initialize the configured object state and dimensions.

        Movable box geometry identified by index and its footprint dimensions.
        """
        self.idx = idx
        self.xcoord = init_x
        self.ycoord = init_y
        self.h = size_h
        self.w = size_w
