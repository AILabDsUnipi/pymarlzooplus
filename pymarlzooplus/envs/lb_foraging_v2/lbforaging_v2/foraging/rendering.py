from __future__ import annotations

import math
import os
import sys
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import six
from gymnasium import error

if TYPE_CHECKING:
    from numpy import ndarray
    from pyglet.canvas import Display

    from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.environment import (
        ForagingEnv,
    )


if "Apple" in sys.version:
    if "DYLD_FALLBACK_LIBRARY_PATH" in os.environ:
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] += ":/usr/lib"
        # (JDS 2016/04/15): avoid bug on Anaconda 2.3.0 / Yosemite


try:
    import pyglet
except ImportError as e:
    raise ImportError(
        """
    Cannot import pyglet.
    HINT: you can install pyglet directly via 'pip install pyglet'.
    But if you really just want to install all Gym dependencies and not have to think about it,
    'pip install -e .[all]' or 'pip install gym[all]' will do it.
    """
    )

try:
    from pyglet.gl import *
except ImportError as e:
    raise ImportError(
        """
    Error occured while running `from pyglet.gl import *`
    HINT: make sure you have OpenGL install. On Ubuntu, you can run 'apt-get install python-opengl'.
    If you're running on a server, you may need a virtual frame buffer; something like this should work:
    'xvfb-run -s \"-screen 0 1400x900x24\" python <your_script.py>'
    """
    )


RAD2DEG = 57.29577951308232
# # Define some colors
_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)
_GREEN = (0, 255, 0)
_RED = (255, 0, 0)

_BACKGROUND_COLOR = _WHITE
_GRID_COLOR = _BLACK


def get_display(spec: Union[str, Display]) -> Optional[Display]:
    """Convert a display specification (such as :0) into an actual Display
    object.
    Pyglet only supports multiple Displays on Linux.

    Args:
        spec (Union[str, Display]): X11 display address or existing Pyglet display; None
            uses the platform default display.

    Returns:
        Optional[Display]: Resolved Pyglet display, or None to request the default display.
    """
    if spec is None:
        return None
    elif isinstance(spec, six.string_types):
        return pyglet.canvas.Display(spec)
    else:
        raise error.Error(
            "Invalid display specification: {}. (Must be a string like :0 or None.)".format(spec)
        )


class Viewer(object):
    """Pyglet/OpenGL viewer converting environment geometry into window or RGB-array frames.

    Args:
        world_size (int): Side length of the discrete world grid.
    """

    def __init__(self, world_size: int) -> None:
        """Create the rendering window, pixel/world dimensions, and persistent draw state.

        Args:
            world_size (int): Side length of the discrete world grid.

        Returns:
            None: Initializes the instance in place.
        """
        display = get_display(None)
        self.rows, self.cols = world_size

        self.grid_size = 50
        self.icon_size = 20

        self.width = 1 + self.cols * (self.grid_size + 1)
        self.height = 1 + self.rows * (self.grid_size + 1)
        self.window = pyglet.window.Window(width=self.width, height=self.height, display=display)
        self.window.on_close = self.window_closed_by_user
        self.isopen = True

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        script_dir = os.path.dirname(__file__)

        pyglet.resource.path = [os.path.join(script_dir, "icons")]
        pyglet.resource.reindex()

        self.img_apple = pyglet.resource.image("apple.png")
        self.img_agent = pyglet.resource.image("agent.png")

    def close(self) -> None:
        """Close the viewer window and release its rendering resources.

        Returns:
            None: Closes the wrapped environment or rendering resources.
        """
        self.window.close()

    def window_closed_by_user(self) -> None:
        """Handle the window-close event and update the viewer's open state.

        Returns:
            None: No value is returned.
        """
        self.isopen = False
        exit()

    def set_bounds(self, left: float, right: float, bottom: float, top: float) -> None:
        """Map the supplied world-coordinate rectangle onto the viewer's pixel dimensions.

        Args:
            left (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            right (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            bottom (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            top (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.

        Returns:
            None: No value is returned.
        """
        assert right > left and top > bottom
        scalex = self.width / (right - left)
        scaley = self.height / (top - bottom)
        self.transform = Transform(
            translation=(-left * scalex, -bottom * scaley), scale=(scalex, scaley)
        )

    def render(self, env: ForagingEnv, return_rgb_array: bool = False) -> Union[ndarray, bool]:
        """Draw the current frame and process window events.

        When return_rgb_array is true, read RGB pixels before swapping buffers.

        Args:
            env (ForagingEnv): Underlying environment whose transition state, spaces, and
                rendering data are used by this wrapper or helper.
            return_rgb_array (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.

        Returns:
            Union[ndarray, bool]: RGB pixels when requested; otherwise None for the particle
                renderer or the viewer open-state flag for the grid renderers.
        """
        glClearColor(*_WHITE, 0)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()

        self._draw_grid()
        self._draw_food(env)
        self._draw_players(env)

        if return_rgb_array:
            buffer = pyglet.image.get_buffer_manager().get_color_buffer()
            image_data = buffer.get_image_data()
            arr = np.frombuffer(image_data.get_data(), dtype=np.uint8)
            arr = arr.reshape(buffer.height, buffer.width, 4)
            # OpenGL reads from the bottom row upward; NumPy image consumers expect
            # the top row first. Drop alpha after restoring that orientation.
            arr = arr[::-1, :, 0:3]
        self.window.flip()
        return arr if return_rgb_array else self.isopen

    def _draw_grid(self) -> None:
        """Draw the environment's cell boundaries using the configured world-to-pixel scale.

        Returns:
            None: No value is returned.
        """
        batch = pyglet.graphics.Batch()
        # vertical lines
        for r in range(self.rows + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        0,  # LEFT X
                        (self.grid_size + 1) * r + 1,  # Y
                        (self.grid_size + 1) * self.cols,  # RIGHT X
                        (self.grid_size + 1) * r + 1,  # Y
                    ),
                ),
                ("c3B", (*_BLACK, *_BLACK)),
            )

        # horizontal lines
        for c in range(self.cols + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * c + 1,  # X
                        0,  # BOTTOM Y
                        (self.grid_size + 1) * c + 1,  # X
                        (self.grid_size + 1) * self.rows,  # TOP X
                    ),
                ),
                ("c3B", (*_BLACK, *_BLACK)),
            )
        batch.draw()

    def _draw_food(self, env: ForagingEnv) -> None:
        """Draw food locations and their level badges from the current foraging state.

        Args:
            env (ForagingEnv): Underlying environment whose transition state, spaces, and
                rendering data are used by this wrapper or helper.

        Returns:
            None: No value is returned.
        """
        idxes = list(zip(*env.field.nonzero()))
        apples = []
        batch = pyglet.graphics.Batch()

        # print(env.field)
        for row, col in idxes:
            apples.append(
                pyglet.sprite.Sprite(
                    self.img_apple,
                    (self.grid_size + 1) * col,
                    self.height - (self.grid_size + 1) * (row + 1),
                    batch=batch,
                )
            )
        for a in apples:
            a.update(scale=self.grid_size / a.width)
        batch.draw()

        for row, col in idxes:
            self._draw_badge(row, col, env.field[row, col])

    def _draw_players(self, env: ForagingEnv) -> None:
        """Draw each player at its current grid position.

        Args:
            env (ForagingEnv): Underlying environment whose transition state, spaces, and
                rendering data are used by this wrapper or helper.

        Returns:
            None: No value is returned.
        """
        players = []
        batch = pyglet.graphics.Batch()

        for player in env.players:
            row, col = player.position
            players.append(
                pyglet.sprite.Sprite(
                    self.img_agent,
                    (self.grid_size + 1) * col,
                    self.height - (self.grid_size + 1) * (row + 1),
                    batch=batch,
                )
            )
        for p in players:
            p.update(scale=self.grid_size / p.width)
        batch.draw()
        for p in env.players:
            self._draw_badge(*p.position, p.level)

    def _draw_badge(self, row: int, col: int, level: int) -> None:
        """Draw a text badge at the selected grid cell.

        Args:
            row (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            col (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            level (int): Foraging player strength, used to determine whether adjacent food can
                be collected.

        Returns:
            None: No value is returned.
        """
        resolution = 6
        radius = self.grid_size / 5

        badge_x = col * (self.grid_size + 1) + (3 / 4) * (self.grid_size + 1)
        badge_y = self.height - (self.grid_size + 1) * (row + 1) + (1 / 4) * (self.grid_size + 1)

        # make a circle
        verts = []
        for i in range(resolution):
            angle = 2 * math.pi * i / resolution
            x = radius * math.cos(angle) + badge_x
            y = radius * math.sin(angle) + badge_y
            verts += [x, y]
        circle = pyglet.graphics.vertex_list(resolution, ("v2f", verts))
        glColor3ub(*_WHITE)
        circle.draw(GL_POLYGON)
        glColor3ub(*_BLACK)
        circle.draw(GL_LINE_LOOP)
        label = pyglet.text.Label(
            str(level),
            font_name="Times New Roman",
            font_size=12,
            bold=True,
            x=badge_x,
            y=badge_y + 2,
            anchor_x="center",
            anchor_y="center",
            color=(*_BLACK, 255),
        )
        label.draw()
