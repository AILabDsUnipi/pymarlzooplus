"""2D rendering of the pressure plate domain

Rendering primitives for the bundled Pressure Plate environment.

Simulation code owns world state; the viewer only converts that state to display geometry and
optional RGB frames.
"""

import math
import os
import sys

import numpy as np
import math
import six
from gymnasium import error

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


def get_display(spec):
    """Convert a display specification (such as :0) into an actual Display
    object.
    Pyglet only supports multiple Displays on Linux.
    """
    if spec is None:
        return None
    elif isinstance(spec, six.string_types):
        return pyglet.canvas.Display(spec)
    else:
        raise error.Error(
            "Invalid display specification: {}. (Must be a string like :0 or None.)".format(spec)
        )


class Viewer:
    """Pyglet/OpenGL viewer converting environment geometry into window or RGB-array frames."""

    def __init__(self, world_size):
        """Create the rendering window, pixel/world dimensions, and persistent draw state."""
        display = get_display(None)

        # Let's have the display auto-scale to a 500x500 window
        self.rows, self.cols = world_size

        self.grid_size = 1000 / self.rows
        self.icon_size = 20

        self.width = self.cols * self.grid_size + 1
        self.height = self.rows * self.grid_size + 1

        disp_height = 1000
        disp_width = 1000 * (self.cols / self.rows)

        self.window = pyglet.window.Window(
            width=int(disp_width), height=disp_height, display=display
        )

        self.window.on_close = self.window_closed_by_user
        self.isopen = True

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        script_dir = os.path.dirname(__file__)

        pyglet.resource.path = [os.path.join(script_dir, "icons")]
        pyglet.resource.reindex()

        # self.img_apple = pyglet.resource.image("apple.png")
        self.img_agent = pyglet.resource.image("agent.png")
        self.img_wall = pyglet.resource.image("brick-wall.png")
        self.img_door = pyglet.resource.image("spiked-fence.png")
        # self.img_door_left = pyglet.resource.image('doorway_left.png')
        # self.img_door_right = pyglet.resource.image('doorway_right.png')
        self.img_plate_off = pyglet.resource.image("plate_off.png")
        self.img_plate_on = pyglet.resource.image("plate_on.png")
        self.goal = pyglet.resource.image("chest.png")
        self.goal_open = pyglet.resource.image("open-treasure-chest.png")

    def close(self):
        """Close the viewer window and release its rendering resources."""
        self.window.close()

    def window_closed_by_user(self):
        """Handle the window-close event and update the viewer's open state."""
        self.isopen = False
        exit()

    def render(self, env, return_rgb_array=False):
        """Draw the current frame and process window events.

        When return_rgb_array is true, read RGB pixels before swapping buffers.
        """
        glClearColor(0.65, 0.65, 0.65, 0.65)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()

        # TODO: CHANGE
        self._draw_grid()

        self._draw_walls(env)
        self._draw_doors(env)
        self._draw_plates(env)
        self._draw_goal(env)
        self._draw_players(env)
        self._draw_badges(env)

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

    def _draw_grid(self):
        """Draw the environment's cell boundaries using the configured world-to-pixel scale."""
        batch = pyglet.graphics.Batch()
        for r in range(self.rows + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        0,
                        self.grid_size * r,
                        self.grid_size * self.cols,
                        self.grid_size * r,
                    ),
                ),
                ("c3B", (*_BLACK, *_BLACK)),
            )
        for c in range(self.cols + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        self.grid_size * c,
                        0,
                        self.grid_size * c,
                        self.grid_size * self.rows,
                    ),
                ),
                ("c3B", (*_BLACK, *_BLACK)),
            )
        batch.draw()

    def _draw_players(self, env):
        """Draw each player at its current grid position."""
        players = []
        batch = pyglet.graphics.Batch()

        for player in env.agents:
            row, col = player.y, player.x
            players.append(
                pyglet.sprite.Sprite(
                    self.img_agent,
                    self.grid_size * col,
                    self.height - self.grid_size * (row + 1),
                    batch=batch,
                )
            )
        for p in players:
            p.update(scale=self.grid_size / p.width)
        batch.draw()

    def _draw_walls(self, env):
        """Draw impassable wall cells from the environment layout."""
        walls = []
        batch = pyglet.graphics.Batch()

        for wall in env.walls:
            row, col = wall.y, wall.x
            walls.append(
                pyglet.sprite.Sprite(
                    self.img_wall,
                    self.grid_size * col,
                    self.height - self.grid_size * (row + 1),
                    batch=batch,
                )
            )

        for w in walls:
            w.update(scale=self.grid_size / w.width)
        batch.draw()

    def _draw_doors(self, env):
        """Draw doors according to the current pressure-plate state."""
        doors = []
        batch = pyglet.graphics.Batch()

        for door in env.doors:
            for j in range(len(door.x)):
                row, col = door.y[j], door.x[j]

                if not door.open:
                    doors.append(
                        pyglet.sprite.Sprite(
                            self.img_door,
                            self.grid_size * col,
                            self.height - self.grid_size * (row + 1),
                            batch=batch,
                        )
                    )

        for d in doors:
            d.update(scale=self.grid_size / d.width)
        batch.draw()

    def _draw_plates(self, env):
        """Draw the pressure-plate cells in the current layout."""
        plates = []
        batch = pyglet.graphics.Batch()

        for plate in env.plates:
            row, col = plate.y, plate.x

            if plate.pressed:
                plates.append(
                    pyglet.sprite.Sprite(
                        self.img_plate_on,
                        self.grid_size * col,
                        self.height - self.grid_size * (row + 1),
                        batch=batch,
                    )
                )
            else:
                plates.append(
                    pyglet.sprite.Sprite(
                        self.img_plate_off,
                        self.grid_size * col,
                        self.height - self.grid_size * (row + 1),
                        batch=batch,
                    )
                )

        for p in plates:
            p.update(scale=self.grid_size / p.width)
        batch.draw()

    def _draw_goal(self, env):
        """Draw the task's goal cell."""
        goals = []
        batch = pyglet.graphics.Batch()

        row, col = env.goal.y, env.goal.x

        if env.goal.achieved:
            goals.append(
                pyglet.sprite.Sprite(
                    self.goal_open,
                    self.grid_size * col,
                    self.height - self.grid_size * (row + 1),
                    batch=batch,
                )
            )
        else:
            goals.append(
                pyglet.sprite.Sprite(
                    self.goal,
                    self.grid_size * col,
                    self.height - self.grid_size * (row + 1),
                    batch=batch,
                )
            )

        for g in goals:
            g.update(scale=self.grid_size / g.width)
        batch.draw()

    def _draw_badges(self, env):
        """Draw identity badges for the agents in the current state."""
        # Agents
        for agent in env.agents:
            self._draw_badge(agent.y, agent.x, agent.id)

        # Plates
        for plate in env.plates:
            if not plate.pressed:
                self._draw_badge(plate.y, plate.x, plate.id)

        # Doors
        for door in env.doors:
            if not door.open:
                for j in range(len(door.x)):
                    self._draw_badge(door.y[j], door.x[j], door.id)

    def _draw_badge(self, row, col, id):
        """Draw a text badge at the selected grid cell."""
        resolution = 6
        radius = self.grid_size / 5

        badge_x = col * self.grid_size + (3 / 4) * self.grid_size
        badge_y = self.height - self.grid_size * (row + 1) + (1 / 4) * self.grid_size

        # make a circle
        verts = []
        for i in range(resolution):
            angle = 2 * math.pi * i / resolution
            x = radius * math.cos(angle) + badge_x
            y = radius * math.sin(angle) + badge_y
            verts += [x, y]
        circle = pyglet.graphics.vertex_list(resolution, ("v2f", verts))
        glColor3ub(*_BLACK)
        circle.draw(GL_POLYGON)
        glColor3ub(*_WHITE)
        circle.draw(GL_LINE_LOOP)
        label = pyglet.text.Label(
            str(id),
            font_name="Times New Roman",
            font_size=12,
            x=badge_x,
            y=badge_y + 2,
            anchor_x="center",
            anchor_y="center",
        )
        label.draw()
