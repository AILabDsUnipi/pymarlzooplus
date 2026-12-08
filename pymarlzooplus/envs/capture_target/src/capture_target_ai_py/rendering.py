"""2D rendering framework

Code adapted dy:
https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/rendering.py

Rendering primitives for the bundled Capture Target environment.

Simulation code owns world state; the viewer only converts that state to display geometry and
optional RGB frames.
"""

from __future__ import division
import os
import six
import sys

from gymnasium import error

if "Apple" in sys.version:
    if "DYLD_FALLBACK_LIBRARY_PATH" in os.environ:
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] += ":/usr/lib"
        # (JDS 2016/04/15): avoid bug on Anaconda 2.3.0 / Yosemite

try:
    import pyglet
except ImportError as e:
    raise ImportError(
        "HINT: you can install pyglet directly via 'pip install pyglet'. But if you really just want to "
        "install all Gym dependencies and not have to think about it, 'pip install -e .[all]' or 'pip install "
        "gym[all]' will do it."
    )

try:
    from pyglet.gl import *
except ImportError as e:
    raise ImportError(
        "Error occured while running `from pyglet.gl import *"
        "HINT: make sure you have OpenGL install. On Ubuntu, you can run 'apt-get install python-opengl'."
        "If you're running on a server, you may need a virtual frame buffer; something like this should "
        "work: 'xvfb-run -s \"-screen 0 1400x900x24\" python <your_script.py>'"
    )

import math
import numpy as np

RAD2DEG = 57.29577951308232


def get_display(spec):
    """Convert a display specification (such as, 0) into an actual Display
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


class Viewer(object):
    """Pyglet/OpenGL viewer converting environment geometry into window or RGB-array frames."""

    def __init__(self, width, height, display=None):
        """Create the rendering window, pixel/world dimensions, and persistent draw state."""
        display = get_display(display)

        self.width = width
        self.height = height
        self.window = pyglet.window.Window(width=width, height=height, display=display)
        self.window.on_close = self.window_closed_by_user
        self.isopen = True
        self.geoms = []
        self.onetime_geoms = []
        self.transform = Transform()

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def close(self):
        """Close the viewer window and release its rendering resources."""
        self.window.close()

    def window_closed_by_user(self):
        """Handle the window-close event and update the viewer's open state."""
        self.isopen = False

    def set_bounds(self, left, right, bottom, top):
        """Map the supplied world-coordinate rectangle onto the viewer's pixel dimensions."""
        assert right > left and top > bottom
        scalex = self.width / (right - left)
        scaley = self.height / (top - bottom)
        self.transform = Transform(
            translation=(-left * scalex, -bottom * scaley), scale=(scalex, scaley)
        )

    def add_geom(self, geom):
        """Append geometry that persists across rendered frames."""
        self.geoms.append(geom)

    def pop_geom(self, idx):
        """Remove the persistent geometry at the requested index."""
        self.geoms.pop(idx)

    def add_onetime(self, geom):
        """Append geometry drawn for the next frame only."""
        self.onetime_geoms.append(geom)

    def render(self, return_rgb_array=False):
        """Draw the current frame and process window events.

        When return_rgb_array is true, read RGB pixels before swapping buffers. One-frame
        geometry is cleared after display; persistent geometry remains available for the next
        frame.
        """
        glClearColor(1, 1, 1, 1)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()
        self.transform.enable()
        for geom in self.geoms:
            geom.render()
        for geom in self.onetime_geoms:
            geom.render()
        self.transform.disable()
        arr = None
        if return_rgb_array:
            buffer = pyglet.image.get_buffer_manager().get_color_buffer()
            image_data = buffer.get_image_data()
            arr = np.fromstring(image_data.data, dtype=np.uint8, sep="")
            # In https://github.com/openai/gym-http-api/issues/2, we
            # discovered that someone using Xmonad on Arch was having
            # a window of size 598 x 398, though a 600 x 400 window
            # was requested. (Guess Xmonad was preserving a pixel for
            # the boundary.) So we use the buffer height/width rather
            # than the requested one.
            arr = arr.reshape(buffer.height, buffer.width, 4)
            # OpenGL reads from the bottom row upward; NumPy image consumers expect
            # the top row first. Drop alpha after restoring that orientation.
            arr = arr[::-1, :, 0:3]
        self.window.flip()
        self.onetime_geoms = []
        return arr if return_rgb_array else self.isopen

    # Convenience
    def draw_circle(self, radius=10, res=30, filled=True, **attrs):
        """Create a circle, apply its attributes, and queue it for one frame."""
        geom = make_circle(radius=radius, res=res, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polygon(self, v, filled=True, **attrs):
        """Create a polygon, apply its attributes, and queue it for one frame."""
        geom = make_polygon(v=v, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polyline(self, v, **attrs):
        """Create a polyline, apply its attributes, and queue it for one frame."""
        geom = make_polyline(v=v)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_line(self, start, end, **attrs):
        """Create a line, apply its attributes, and queue it for one frame."""
        geom = Line(start, end)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def get_array(self):
        """Read the color buffer as an RGB array, flipping OpenGL's vertical pixel order."""
        self.window.flip()
        image_data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        self.window.flip()
        arr = np.fromstring(image_data.data, dtype=np.uint8, sep="")
        arr = arr.reshape(self.height, self.width, 4)
        return arr[::-1, :, 0:3]

    def __del__(self):
        """Close any remaining viewer window when the object is finalized."""
        self.close()


def _add_attrs(geom, attrs):
    """Apply supported color and line-width keyword attributes to a geometry."""
    if "color" in attrs:
        geom.set_color(*attrs["color"])
    if "linewidth" in attrs:
        geom.set_linewidth(attrs["linewidth"])


class Geom(object):
    """Drawable geometry with a stack of rendering attributes."""

    def __init__(self):
        """Initialize the default color and rendering-attribute list."""
        self._color = Color((0, 0, 0, 1.0))
        self.attrs = [self._color]

    def render(self):
        """Enable attributes, draw the geometry, and unwind the rendering state afterward."""
        for attr in reversed(self.attrs):
            attr.enable()
        self.render1()
        for attr in self.attrs:
            attr.disable()

    def render1(self):
        """Define the primitive draw operation in a concrete geometry subclass."""
        raise NotImplementedError

    def add_attr(self, attr):
        """Append a rendering-state attribute to this geometry."""
        self.attrs.append(attr)

    def set_color(self, r, g, b):
        """Update the geometry's color attribute."""
        self._color.vec4 = (r, g, b, 1)


class Attr(object):
    """Rendering-state attribute applied around a geometry draw call."""

    def enable(self):
        """Define how a concrete attribute enters its rendering state."""
        raise NotImplementedError

    def disable(self):
        """Leave rendering state unchanged unless a concrete attribute overrides this hook."""
        pass


class Transform(Attr):
    """Translation, rotation, and scale applied through the OpenGL matrix stack."""

    def __init__(self, translation=(0.0, 0.0), rotation=0.0, scale=(1, 1)):
        """Initialize translation, rotation in radians, and axis scale factors."""
        self.set_translation(*translation)
        self.set_rotation(rotation)
        self.set_scale(*scale)

    def enable(self):
        """Push the matrix stack and apply translation, rotation, and scale."""
        glPushMatrix()
        glTranslatef(self.translation[0], self.translation[1], 0)  # translate to GL loc ppint
        glRotatef(RAD2DEG * self.rotation, 0, 0, 1.0)
        glScalef(self.scale[0], self.scale[1], 1)

    def disable(self):
        """Pop the matrix stack to restore the previous coordinate transform."""
        glPopMatrix()

    def set_translation(self, newx, newy):
        """Set the horizontal and vertical translation in world coordinates."""
        self.translation = (float(newx), float(newy))

    def set_rotation(self, new):
        """Set the rotation angle in radians."""
        self.rotation = float(new)

    def set_scale(self, newx, newy):
        """Set independent horizontal and vertical scale factors."""
        self.scale = (float(newx), float(newy))


class Color(Attr):
    """RGBA color attribute for geometry rendering."""

    def __init__(self, vec4):
        """Store the RGBA color used when enabling this attribute."""
        self.vec4 = vec4

    def enable(self):
        """Set the active OpenGL color."""
        glColor4f(*self.vec4)


class LineStyle(Attr):
    """OpenGL stipple-pattern attribute for line rendering."""

    def __init__(self, style):
        """Store the line-stipple pattern."""
        self.style = style

    def enable(self):
        """Enable the stored line-stipple pattern."""
        glEnable(GL_LINE_STIPPLE)
        glLineStipple(1, self.style)

    def disable(self):
        """Disable line stippling after rendering the associated geometry."""
        glDisable(GL_LINE_STIPPLE)


class LineWidth(Attr):
    """Stroke-width attribute applied before line rendering."""

    def __init__(self, stroke):
        """Store the requested stroke width."""
        self.stroke = stroke

    def enable(self):
        """Set the active OpenGL stroke width."""
        glLineWidth(self.stroke)


class Point(Geom):
    """Single point at the local coordinate origin."""

    def __init__(self):
        """Initialize the point's inherited rendering attributes."""
        Geom.__init__(self)

    def render1(self):
        """Draw the local origin point using the active rendering attributes."""
        glBegin(GL_POINTS)  # draw point
        glVertex3f(0.0, 0.0, 0.0)
        glEnd()


class FilledPolygon(Geom):
    """Filled polygon with an outlined boundary."""

    def __init__(self, v):
        """Store polygon vertices and initialize shared rendering attributes."""
        Geom.__init__(self)
        self.v = v

    def render1(self):
        """Draw the polygon interior and boundary using the active rendering attributes."""
        if len(self.v) == 4:
            glBegin(GL_QUADS)
        elif len(self.v) > 4:
            glBegin(GL_POLYGON)
        else:
            glBegin(GL_TRIANGLES)
        for p in self.v:
            glVertex3f(p[0], p[1], 0)  # draw each vertex
        glEnd()


def make_circle(radius=10, res=30, filled=True):
    """Approximate a circle with res vertices and return filled or outlined geometry."""
    points = []
    for i in range(res):
        ang = 2 * math.pi * i / res
        points.append((math.cos(ang) * radius, math.sin(ang) * radius))
    if filled:
        return FilledPolygon(points)
    else:
        return PolyLine(points, True)


def make_polygon(v, filled=True):
    """Return a filled polygon or closed outline from the supplied vertices."""
    if filled:
        return FilledPolygon(v)
    else:
        return PolyLine(v, True)


def make_polyline(v):
    """Return an open line strip joining the supplied vertices."""
    return PolyLine(v, False)


def make_capsule(length, width):
    """Build a capsule from a rectangle and two circular end caps."""
    l, r, t, b = 0, length, width / 2, -width / 2
    box = make_polygon([(l, b), (l, t), (r, t), (r, b)])
    circ0 = make_circle(width / 2)
    circ1 = make_circle(width / 2)
    circ1.add_attr(Transform(translation=(length, 0)))
    geom = Compound([box, circ0, circ1])
    return geom


class Compound(Geom):
    """Collection of geometries rendered under shared color and transform attributes."""

    def __init__(self, gs):
        """Store child geometries and remove their individual colors so the compound color is
        shared.
        """
        Geom.__init__(self)
        self.gs = gs
        for g in self.gs:
            g.attrs = [a for a in g.attrs if not isinstance(a, Color)]

    def render1(self):
        """Draw the child geometries using the active rendering attributes."""
        for g in self.gs:
            g.render()


class PolyLine(Geom):
    """Connected line vertices rendered as an open strip or closed loop."""

    def __init__(self, v, close):
        """Store vertices, closed/open behavior, and the line-width attribute."""
        Geom.__init__(self)
        self.v = v
        self.close = close
        self.linewidth = LineWidth(2)
        self.add_attr(self.linewidth)

    def render1(self):
        """Draw the connected vertices using the active rendering attributes."""
        glBegin(GL_LINE_LOOP if self.close else GL_LINE_STRIP)
        for p in self.v:
            glVertex3f(p[0], p[1], 0)  # draw each vertex
        glEnd()

    def set_linewidth(self, x):
        """Set the stroke width used when rendering this polyline."""
        self.linewidth.stroke = x


class Line(Geom):
    """Single line segment between two local-coordinate endpoints."""

    def __init__(self, start=(0.0, 0.0), end=(0.0, 0.0)):
        """Store endpoints and initialize the line's rendering attributes."""
        Geom.__init__(self)
        self.start = start
        self.end = end
        self.linewidth = LineWidth(1)
        self.add_attr(self.linewidth)

    def render1(self):
        """Draw the endpoint segment using the active rendering attributes."""
        glBegin(GL_LINES)
        glVertex2f(*self.start)
        glVertex2f(*self.end)
        glEnd()


class Image(Geom):
    """Image sprite centered at the local origin with a configured display size."""

    def __init__(self, fname, width, height):
        """Load the image and retain its target display dimensions."""
        Geom.__init__(self)
        self.width = width
        self.height = height
        img = pyglet.image.load(fname)
        self.img = img
        self.flip = False

    def render1(self):
        """Draw the centered image sprite using the active rendering attributes."""
        self.img.blit(-self.width / 2, -self.height / 2, width=self.width, height=self.height)


# ================================================================


class SimpleImageViewer(object):
    """Minimal window displaying successive RGB NumPy arrays."""

    def __init__(self, display=None, maxwidth=500):
        """Initialize lazy window creation and display configuration."""
        self.window = None
        self.isopen = False
        self.display = display
        self.maxwidth = maxwidth

    def imshow(self, arr):
        """Display an RGB array, creating the window on the first frame and processing window
        events.
        """
        if self.window is None:
            height, width, _channels = arr.shape
            if width > self.maxwidth:
                scale = self.maxwidth / width
                width = int(scale * width)
                height = int(scale * height)
            self.window = pyglet.window.Window(
                width=width, height=height, display=self.display, vsync=False, resizable=True
            )
            self.width = width
            self.height = height
            self.isopen = True

            @self.window.event
            def on_resize(width, height):
                """Record the new window dimensions for subsequent image blits."""
                self.width = width
                self.height = height

            @self.window.event
            def on_close():
                """Mark the image viewer as closed when the window receives a close event."""
                self.isopen = False

        assert len(arr.shape) == 3, "You passed in an image with the wrong number shape"
        image = pyglet.image.ImageData(
            arr.shape[1], arr.shape[0], "RGB", arr.tobytes(), pitch=arr.shape[1] * -3
        )
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        texture = image.get_texture()
        texture.width = self.width
        texture.height = self.height
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()
        texture.blit(0, 0)  # draw
        self.window.flip()

    def close(self):
        """Close the viewer window and release its rendering resources."""
        if self.isopen:
            self.window.close()
            self.isopen = False

    def __del__(self):
        """Close any remaining viewer window when the object is finalized."""
        self.close()
