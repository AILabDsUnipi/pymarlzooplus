# Code adapted dy:
# https://github.com/yuchen-x/MacDeepMARL/blob/master/src/rlmamr/my_env/rendering.py

from __future__ import annotations, division

import math
import os
import sys
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, Union

import numpy as np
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


from pymarlzooplus.utils.media.rendering_utils import close_viewer_window, finalize_viewer_window

if TYPE_CHECKING:
    from numpy import ndarray
    from pyglet.canvas import Display
    from pyglet.window import Window


RAD2DEG = 57.29577951308232


def get_display(spec: Union[str, Display]) -> Optional[Display]:
    """Convert a display specification (such as, 0) into an actual Display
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
        width (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
        height (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
        display (Optional[bool]): Whether to enable the named diagnostic, rendering,
            recomputation, or plotting behavior. Defaults to ``None``.

    Attributes:
        window (Optional[Window]): Owned native window; None before allocation
            and after successful closure. Explicit close() releases its GL context.
        isopen (bool): Whether the viewer currently has an open rendering window.
    """

    # Immutable initial state also supports finalization before __init__ begins.
    # Actual windows and subsequent state belong to individual instances.
    window: Optional[Window] = None
    isopen: bool = False

    def __init__(self, width: float, height: float, display: Optional[bool] = None) -> None:
        """Create the rendering window, pixel/world dimensions, and persistent draw state.

        Args:
            width (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            height (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            display (Optional[bool]): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.
        """
        self.window = None
        self.isopen = False
        display = get_display(display)

        self.width = width
        self.height = height
        try:
            self.window = pyglet.window.Window(width=width, height=height, display=display)
            self.window.on_close = self.window_closed_by_user
            self.isopen = True
            self.geoms = []
            self.onetime_geoms = []
            self.transform = Transform()

            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        except BaseException:
            # A failed GL setup can leave an allocated window and callback cycle.
            self.close()
            raise

    def close(self) -> None:
        """Release the native window once and clear the viewer's open state.

        Returns:
            None: Safe for repeated calls and incomplete initialization. Native
                errors propagate and retain the window reference for retry.
        """
        close_viewer_window(self)

    def window_closed_by_user(self) -> None:
        """Release the native window when the user requests closure.

        Returns:
            None: Uses the same repeatable cleanup as explicit environment closure.
        """
        self.close()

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

    def add_geom(self, geom: Geom) -> None:
        """Append geometry that persists across rendered frames.

        Args:
            geom (Geom): Geometry object to add to the scene or render with the supplied
                attributes.

        Returns:
            None: No value is returned.
        """
        self.geoms.append(geom)

    def pop_geom(self, idx: int) -> None:
        """Remove the persistent geometry at the requested index.

        Args:
            idx (int): Zero-based entry or graph-node index in the corresponding collection.

        Returns:
            None: No value is returned.
        """
        self.geoms.pop(idx)

    def add_onetime(self, geom: Geom) -> None:
        """Append geometry drawn for the next frame only.

        Args:
            geom (Geom): Geometry object to add to the scene or render with the supplied
                attributes.

        Returns:
            None: No value is returned.
        """
        self.onetime_geoms.append(geom)

    def render(self, return_rgb_array: bool = False) -> Union[ndarray, bool]:
        """Draw the current frame and process window events.

        When return_rgb_array is true, read RGB pixels before swapping buffers. One-frame
        geometry is cleared after display; persistent geometry remains available for the next
        frame.

        Args:
            return_rgb_array (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.

        Returns:
            Union[ndarray, bool]: RGB pixels when requested, otherwise the open-state
                flag. Returns False if the window closes before or during this frame.
        """
        if self.window is None:
            return False
        glClearColor(1, 1, 1, 1)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()
        if self.window is None:
            return False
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
            # Decode RGBA bytes on NumPy 1 and 2. Copy to retain a writable,
            # independently owned pixel buffer before reshaping (height, width, 4).
            arr = np.frombuffer(image_data.get_data(), dtype=np.uint8).copy()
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
    def draw_circle(
        self, radius: float = 10, res: int = 30, filled: bool = True, **attrs: Any
    ) -> Union[FilledPolygon, PolyLine]:
        """Create a circle, apply its attributes, and queue it for one frame.

        Args:
            radius (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer. Defaults to ``10``.
            res (int): Number of polygon vertices used to approximate the circle. Defaults to
                ``30``.
            filled (bool): Whether geometry is filled or its final vertex connects back to the
                first vertex. Defaults to ``True``.
            attrs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            Union[FilledPolygon, PolyLine]: Create a circle, apply its attributes, and queue it
                for one frame.
        """
        geom = make_circle(radius=radius, res=res, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polygon(
        self, v: Sequence[Tuple[float, float]], filled: bool = True, **attrs: Any
    ) -> Union[FilledPolygon, PolyLine]:
        """Create a polygon, apply its attributes, and queue it for one frame.

        Args:
            v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
                defining the polygon or polyline.
            filled (bool): Whether geometry is filled or its final vertex connects back to the
                first vertex. Defaults to ``True``.
            attrs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            Union[FilledPolygon, PolyLine]: Create a polygon, apply its attributes, and queue it
                for one frame.
        """
        geom = make_polygon(v=v, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polyline(self, v: Sequence[Tuple[float, float]], **attrs: Any) -> PolyLine:
        """Create a polyline, apply its attributes, and queue it for one frame.

        Args:
            v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
                defining the polygon or polyline.
            attrs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            PolyLine: Create a polyline, apply its attributes, and queue it for one frame.
        """
        geom = make_polyline(v=v)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_line(self, start: Tuple[float, float], end: Tuple[float, float], **attrs: Any) -> Line:
        """Create a line, apply its attributes, and queue it for one frame.

        Args:
            start (Tuple[float, float]): Line endpoint in the viewer coordinate system.
            end (Tuple[float, float]): Line endpoint in the viewer coordinate system.
            attrs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            Line: Create a line, apply its attributes, and queue it for one frame.
        """
        geom = Line(start, end)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def get_array(self) -> ndarray:
        """Read the color buffer as an RGB array, flipping OpenGL's vertical pixel order.

        Returns:
            ndarray: Read the color buffer as an RGB array, flipping OpenGL's vertical pixel
                order.
        """
        self.window.flip()
        image_data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        self.window.flip()
        # Decode RGBA bytes on NumPy 1 and 2. Copy to retain a writable,
        # independently owned pixel buffer before reshaping (height, width, 4).
        arr = np.frombuffer(image_data.get_data(), dtype=np.uint8).copy()
        arr = arr.reshape(self.height, self.width, 4)
        return arr[::-1, :, 0:3]

    def __del__(self) -> None:
        """Close during garbage collection while avoiding OpenGL at interpreter exit.

        Returns:
            None: Explicit close() owns normal cleanup; this is a fallback for
                abandoned viewers only while Python's runtime is still usable.
        """
        finalize_viewer_window(self)


def _add_attrs(geom: Geom, attrs: Sequence[Attr]) -> None:
    """Apply supported color and line-width keyword attributes to a geometry.

    Args:
        geom (Geom): Geometry object to add to the scene or render with the supplied
            attributes.
        attrs (Sequence[Attr]): Rendering attributes or child geometries applied in their
            supplied order.

    Returns:
        None: No value is returned.
    """
    if "color" in attrs:
        geom.set_color(*attrs["color"])
    if "linewidth" in attrs:
        geom.set_linewidth(attrs["linewidth"])


class Geom(object):
    """Drawable geometry with a stack of rendering attributes."""

    def __init__(self) -> None:
        """Initialize the default color and rendering-attribute list.

        Returns:
            None: Initializes the instance in place.
        """
        self._color = Color((0, 0, 0, 1.0))
        self.attrs = [self._color]

    def render(self) -> None:
        """Enable attributes, draw the geometry, and unwind the rendering state afterward.

        Returns:
            None: No value is returned.
        """
        for attr in reversed(self.attrs):
            attr.enable()
        self.render1()
        for attr in self.attrs:
            attr.disable()

    def render1(self) -> None:
        """Define the primitive draw operation in a concrete geometry subclass.

        Returns:
            None: Concrete subclasses perform the OpenGL operation; the abstract base raises
                NotImplementedError.
        """
        raise NotImplementedError

    def add_attr(self, attr: Attr) -> None:
        """Append a rendering-state attribute to this geometry.

        Args:
            attr (Attr): Rendering-state attribute to bind before drawing this geometry.

        Returns:
            None: No value is returned.
        """
        self.attrs.append(attr)

    def set_color(self, r: float, g: float, b: float) -> None:
        """Update the geometry's color attribute.

        Args:
            r (float): Color-channel intensity in the OpenGL range from zero to one.
            g (float): Color-channel intensity in the OpenGL range from zero to one.
            b (float): Color-channel intensity in the OpenGL range from zero to one.

        Returns:
            None: No value is returned.
        """
        self._color.vec4 = (r, g, b, 1)


class Attr(object):
    """Rendering-state attribute applied around a geometry draw call."""

    def enable(self) -> None:
        """Define how a concrete attribute enters its rendering state.

        Returns:
            None: Concrete subclasses perform the OpenGL operation; the abstract base raises
                NotImplementedError.
        """
        raise NotImplementedError

    def disable(self) -> None:
        """Leave rendering state unchanged unless a concrete attribute overrides this hook.

        Returns:
            None: No value is returned.
        """
        pass


class Transform(Attr):
    """Translation, rotation, and scale applied through the OpenGL matrix stack.

    Args:
        translation (Tuple[float, float]): Horizontal and vertical translation or scale
            factors. Defaults to ``(0.0, 0.0)``.
        rotation (float): Geometric size, coordinate, or scale in the coordinate system of
            the current renderer. Defaults to ``0.0``.
        scale (Tuple[float, float]): Horizontal and vertical translation or scale factors.
            Defaults to ``(1, 1)``.
    """

    def __init__(
        self,
        translation: Tuple[float, float] = (0.0, 0.0),
        rotation: float = 0.0,
        scale: Tuple[float, float] = (1, 1),
    ) -> None:
        """Initialize translation, rotation in radians, and axis scale factors.

        Args:
            translation (Tuple[float, float]): Horizontal and vertical translation or scale
                factors. Defaults to ``(0.0, 0.0)``.
            rotation (float): Geometric size, coordinate, or scale in the coordinate system of
                the current renderer. Defaults to ``0.0``.
            scale (Tuple[float, float]): Horizontal and vertical translation or scale factors.
                Defaults to ``(1, 1)``.

        Returns:
            None: Initializes the instance in place.
        """
        self.set_translation(*translation)
        self.set_rotation(rotation)
        self.set_scale(*scale)

    def enable(self) -> None:
        """Push the matrix stack and apply translation, rotation, and scale.

        Returns:
            None: No value is returned.
        """
        glPushMatrix()
        glTranslatef(self.translation[0], self.translation[1], 0)  # translate to GL loc ppint
        glRotatef(RAD2DEG * self.rotation, 0, 0, 1.0)
        glScalef(self.scale[0], self.scale[1], 1)

    def disable(self) -> None:
        """Pop the matrix stack to restore the previous coordinate transform.

        Returns:
            None: No value is returned.
        """
        glPopMatrix()

    def set_translation(self, newx: int, newy: int) -> None:
        """Set the horizontal and vertical translation in world coordinates.

        Args:
            newx (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            newy (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.

        Returns:
            None: No value is returned.
        """
        self.translation = (float(newx), float(newy))

    def set_rotation(self, new: float) -> None:
        """Set the rotation angle in radians.

        Args:
            new (float): Replacement rotation angle in radians.

        Returns:
            None: No value is returned.
        """
        self.rotation = float(new)

    def set_scale(self, newx: int, newy: int) -> None:
        """Set independent horizontal and vertical scale factors.

        Args:
            newx (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            newy (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.

        Returns:
            None: No value is returned.
        """
        self.scale = (float(newx), float(newy))


class Color(Attr):
    """RGBA color attribute for geometry rendering.

    Args:
        vec4 (Tuple[float, float, float, float]): Red, green, blue, and alpha channels for
            the rendering color.
    """

    def __init__(self, vec4: Tuple[float, float, float, float]) -> None:
        """Store the RGBA color used when enabling this attribute.

        Args:
            vec4 (Tuple[float, float, float, float]): Red, green, blue, and alpha channels for
                the rendering color.

        Returns:
            None: Initializes the instance in place.
        """
        self.vec4 = vec4

    def enable(self) -> None:
        """Set the active OpenGL color.

        Returns:
            None: No value is returned.
        """
        glColor4f(*self.vec4)


class LineStyle(Attr):
    """OpenGL stipple-pattern attribute for line rendering.

    Args:
        style (str): Rendering or plotting style selected for the current figure.
    """

    def __init__(self, style: str) -> None:
        """Store the line-stipple pattern.

        Args:
            style (str): Rendering or plotting style selected for the current figure.

        Returns:
            None: Initializes the instance in place.
        """
        self.style = style

    def enable(self) -> None:
        """Enable the stored line-stipple pattern.

        Returns:
            None: No value is returned.
        """
        glEnable(GL_LINE_STIPPLE)
        glLineStipple(1, self.style)

    def disable(self) -> None:
        """Disable line stippling after rendering the associated geometry.

        Returns:
            None: No value is returned.
        """
        glDisable(GL_LINE_STIPPLE)


class LineWidth(Attr):
    """Stroke-width attribute applied before line rendering.

    Args:
        stroke (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
    """

    def __init__(self, stroke: float) -> None:
        """Store the requested stroke width.

        Args:
            stroke (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.

        Returns:
            None: Initializes the instance in place.
        """
        self.stroke = stroke

    def enable(self) -> None:
        """Set the active OpenGL stroke width.

        Returns:
            None: No value is returned.
        """
        glLineWidth(self.stroke)


class Point(Geom):
    """Single point at the local coordinate origin."""

    def __init__(self) -> None:
        """Initialize the point's inherited rendering attributes.

        Returns:
            None: Initializes the instance in place.
        """
        Geom.__init__(self)

    def render1(self) -> None:
        """Draw the local origin point using the active rendering attributes.

        Returns:
            None: No value is returned.
        """
        glBegin(GL_POINTS)  # draw point
        glVertex3f(0.0, 0.0, 0.0)
        glEnd()


class FilledPolygon(Geom):
    """Filled polygon with an outlined boundary.

    Args:
        v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
            defining the polygon or polyline.
    """

    def __init__(self, v: Sequence[Tuple[float, float]]) -> None:
        """Store polygon vertices and initialize shared rendering attributes.

        Args:
            v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
                defining the polygon or polyline.

        Returns:
            None: Initializes the instance in place.
        """
        Geom.__init__(self)
        self.v = v

    def render1(self) -> None:
        """Draw the polygon interior and boundary using the active rendering attributes.

        Returns:
            None: No value is returned.
        """
        if len(self.v) == 4:
            glBegin(GL_QUADS)
        elif len(self.v) > 4:
            glBegin(GL_POLYGON)
        else:
            glBegin(GL_TRIANGLES)
        for p in self.v:
            glVertex3f(p[0], p[1], 0)  # draw each vertex
        glEnd()


def make_circle(
    radius: float = 10, res: int = 30, filled: bool = True
) -> Union[FilledPolygon, PolyLine]:
    """Approximate a circle with res vertices and return filled or outlined geometry.

    Args:
        radius (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer. Defaults to ``10``.
        res (int): Number of polygon vertices used to approximate the circle. Defaults to
            ``30``.
        filled (bool): Whether geometry is filled or its final vertex connects back to the
            first vertex. Defaults to ``True``.

    Returns:
        Union[FilledPolygon, PolyLine]: Approximate a circle with res vertices and return
            filled or outlined geometry.
    """
    points = []
    for i in range(res):
        ang = 2 * math.pi * i / res
        points.append((math.cos(ang) * radius, math.sin(ang) * radius))
    if filled:
        return FilledPolygon(points)
    else:
        return PolyLine(points, True)


def make_polygon(
    v: Sequence[Tuple[float, float]], filled: bool = True
) -> Union[FilledPolygon, PolyLine]:
    """Return a filled polygon or closed outline from the supplied vertices.

    Args:
        v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
            defining the polygon or polyline.
        filled (bool): Whether geometry is filled or its final vertex connects back to the
            first vertex. Defaults to ``True``.

    Returns:
        Union[FilledPolygon, PolyLine]: a filled polygon or closed outline from the supplied
            vertices.
    """
    if filled:
        return FilledPolygon(v)
    else:
        return PolyLine(v, True)


def make_polyline(v: Sequence[Tuple[float, float]]) -> PolyLine:
    """Return an open line strip joining the supplied vertices.

    Args:
        v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
            defining the polygon or polyline.

    Returns:
        PolyLine: an open line strip joining the supplied vertices.
    """
    return PolyLine(v, False)


def make_capsule(length: float, width: float) -> Compound:
    """Build a capsule from a rectangle and two circular end caps.

    Args:
        length (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
        width (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.

    Returns:
        Compound: Build a capsule from a rectangle and two circular end caps.
    """
    l, r, t, b = 0, length, width / 2, -width / 2
    box = make_polygon([(l, b), (l, t), (r, t), (r, b)])
    circ0 = make_circle(width / 2)
    circ1 = make_circle(width / 2)
    circ1.add_attr(Transform(translation=(length, 0)))
    geom = Compound([box, circ0, circ1])
    return geom


class Compound(Geom):
    """Collection of geometries rendered under shared color and transform attributes.

    Args:
        gs (Sequence[Geom]): Rendering attributes or child geometries applied in their
            supplied order.
    """

    def __init__(self, gs: Sequence[Geom]) -> None:
        """Store child geometries and remove their individual colors so the compound color is
        shared.

        Args:
            gs (Sequence[Geom]): Rendering attributes or child geometries applied in their
                supplied order.

        Returns:
            None: Initializes the instance in place.
        """
        Geom.__init__(self)
        self.gs = gs
        for g in self.gs:
            g.attrs = [a for a in g.attrs if not isinstance(a, Color)]

    def render1(self) -> None:
        """Draw the child geometries using the active rendering attributes.

        Returns:
            None: No value is returned.
        """
        for g in self.gs:
            g.render()


class PolyLine(Geom):
    """Connected line vertices rendered as an open strip or closed loop.

    Args:
        v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
            defining the polygon or polyline.
        close (bool): Whether geometry is filled or its final vertex connects back to the
            first vertex.
    """

    def __init__(self, v: Sequence[Tuple[float, float]], close: bool) -> None:
        """Store vertices, closed/open behavior, and the line-width attribute.

        Args:
            v (Sequence[Tuple[float, float]]): Ordered vertices in renderer coordinates,
                defining the polygon or polyline.
            close (bool): Whether geometry is filled or its final vertex connects back to the
                first vertex.

        Returns:
            None: Initializes the instance in place.
        """
        Geom.__init__(self)
        self.v = v
        self.close = close
        self.linewidth = LineWidth(2)
        self.add_attr(self.linewidth)

    def render1(self) -> None:
        """Draw the connected vertices using the active rendering attributes.

        Returns:
            None: No value is returned.
        """
        glBegin(GL_LINE_LOOP if self.close else GL_LINE_STRIP)
        for p in self.v:
            glVertex3f(p[0], p[1], 0)  # draw each vertex
        glEnd()

    def set_linewidth(self, x: float) -> None:
        """Set the stroke width used when rendering this polyline.

        Args:
            x (float): Coordinate in the renderer's local coordinate system.

        Returns:
            None: No value is returned.
        """
        self.linewidth.stroke = x


class Line(Geom):
    """Single line segment between two local-coordinate endpoints.

    Args:
        start (Tuple[float, float]): Line endpoint in the viewer coordinate system. Defaults
            to ``(0.0, 0.0)``.
        end (Tuple[float, float]): Line endpoint in the viewer coordinate system. Defaults
            to ``(0.0, 0.0)``.
    """

    def __init__(
        self, start: Tuple[float, float] = (0.0, 0.0), end: Tuple[float, float] = (0.0, 0.0)
    ) -> None:
        """Store endpoints and initialize the line's rendering attributes.

        Args:
            start (Tuple[float, float]): Line endpoint in the viewer coordinate system. Defaults
                to ``(0.0, 0.0)``.
            end (Tuple[float, float]): Line endpoint in the viewer coordinate system. Defaults
                to ``(0.0, 0.0)``.

        Returns:
            None: Initializes the instance in place.
        """
        Geom.__init__(self)
        self.start = start
        self.end = end
        self.linewidth = LineWidth(1)
        self.add_attr(self.linewidth)

    def render1(self) -> None:
        """Draw the endpoint segment using the active rendering attributes.

        Returns:
            None: No value is returned.
        """
        glBegin(GL_LINES)
        glVertex2f(*self.start)
        glVertex2f(*self.end)
        glEnd()


class Image(Geom):
    """Image sprite centered at the local origin with a configured display size.

    Args:
        fname (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.
        width (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
        height (float): Geometric size, coordinate, or scale in the coordinate system of the
            current renderer.
    """

    def __init__(self, fname: str, width: float, height: float) -> None:
        """Load the image and retain its target display dimensions.

        Args:
            fname (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.
            width (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.
            height (float): Geometric size, coordinate, or scale in the coordinate system of the
                current renderer.

        Returns:
            None: Initializes the instance in place.
        """
        Geom.__init__(self)
        self.width = width
        self.height = height
        img = pyglet.image.load(fname)
        self.img = img
        self.flip = False

    def render1(self) -> None:
        """Draw the centered image sprite using the active rendering attributes.

        Returns:
            None: No value is returned.
        """
        self.img.blit(-self.width / 2, -self.height / 2, width=self.width, height=self.height)


# ================================================================


class SimpleImageViewer(object):
    """Minimal window displaying successive RGB NumPy arrays.

    Args:
        display (Optional[bool]): Whether to enable the named diagnostic, rendering,
            recomputation, or plotting behavior. Defaults to ``None``.
        maxwidth (int): Minimum collection size or maximum rendered width allowed by the
            operation. Defaults to ``500``.

    Attributes:
        window (Optional[Window]): Owned native window; None before allocation
            and after successful closure. Explicit close() releases its GL context.
        isopen (bool): Whether the viewer currently has an open rendering window.
    """

    # Immutable initial state also supports finalization before __init__ begins.
    # Actual windows and subsequent state belong to individual instances.
    window: Optional[Window] = None
    isopen: bool = False

    def __init__(self, display: Optional[bool] = None, maxwidth: int = 500) -> None:
        """Initialize lazy window creation and display configuration.

        Args:
            display (Optional[bool]): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``None``.
            maxwidth (int): Minimum collection size or maximum rendered width allowed by the
                operation. Defaults to ``500``.

        Returns:
            None: Initializes the instance in place.
        """
        self.window = None
        self.isopen = False
        self.display = display
        self.maxwidth = maxwidth

    def imshow(self, arr: ndarray) -> None:
        """Display an RGB array, creating the window on the first frame and processing window
        events.

        Args:
            arr (ndarray): Image pixel array with height, width, and RGB channel axes.

        Returns:
            None: No value is returned.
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
            def on_resize(width: float, height: float) -> None:
                """Record the new window dimensions for subsequent image blits.

                Args:
                    width (float): Geometric size, coordinate, or scale in the coordinate system of the
                        current renderer.
                    height (float): Geometric size, coordinate, or scale in the coordinate system of the
                        current renderer.

                Returns:
                    None: No value is returned.
                """
                self.width = width
                self.height = height

            @self.window.event
            def on_close() -> None:
                """Release the image window when the user requests closure.

                Returns:
                    None: Shares the repeatable explicit-close path.
                """
                self.close()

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
        if self.window is None:
            return
        texture.blit(0, 0)  # draw
        self.window.flip()

    def close(self) -> None:
        """Release the native window once and clear the viewer's open state.

        Returns:
            None: Safe for repeated calls and incomplete initialization. Native
                errors propagate and retain the window reference for retry.
        """
        close_viewer_window(self)

    def __del__(self) -> None:
        """Close during garbage collection while avoiding OpenGL at interpreter exit.

        Returns:
            None: Explicit close() owns normal cleanup; this is a fallback for
                abandoned viewers only while Python's runtime is still usable.
        """
        finalize_viewer_window(self)
