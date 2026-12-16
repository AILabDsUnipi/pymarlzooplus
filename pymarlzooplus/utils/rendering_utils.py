from __future__ import annotations

import atexit
import os
import sys
from typing import TYPE_CHECKING, Optional, Protocol

import numpy as np

if TYPE_CHECKING:
    from pygame._sdl2.video import Renderer, Texture
    from pygame._sdl2.video import Window as SDLWindow
    from pyglet.window import Window


def display_available() -> bool:
    """Check for a desktop display without requiring X11 on native platforms.

    Returns:
        bool: Windows and macOS can initialize a native viewer directly. Unix
        sessions need an X11 or Wayland display. Backends handle initialization errors.
    """
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))



class _WindowOwner(Protocol):
    """Structural contract shared by geometry and image viewers.

    Attributes:
        window (Optional[Window]): Owned native window, or None before creation
            and after successful closure. Pyglet is imported only for type checking.
        isopen (bool): Whether the viewer currently accepts rendered frames.
    """

    window: Optional[Window]
    isopen: bool


def close_viewer_window(viewer: _WindowOwner) -> None:
    """Release an owned window once, including partially initialized viewers.

    Args:
        viewer (_WindowOwner): Geometry or image viewer whose declared window state
            exists even before its constructor runs.

    Returns:
        None: Clears the window reference and marks the viewer closed. Repeated
            calls, including a callback reentering close(), have no native effect.

    Raises:
        BaseException: Any native cleanup failure or interruption is propagated.
            The window reference is retained for a subsequent explicit retry.
    """
    window = viewer.window
    # Detach before native cleanup can dispatch callbacks. Do not rely on isopen:
    # a user-close event can mark a viewer closed while its window still exists.
    viewer.window = None
    viewer.isopen = False
    if window is not None:
        try:
            window.close()
        except BaseException:
            viewer.window = window
            raise


def finalize_viewer_window(viewer: _WindowOwner) -> None:
    """Provide garbage-collection fallback without calling OpenGL during shutdown.

    Args:
        viewer (_WindowOwner): Viewer being finalized; initialization may have failed.

    Returns:
        None: Closes during normal garbage collection. Once Python is finalizing,
            leaves process-owned native resources to the operating system because
            Pyglet's imports and OpenGL context may already be unavailable.

    Raises:
        BaseException: Normal-runtime cleanup failures remain visible. Explicit
            environment/viewer close() is the primary resource-release mechanism.
    """
    if not sys.is_finalizing():
        close_viewer_window(viewer)


class RGBFrameViewer:
    """Display RGB frames in one owned SDL window without OpenCV GUI dependencies.

    Pygame is imported and its video subsystem initialized on the first frame.
    Separate SDL windows preserve other simulators' display surfaces. This viewer
    consumes only events addressed to its own window, and never calls pygame.quit
    or display.quit. Explicit close releases textures, the renderer, and the window
    in that order. An atexit callback retains an opened viewer until close or normal
    process exit, avoiding native cleanup after Python module teardown.

    Args:
        title: Caption for the lazily created window.

    Attributes:
        window: Owned SDL window, or None before rendering and after closure.
        isopen: Whether show accepts frames; closing is permanent for this instance.
    """

    def __init__(self, title: str) -> None:
        """Record the caption without initializing graphics or opening a window.

        Args:
            title: Caption shown when the first RGB frame is displayed.

        Returns:
            None: Creates an unopened viewer owned by its environment wrapper.
        """
        self.title: str = title
        self.window: Optional[SDLWindow] = None
        self.isopen: bool = True
        self._renderer: Optional[Renderer] = None
        self._texture: Optional[Texture] = None

    def _process_events(self) -> None:
        """Handle this window's events while preserving events for other consumers.

        Returns:
            None: A close event releases this viewer. Unrelated native-window and
            application events are returned to Pygame's shared queue in their order.
        """
        import pygame

        window = self.window
        remaining = []
        for event in pygame.event.get():
            # Only window-associated Pygame events carry this optional external field.
            # Keep application and device events available to their own consumers.
            if getattr(event, "window", None) is window:
                if event.type == pygame.WINDOWCLOSE:
                    self.close()
            else:
                remaining.append(event)
        for event in remaining:
            pygame.event.post(event)

    def show(self, frame: np.ndarray) -> bool:
        """Present an RGB image without changing its channel order or input storage.

        Args:
            frame: Nonempty uint8 pixels shaped (height, width, 3), including
                non-contiguous views. Window dimensions follow the frame dimensions.

        Returns:
            bool: True after presenting, or False if this viewer was closed by its
            owner or by a window-close event. Closed viewers do not reopen themselves.

        Raises:
            ValueError: The frame shape or dtype is not the RGB uint8 contract.
            Exception: Native display initialization or presentation fails. Owned
                resources are released before the error reaches the wrapper.
        """
        if not self.isopen:
            return False
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.shape[0] == 0
            or frame.shape[1] == 0
        ):
            raise ValueError("RGB frames must have nonempty (height, width, 3) uint8 pixels")

        import pygame
        from pygame._sdl2.video import Renderer, Texture, Window

        height, width = frame.shape[:2]
        if self.window is None:
            try:
                pygame.display.init()
                self.window = Window(self.title, size=(width, height))
                # Software rendering is sufficient for diagnostic frames and works
                # under Xvfb without imposing a GPU or OpenGL requirement.
                self._renderer = Renderer(self.window, accelerated=0, vsync=False)
                atexit.register(self.close)
            except BaseException:
                self.close()
                raise
        try:
            self._process_events()
            if not self.isopen:
                return False
            if self.window.size != (width, height):
                self.window.size = (width, height)
            # SDL's buffer expects contiguous HWC RGB bytes. Copying here supports
            # negative strides and prevents later caller mutations from changing it.
            surface = pygame.image.fromstring(frame.tobytes(order="C"), (width, height), "RGB")
            self._texture = Texture.from_surface(self._renderer, surface)
            self._renderer.clear()
            self._texture.draw()
            self._renderer.present()
        except BaseException:
            # Wrappers can disable rendering after a backend error. Do not retain
            # a native window that they will no longer update or process events for.
            self.close()
            raise
        return True

    def read_pixels(self) -> np.ndarray:
        """Read the actual software-renderer target for diagnostics and pixel tests.

        Returns:
            ndarray: Independent uint8 (height, width, 3) RGB pixels. Pygame exposes
            width-major arrays, so the first two axes are exchanged without flipping.

        Raises:
            RuntimeError: No frame is currently displayed by an open viewer.
        """
        if self._renderer is None or not self.isopen:
            raise RuntimeError("The viewer has no open frame to read")
        import pygame

        return pygame.surfarray.array3d(self._renderer.to_surface()).transpose(1, 0, 2).copy()

    def close(self) -> None:
        """Release only this viewer's native resources; repeated calls are harmless.

        Returns:
            None: Marks the viewer closed and unregisters its shutdown callback.
            Other SDL windows and the process-wide video subsystem remain available.

        Raises:
            Exception: Native window cleanup fails; the window reference and shutdown
                callback remain available for an explicit retry.
        """
        self.isopen = False
        # Native children must release their SDL handles before their parent window.
        self._texture = None
        self._renderer = None
        if self.window is not None:
            self.window.destroy()
            self.window = None
        atexit.unregister(self.close)
