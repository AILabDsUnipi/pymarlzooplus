from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Optional, Protocol

if TYPE_CHECKING:
    from pyglet.window import Window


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
        viewer (_WindowOwner): Geometry or image viewer whose window must close.

    Returns:
        None: Clears the window reference and marks the viewer closed. Repeated
            calls, including a callback reentering close(), have no native effect.

    Raises:
        BaseException: Any native cleanup failure or interruption is propagated.
            The window reference is retained for a subsequent explicit retry.
    """
    window = getattr(viewer, "window", None)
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
