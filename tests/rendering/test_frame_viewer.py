from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest import mock

import numpy as np
import pygame
from pygame._sdl2.video import Window

from pymarlzooplus.envs.overcooked_wrapper import _OvercookedWrapper
from pymarlzooplus.envs.pettingzoo_wrapper import _PettingZooWrapper
from pymarlzooplus.utils.media.rendering_utils import RGBFrameViewer


def pattern(height: int = 61, width: int = 79) -> np.ndarray:
    """Produce asymmetric RGB pixels exposing axis, channel, and uint8 mistakes.

    Args:
        height: Number of image rows.
        width: Number of image columns.

    Returns:
        ndarray: Independent (height, width, 3) uint8 image with unequal channels.
    """
    y, x = np.indices((height, width))
    return np.stack((x * 7 % 256, y * 11 % 256, (x + y) * 13 % 256), axis=-1).astype(
        np.uint8
    )


class TestFrameViewer(unittest.TestCase):
    """Exercise real SDL windows and pixels; missing displays are failures, never skips."""

    def assert_destroyed(self, window: Window) -> None:
        """Verify native destruction across Pygame and pygame-ce's getter conventions.

        Args:
            window: Previously owned native window, retained solely for this check.

        Returns:
            None: Requires a zero native ID or the backend's destroyed-window error.
        """
        try:
            self.assertEqual(window.id, 0)
        except pygame.error:
            pass

    def test_exact_rgb_frames_resize_and_input_ownership(self) -> None:
        """Read back real displayed pixels for contiguous and strided RGB inputs.

        Returns:
            None: Checks channel order, orientation, resize, exact values, ownership,
            repeated cleanup, and absence of an implicit reopen after close.
        """
        viewer = RGBFrameViewer("RGB pixel regression")
        self.addCleanup(viewer.close)
        self.assertIsNone(viewer.window)
        frames = (pattern(), pattern(94, 122)[::2, ::-2], pattern(73, 91))
        for frame in frames:
            before = frame.copy()
            self.assertTrue(viewer.show(frame))
            displayed = viewer.read_pixels()
            np.testing.assert_array_equal(displayed, before)
            np.testing.assert_array_equal(frame, before)
            self.assertFalse(np.shares_memory(displayed, frame))
            self.assertEqual(viewer.window.size, (frame.shape[1], frame.shape[0]))
            frame[:] = 0
            np.testing.assert_array_equal(viewer.read_pixels(), before)
        window = viewer.window
        viewer.close()
        viewer.close()
        self.assert_destroyed(window)
        self.assertFalse(viewer.show(pattern()))
        with self.assertRaises(RuntimeError):
            viewer.read_pixels()

    def test_other_windows_events_and_default_surface_survive(self) -> None:
        """Keep another viewer and a simulator's ordinary Pygame display independent.

        Returns:
            None: Closing one owned window preserves other pixels, window IDs,
            the default display surface, and unrelated application events.
        """
        pygame.display.init()
        native = pygame.display.set_mode((37, 29))
        first = RGBFrameViewer("First owned window")
        second = RGBFrameViewer("Second owned window")
        try:
            native.fill((23, 45, 67))
            pygame.display.flip()
            frame = pattern()
            first.show(frame)
            second.show(frame)
            self.assertIs(pygame.display.get_surface(), native)
            first_window = first.window
            second_id = second.window.id
            pygame.event.post(pygame.event.Event(pygame.USEREVENT, marker="preserve"))
            pygame.event.post(pygame.event.Event(pygame.WINDOWCLOSE, window=first_window))
            self.assertTrue(second.show(frame))
            self.assertFalse(first.show(frame))
            self.assert_destroyed(first_window)
            self.assertEqual(second.window.id, second_id)
            np.testing.assert_array_equal(second.read_pixels(), frame)
            self.assertIs(pygame.display.get_surface(), native)
            self.assertEqual(tuple(native.get_at((0, 0)))[:3], (23, 45, 67))
            events = pygame.event.get(pygame.USEREVENT)
            self.assertEqual([event.marker for event in events], ["preserve"])
        finally:
            first.close()
            second.close()
            # This test owns the ordinary display; the viewer must not quit it.
            pygame.display.quit()

    def test_invalid_frames_and_partial_initialization(self) -> None:
        """Reject invalid images before opening and clean up failed renderer creation.

        Returns:
            None: No live native window remains after a partial initialization failure.
        """
        viewer = RGBFrameViewer("Failure cleanup")
        self.addCleanup(viewer.close)
        for frame in (
            np.zeros((2, 3)),
            np.zeros((2, 3, 3)),
            np.zeros((0, 3, 3), dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                viewer.show(frame)
            self.assertIsNone(viewer.window)
        windows: List[Window] = []

        def create_window(*args: object, **kwargs: object) -> Window:
            """Retain the actual SDL window so its failed initialization can be checked.

            Args:
                args: Positional window-constructor arguments.
                kwargs: Named SDL window-constructor arguments.

            Returns:
                Window: Real window whose renderer will deliberately fail.
            """
            window = Window(*args, **kwargs)
            windows.append(window)
            return window

        with mock.patch("pygame._sdl2.video.Window", side_effect=create_window), mock.patch(
            "pygame._sdl2.video.Renderer",
            side_effect=RuntimeError("renderer unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "renderer unavailable"):
                viewer.show(pattern())
        self.assertEqual(len(windows), 1)
        self.assert_destroyed(windows[0])
        self.assertIsNone(viewer.window)

        active = RGBFrameViewer("Presentation failure cleanup")
        self.addCleanup(active.close)
        active.show(pattern())
        active_window = active.window
        with mock.patch("pygame.image.fromstring", side_effect=RuntimeError("upload failed")):
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                active.show(pattern())
        self.assertIsNone(active.window)
        self.assert_destroyed(active_window)

    def test_both_wrapper_display_paths_use_exact_rgb(self) -> None:
        """Drive actual wrapper render/close methods with controlled backend RGB frames.

        Returns:
            None: Both wrappers display exact pixels and release their owned window
            before invoking backend cleanup. Native PettingZoo human mode stays native.
        """
        for wrapper_type in (_OvercookedWrapper, _PettingZooWrapper):
            with self.subTest(wrapper=wrapper_type.__name__):
                frame = pattern()
                environment = wrapper_type.__new__(wrapper_type)
                environment.key = "display_fixture"
                environment.render_mode = "rgb_array"
                environment.render_capable = True
                environment.internal_print_info = None
                environment._frame_viewer = None
                closed = []

                def render_frame() -> np.ndarray:
                    """Return the controlled backend's RGB image without copying its storage.

                    Returns:
                        ndarray: Shared frame whose unchanged values are checked below.
                    """
                    return frame

                def close_backend() -> None:
                    """Require the wrapper's window to be gone before backend shutdown.

                    Returns:
                        None: Records backend cleanup after the ownership check.
                    """
                    self.assertIsNone(environment._frame_viewer.window)
                    closed.append(True)

                backend = SimpleNamespace(render=render_frame, close=close_backend)
                environment._env = backend
                environment.original_env = backend
                try:
                    environment.render()
                    self.assertTrue(environment.render_capable, environment.internal_print_info)
                    np.testing.assert_array_equal(environment._frame_viewer.read_pixels(), frame)
                finally:
                    environment.close()
                self.assertEqual(closed, [True])
        native = _PettingZooWrapper.__new__(_PettingZooWrapper)
        native.render_mode = "human"
        native.render_capable = True
        with mock.patch("pymarlzooplus.envs.pettingzoo_wrapper.RGBFrameViewer") as factory:
            native.render()
            factory.assert_not_called()

    def test_real_process_shutdown_releases_windows(self) -> None:
        """Exercise explicit, interruption, and normal-exit cleanup in real subprocesses.

        Returns:
            None: Native windows close before interpreter teardown without ignored
            exceptions. Full logs and close reports are retained as CI artifacts.
        """
        reports = []
        for mode in ("explicit", "interrupted", "abandoned"):
            result = subprocess.run(
                [sys.executable, "-m", "tests.helpers.rgb_viewer_shutdown", mode],
                capture_output=True,
                text=True,
                timeout=60,
            )
            root = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
            if root:
                output = Path(root) / "frame-viewer"
                output.mkdir(parents=True, exist_ok=True)
                (output / (mode + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
                (output / (mode + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotRegex(result.stderr, r"Exception ignored|Traceback|Segmentation fault")
            lines = [
                line
                for line in result.stdout.splitlines()
                if line.startswith("RGB_VIEWERS_CLOSED ")
            ]
            self.assertEqual(len(lines), 1, result.stdout + result.stderr)
            report = json.loads(lines[0].split(" ", 1)[1])
            self.assertEqual(report, {"mode": mode, "closed": 2})
            reports.append(report)
        if os.environ.get("PYMARL_COMPAT_ARTIFACTS"):
            (output / "shutdown.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
