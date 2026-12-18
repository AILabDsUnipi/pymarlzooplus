from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import unittest
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np
from PIL import Image

from tests.helpers.rendering_shutdown import ENVIRONMENTS, RENDERERS, make_environment

if TYPE_CHECKING:
    from pyglet.window import Window


class TestRenderingCleanup(unittest.TestCase):
    """Check real environment/window ownership under Xvfb without hiding shutdown errors."""

    def assert_window_closed(self, window: Window) -> None:
        """Check actual backend resource release rather than only a viewer boolean.

        Args:
            window (Window): Previously allocated Pyglet platform window.

        Returns:
            None: Requires removal from the live-window registry and no GL context.
        """
        import pyglet

        self.assertNotIn(window, pyglet.app.windows)
        self.assertIsNone(window.context)

    def test_wrappers_close_and_reopen_without_changing_pixels(self) -> None:
        """Require both public wrappers to release windows and preserve the rendered state.

        Returns:
            None: Closing before render, twice, and after reopening must all succeed.
        """
        for registry_key, key in ENVIRONMENTS:
            with self.subTest(environment=registry_key):
                environment = make_environment(registry_key, key)
                self.addCleanup(environment.close)
                raw = environment.original_env.unwrapped
                environment.close()
                environment.close()
                self.assertIsNone(raw.viewer)
                environment.reset()
                environment.render()
                self.assertTrue(environment.render_capable)
                before = raw.render(mode="rgb_array").copy()
                self.assertEqual(before.shape, (800, 800, 3))
                self.assertEqual(before.dtype, np.uint8)
                self.assertGreater(int(np.ptp(before)), 0)
                first_viewer = raw.viewer
                window = first_viewer.window
                with mock.patch.object(window, "close", wraps=window.close) as native_close:
                    environment.close()
                    environment.close()
                    first_viewer.__del__()
                    self.assertEqual(native_close.call_count, 1)
                self.assertIsNone(raw.viewer)
                self.assertIsNone(first_viewer.window)
                self.assertFalse(first_viewer.isopen)
                self.assert_window_closed(window)

                # The environment state is unchanged: only native resources reopen.
                after = environment.render_frame()
                self.assertIsNot(raw.viewer, first_viewer)
                np.testing.assert_array_equal(after, before)
                reopened = raw.viewer.window
                environment.close()
                self.assert_window_closed(reopened)
                artifacts = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
                if artifacts:
                    destination = Path(artifacts) / "renderer-cleanup"
                    destination.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(before).save(destination / (registry_key + "-before.png"))
                    Image.fromarray(after).save(destination / (registry_key + "-reopened.png"))

    def test_partial_initialization_releases_allocated_windows(self) -> None:
        """Exercise failures before allocation and during real post-allocation GL setup.

        Returns:
            None: Declared initial state supports cleanup before constructor execution,
            and errors during native-window or GL setup leave no live window.
        """
        import pyglet

        for module_name in RENDERERS:
            with self.subTest(renderer=module_name):
                module = importlib.import_module(module_name)
                for viewer_type in (module.Viewer, module.SimpleImageViewer):
                    partial = viewer_type.__new__(viewer_type)
                    partial.close()
                    partial.close()
                    partial.__del__()
                    self.assertIsNone(partial.window)
                baseline = set(pyglet.app.windows)
                with mock.patch.object(
                    module.pyglet.window,
                    "Window",
                    side_effect=RuntimeError("allocation failed"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                        module.Viewer(80, 60)
                with mock.patch.object(
                    module,
                    "glEnable",
                    side_effect=RuntimeError("GL setup failed"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "GL setup failed"):
                        module.Viewer(80, 60)
                self.assertEqual(set(pyglet.app.windows), baseline)

    def test_environment_constructor_failures_leave_cleanup_state_initialized(self) -> None:
        """Keep viewer ownership explicit when task initialization fails before rendering.

        Returns:
            None: Invalid grid dimensions raise their original error, after which both
            native environments can be closed repeatedly without creating a window.
        """
        from pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py.environment import BoxPushing
        from pymarlzooplus.envs.capture_target.src.capture_target_ai_py.environment import (
            CaptureTarget,
        )

        for environment_type, options in (
            (BoxPushing, {"n_agent": 2, "grid_dim": (8,)}),
            (CaptureTarget, {"n_target": 1, "n_agent": 2, "grid_dim": (8,)}),
        ):
            with self.subTest(environment=environment_type.__name__):
                environment = environment_type.__new__(environment_type)
                with self.assertRaises(ValueError):
                    environment.__init__(**options)
                self.assertIsNone(environment.viewer)
                environment.close()
                environment.close()

    def test_close_event_stops_drawing_and_image_viewers_reopen(self) -> None:
        """Release contexts during event dispatch without drawing into a destroyed window.

        Returns:
            None: Both viewer types close through their actual handlers; images can reopen.
        """
        from pyglet.event import EventDispatcher

        pixels = np.full((60, 80, 3), 127, dtype=np.uint8)
        for module_name in RENDERERS:
            with self.subTest(renderer=module_name):
                module = importlib.import_module(module_name)
                viewer = module.Viewer(80, 60)
                self.addCleanup(viewer.close)
                window = viewer.window
                # Dispatch through Pyglet's handler stack: @window.event handlers
                # are not the same callable as the default window.on_close method.
                dispatch_close = partial(EventDispatcher.dispatch_event, window, "on_close")
                with mock.patch.object(window, "dispatch_events", side_effect=dispatch_close):
                    self.assertIs(viewer.render(return_rgb_array=True), False)
                viewer.close()
                self.assert_window_closed(window)
                self.assertIs(viewer.render(), False)

                image_viewer = module.SimpleImageViewer()
                self.addCleanup(image_viewer.close)
                image_viewer.close()
                image_viewer.imshow(pixels)
                window = image_viewer.window
                dispatch_close = partial(EventDispatcher.dispatch_event, window, "on_close")
                with mock.patch.object(window, "dispatch_events", side_effect=dispatch_close):
                    image_viewer.imshow(pixels)
                self.assertFalse(image_viewer.isopen)
                self.assertIsNone(image_viewer.window)
                self.assert_window_closed(window)
                image_viewer.imshow(pixels)
                self.assertTrue(image_viewer.isopen)
                self.assertIsNot(image_viewer.window, window)
                reopened = image_viewer.window
                image_viewer.close()
                image_viewer.close()
                self.assert_window_closed(reopened)

    def test_cleanup_errors_propagate_and_allow_retry(self) -> None:
        """Keep normal-runtime cleanup failures visible and preserve their owned resource.

        Returns:
            None: An injected backend failure reaches the caller; a real retry closes it.
        """
        for registry_key, key in ENVIRONMENTS:
            with self.subTest(environment=registry_key):
                environment = make_environment(registry_key, key)
                self.addCleanup(environment.close)
                environment.reset()
                environment.render()
                viewer = environment.original_env.unwrapped.viewer
                window = viewer.window
                with mock.patch.object(window, "close", side_effect=RuntimeError("close failed")):
                    with self.assertRaisesRegex(RuntimeError, "close failed"):
                        environment.close()
                    self.assertIs(environment.original_env.unwrapped.viewer, viewer)
                    self.assertIs(viewer.window, window)
                    with self.assertRaisesRegex(RuntimeError, "close failed"):
                        viewer.__del__()
                environment.close()
                self.assert_window_closed(window)

    def test_reentrant_close_releases_the_window_once(self) -> None:
        """Handle a native close callback that reenters the viewer's cleanup path.

        Returns:
            None: Recursion must stop before a second native close call.
        """
        for module_name in RENDERERS:
            with self.subTest(renderer=module_name):
                module = importlib.import_module(module_name)
                viewer = module.Viewer(80, 60)
                self.addCleanup(viewer.close)
                window = viewer.window
                original_close = window.close

                def close_from_callback() -> None:
                    """Reenter viewer cleanup before completing the real native close.

                    Returns:
                        None: Releases the window after the callback returns.
                    """
                    viewer.close()
                    original_close()

                with mock.patch.object(window, "close", side_effect=close_from_callback) as close:
                    viewer.close()
                    close.assert_called_once_with()
                self.assert_window_closed(window)

    def test_finalizers_skip_opengl_only_when_finalizing(self) -> None:
        """Check the late-shutdown guard separately from ordinary garbage-collection cleanup.

        Returns:
            None: All four finalizers preserve live resources during simulated teardown
                and release them once called in the normal interpreter phase.
        """
        for module_name in RENDERERS:
            module = importlib.import_module(module_name)
            for viewer_type in (module.Viewer, module.SimpleImageViewer):
                with self.subTest(renderer=module_name, viewer=viewer_type.__name__):
                    if viewer_type is module.Viewer:
                        viewer = viewer_type(80, 60)
                        viewer.render()
                    else:
                        viewer = viewer_type()
                        viewer.imshow(np.zeros((60, 80, 3), dtype=np.uint8))
                    self.addCleanup(viewer.close)
                    window = viewer.window
                    with mock.patch.object(window, "close", wraps=window.close) as native_close:
                        with mock.patch(
                            "pymarlzooplus.utils.media.rendering_utils.sys.is_finalizing",
                            return_value=True,
                        ):
                            viewer.__del__()
                        native_close.assert_not_called()
                        self.assertIs(viewer.window, window)
                        viewer.__del__()
                        viewer.__del__()
                        native_close.assert_called_once_with()
                    self.assert_window_closed(window)

    def run_shutdown_process(self, mode: str) -> subprocess.CompletedProcess:
        """Capture the complete child lifetime, including stderr after unittest would finish.

        Args:
            mode (str): Scenario understood by tests.helpers.rendering_shutdown.

        Returns:
            subprocess.CompletedProcess: Bounded real rendering subprocess and its logs.
        """
        result = subprocess.run(
            [sys.executable, "-m", "tests.helpers.rendering_shutdown", mode],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True,
            text=True,
            timeout=90,
        )
        artifacts = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if artifacts:
            destination = Path(artifacts) / "renderer-cleanup"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / (mode + ".stdout.log")).write_text(result.stdout, encoding="utf-8")
            (destination / (mode + ".stderr.log")).write_text(result.stderr, encoding="utf-8")
        return result

    def test_real_interpreter_shutdown_is_clean(self) -> None:
        """Render and exit after explicit cleanup, interruption, or abandoned viewers.

        Returns:
            None: Requires real finalization, expected window counts, and no ignored errors.
        """
        reports = []
        for mode in ("explicit", "interrupted", "abandoned"):
            with self.subTest(mode=mode):
                result = self.run_shutdown_process(mode)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("RENDERER_INTERPRETER_FINALIZING", result.stdout)
                self.assertNotRegex(
                    result.stderr,
                    r"UNRAISABLE_RENDERER_CLEANUP|Exception ignored|sys\.meta_path|Traceback",
                )
                lines = [
                    line
                    for line in result.stdout.splitlines()
                    if line.startswith("RENDERING_SHUTDOWN ")
                ]
                self.assertEqual(len(lines), 1)
                report = json.loads(lines[0].split(" ", 1)[1])
                self.assertEqual(report["owned_windows"], 6)
                self.assertEqual(report["open_owned_windows"], 6 if mode == "abandoned" else 0)
                self.assertEqual(set(report["frames"]), {key for key, _ in ENVIRONMENTS})
                reports.append(report)
        artifacts = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if artifacts:
            path = Path(artifacts) / "renderer-cleanup" / "verification.json"
            path.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    def test_shutdown_harness_detects_ignored_errors(self) -> None:
        """Prove that a successful exit code cannot conceal a broken destructor.

        Returns:
            None: The deliberately faulty sentinel must produce a captured diagnostic.
        """
        result = self.run_shutdown_process("broken")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("UNRAISABLE_RENDERER_CLEANUP", result.stderr)
        self.assertIn("intentional renderer harness calibration", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
