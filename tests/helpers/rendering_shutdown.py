from __future__ import annotations

import atexit
import importlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Tuple

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from pymarlzooplus.envs.multiagentenv import MultiAgentEnv

ENVIRONMENTS: Tuple[Tuple[str, str], ...] = (
    ("capturetarget", "CaptureTarget-6x6-1t-2a-v0"),
    ("boxpushing", "BoxPushing-6x6-2a-v0"),
)
RENDERERS: Tuple[str, ...] = (
    "pymarlzooplus.envs.capture_target.src.capture_target_ai_py.rendering",
    "pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py.rendering",
)


def make_environment(registry_key: str, key: str) -> MultiAgentEnv:
    """Construct the real public wrapper without allocating a rendering window.

    Args:
        registry_key (str): Capture Target or Box Pushing factory name.
        key (str): Corresponding Gymnasium registration identifier.

    Returns:
        MultiAgentEnv: Caller-owned environment requiring explicit close().
    """
    from pymarlzooplus.envs import REGISTRY

    return REGISTRY[registry_key](key=key, seed=2024, time_limit=4, render=False)


def record_unraisable(
    error: object,
    write: Callable[[int, bytes], int] = os.write,
    original: Callable[[object], None] = sys.__unraisablehook__,
) -> None:
    """Expose ignored finalizer errors even when the process exits successfully.

    Args:
        error (object): Interpreter-supplied unraisable-exception record.
        write (Callable[[int, bytes], int]): Captured native writer surviving teardown.
        original (Callable[[object], None]): Original hook retaining the traceback.

    Returns:
        None: Writes a stable marker before forwarding the diagnostic.
    """
    write(2, b"UNRAISABLE_RENDERER_CLEANUP\n")
    original(error)


class ShutdownWitness:
    """Retained sentinel proving that the child reaches actual interpreter finalization."""

    def __del__(
        self,
        write: Callable[[int, bytes], int] = os.write,
        is_finalizing: Callable[[], bool] = sys.is_finalizing,
    ) -> None:
        """Record the real shutdown phase without relying on cleared module globals.

        Args:
            write (Callable[[int, bytes], int]): Captured native stdout writer.
            is_finalizing (Callable[[], bool]): Captured interpreter-phase predicate.

        Returns:
            None: Emits a marker checked by the parent process.
        """
        if is_finalizing():
            write(1, b"RENDERER_INTERPRETER_FINALIZING\n")


class BrokenFinalizer:
    """Deliberately faulty sentinel used only to validate the shutdown test harness."""

    def __del__(self) -> None:
        """Produce an ignored exception that must be detected despite exit code zero.

        Raises:
            RuntimeError: Intentional harness-calibration failure.
        """
        raise RuntimeError("intentional renderer harness calibration")


def exercise_shutdown(mode: str) -> List[object]:
    """Render real windows and retain owners until normal process termination.

    Args:
        mode (str): explicit, interrupted, abandoned, or broken. The last mode
            injects an unrelated bad finalizer to prove stderr is examined.

    Returns:
        List[object]: Heterogeneous environment/viewer owners and sentinels. The
            module retains them so abandoned viewers reach actual interpreter exit.
    """
    import pyglet

    assert mode in ("explicit", "interrupted", "abandoned", "broken")
    owners = []
    windows = []
    frames = {}
    for registry_key, key in ENVIRONMENTS:
        environment = make_environment(registry_key, key)
        owners.append(environment)
        environment.reset()
        environment.render()
        assert environment.render_capable
        raw = environment.original_env.unwrapped
        frame = raw.render(mode="rgb_array")
        assert frame.shape == (800, 800, 3) and frame.dtype == np.uint8
        assert np.ptp(frame) > 0
        windows.append(raw.viewer.window)
        frames[registry_key] = list(frame.shape)
        artifacts = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if artifacts:
            destination = Path(artifacts) / "renderer-cleanup"
            destination.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(destination / (mode + "-" + registry_key + ".png"))

    for module_name in RENDERERS:
        module = importlib.import_module(module_name)
        viewer = module.Viewer(80, 60)
        owners.append(viewer)
        frame = viewer.render(return_rgb_array=True)
        assert frame.shape == (60, 80, 3)
        windows.append(viewer.window)
        image_viewer = module.SimpleImageViewer()
        owners.append(image_viewer)
        image_viewer.imshow(np.full((60, 80, 3), 127, dtype=np.uint8))
        windows.append(image_viewer.window)

    assert len(windows) == 6 and all(window in pyglet.app.windows for window in windows)
    if mode != "abandoned":
        try:
            try:
                if mode == "interrupted":
                    raise KeyboardInterrupt("simulated training interruption")
            finally:
                # Match runner ownership: release resources while Python is usable.
                for owner in owners:
                    owner.close()
                    owner.close()
        except KeyboardInterrupt:
            assert mode == "interrupted"
        assert all(window not in pyglet.app.windows for window in windows)
        assert all(window.context is None for window in windows)

    print(
        "RENDERING_SHUTDOWN "
        + json.dumps(
            {
                "mode": mode,
                "frames": frames,
                "owned_windows": len(windows),
                "open_owned_windows": sum(window in pyglet.app.windows for window in windows),
            }
        ),
        flush=True,
    )
    owners.append(ShutdownWitness())
    if mode == "broken":
        # Run this calibration after the program body, but before Python clears
        # stderr/unraisablehook. Some versions suppress diagnostics later in exit.
        atexit.register([BrokenFinalizer()].clear)
    return owners


if __name__ == "__main__":
    sys.unraisablehook = record_unraisable
    retained_owners = exercise_shutdown(sys.argv[1])
