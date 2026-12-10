from __future__ import annotations

import importlib
import os
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


class TestOpenGLPixels(unittest.TestCase):
    """Render actual OpenGL buffers through all three general-purpose legacy viewers.

    Run under Xvfb on CI. A red rectangle in the lower-left quadrant distinguishes
    RGB ordering and vertical orientation; tests also check ownership after another
    frame is drawn. Missing display/OpenGL support fails instead of skipping.
    """

    def test_rgb_buffers_and_window_lifecycle(self) -> None:
        """Verify actual RGBA decoding, RGB values, orientation, and clean window closure.

        Returns:
            None: A nonempty rendered frame and writable independent arrays are required.
        """
        modules = (
            "pymarlzooplus.envs.box_pushing.src.box_pushing_ai_py.rendering",
            "pymarlzooplus.envs.capture_target.src.capture_target_ai_py.rendering",
            "pymarlzooplus.envs.multiagent_particle_envs.mpe.rendering",
        )
        for module_name in modules:
            with self.subTest(renderer=module_name):
                module = importlib.import_module(module_name)
                viewer = module.Viewer(80, 60)
                try:
                    rectangle = module.FilledPolygon(((8, 6), (32, 6), (32, 24), (8, 24)))
                    rectangle.set_color(1.0, 0.0, 0.0)
                    viewer.add_geom(rectangle)
                    frame = viewer.render(return_rgb_array=True)
                    self.assertEqual(frame.shape, (60, 80, 3))
                    self.assertEqual(frame.dtype, np.uint8)
                    self.assertTrue(frame.flags.writeable)
                    np.testing.assert_array_equal(frame[45, 20], (255, 0, 0))
                    np.testing.assert_array_equal(frame[15, 20], (255, 255, 255))
                    preserved = frame.copy()
                    next_frame = viewer.render(return_rgb_array=True)
                    self.assertFalse(np.shares_memory(frame, next_frame))
                    np.testing.assert_array_equal(frame, preserved)
                    direct = viewer.get_array()
                    self.assertEqual(direct.shape, frame.shape)
                    self.assertEqual(direct.dtype, np.uint8)
                    self.assertTrue(direct.flags.writeable)
                    output_dir = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
                    if output_dir:
                        path = Path(output_dir)
                        path.mkdir(parents=True, exist_ok=True)
                        name = module_name.split(".")[2]
                        Image.fromarray(frame).save(path / (name + ".png"))
                finally:
                    viewer.close()


if __name__ == "__main__":
    unittest.main()
