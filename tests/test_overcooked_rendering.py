from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pymarlzooplus.envs import REGISTRY


class TestOvercookedRendering(unittest.TestCase):
    """Verify native Overcooked RGB output and its replacement visible-display path."""

    def test_native_frames_and_observations_survive_display(self) -> None:
        """Compare real simulator and SDL pixels before and after a state transition.

        Returns:
            None: Exact RGB equality, unchanged observations/state, active rendering,
            and owned-window cleanup are required with headless OpenCV installed.
        """
        environment = REGISTRY["overcooked"](
            key="cramped_room",
            time_limit=5,
            render=True,
        )
        try:
            environment.reset()
            for step in range(2):
                original = environment._env.render()
                observations = np.asarray(environment.get_obs()).copy()
                state = environment.get_state().copy()
                environment.render()
                self.assertTrue(environment.render_capable, environment.internal_print_info)
                displayed = environment._frame_viewer.read_pixels()
                self.assertEqual(displayed.dtype, np.uint8)
                self.assertGreater(float(np.ptp(displayed)), 0)
                np.testing.assert_array_equal(displayed, original)
                np.testing.assert_array_equal(environment.get_obs(), observations)
                np.testing.assert_array_equal(environment.get_state(), state)
                root = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
                if root:
                    output = Path(root) / "frame-viewer"
                    output.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(displayed).save(output / "overcooked-{}.png".format(step))
                environment.step([4, 4])
        finally:
            environment.close()
        self.assertIsNone(environment._frame_viewer.window)


if __name__ == "__main__":
    unittest.main()
