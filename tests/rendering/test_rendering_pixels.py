from __future__ import annotations

import importlib
import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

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

    def test_particle_window_close_during_event_dispatch(self) -> None:
        """Close one real agent window in the middle of a multi-view render.

        Returns:
            None. No drawing occurs on the released context. Its neighbor
            finishes the frame, cleanup releases both windows and rendering
            can recreate them with the same pixels and world state.
        """
        from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env

        with closing(make_env("simple_reference", shared_viewer=False)) as env:
            env.reset(seed=17)
            before = env.render(mode="rgb_array")
            first, second = env.viewers
            self.assertTrue(first.isopen and second.isopen)
            with patch.object(first.window, "dispatch_events", side_effect=first.window.on_close):
                frames = env.render(mode="rgb_array")
            self.assertIsNone(frames[0])
            self.assertIsNone(first.window.context)
            self.assertFalse(first.isopen)
            self.assertTrue(second.isopen)
            np.testing.assert_array_equal(frames[1], before[1])
            env.close()
            env.close()
            self.assertIsNone(second.window.context)
            self.assertEqual(env.viewers, [None, None])
            reopened = env.render(mode="rgb_array")
            for frame, expected in zip(reopened, before):
                np.testing.assert_array_equal(frame, expected)

    def test_crypto_message_channels_are_not_display_alpha(self) -> None:
        """Render SimpleCrypto's four-channel task colors without changing its messages.

        Returns:
            None: Both landmark centers must be opaque RGB pixels, while all original
                entity colors and the private communication key retain their values.
        """
        # Keep display-dependent imports inside the test, as for the other viewers.
        from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import MultiAgentEnv
        from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios.simple_crypto import (
            Scenario,
        )

        scenario = Scenario()
        env = MultiAgentEnv(
            scenario.make_world(),
            reset_callback=scenario.reset_world,
            reward_callback=scenario.reward,
            observation_callback=scenario.observation,
        )
        try:
            positions = ((-0.5, 0.5), (0.0, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5))
            for entity, position in zip(env.world.entities, positions):
                entity.state.p_pos = np.asarray(position)
            colors = [entity.color.copy() for entity in env.world.entities]
            key = env.world.agents[2].key.copy()
            self.assertEqual(env.world.agents[1].color.shape, (4,))
            frame = env.render(mode="rgb_array")
            self.assertEqual(frame.shape, (700, 700, 3))
            self.assertEqual(frame.dtype, np.uint8)
            # World y=-0.5 maps to row 525 after OpenGL's vertical flip.
            np.testing.assert_array_equal(frame[525, 175], (255, 0, 0))
            np.testing.assert_array_equal(frame[525, 525], (0, 255, 0))
            for entity, original in zip(env.world.entities, colors):
                np.testing.assert_array_equal(entity.color, original)
            np.testing.assert_array_equal(env.world.agents[2].key, key)
            output_dir = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
            if output_dir:
                path = Path(output_dir)
                path.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(path / "simple_crypto.png")
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
