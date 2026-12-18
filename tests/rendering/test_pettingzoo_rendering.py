from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from numpy import ndarray
from PIL import Image

from pymarlzooplus.envs.pettingzoo_wrapper import _PettingZooWrapper
from pymarlzooplus.utils.environments.env_utils import pettingzoo_make


def save_frame(name: str, image: ndarray) -> None:
    """Save an actual simulator frame when the CI artifact directory is configured.

    Args:
        name: Stable filename identifying the game and observation mode.
        image: RGB pixels with shape ``(height, width, 3)`` and dtype uint8.

    Returns:
        None: Writes a PNG for visual review; does nothing when artifacts are disabled.
    """
    directory = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(path / (name + ".png"))


class TestPettingZooRendering(unittest.TestCase):
    """Check real ROM palettes, visible rendering, and raw-image wrapper transitions.

    These integration tests require the complete environment dependencies, Atari
    ROMs, and an X display. Missing assets or disabled rendering are failures, never
    skips. Synthetic arithmetic contracts live in test_pettingzoo_pixels separately.
    """

    def test_actual_atari_player_palettes(self) -> None:
        """Confirm that real emulator frames contain the wrapper's exact player colors.

        Returns:
            None: Both players must be found in each game's alternating RGB frames.
        """
        palettes: Dict[str, Tuple[Tuple[int, int, int], ...]] = {
            "entombed_cooperative_v3": ((232, 232, 74), (197, 124, 238)),
            "space_invaders_v2": ((50, 132, 50), (162, 134, 56)),
        }
        observations_report = {}
        for key, colors in palettes.items():
            with self.subTest(environment=key):
                env = pettingzoo_make(key, {"render_mode": "rgb_array", "max_cycles": 256})
                self.assertIsNotNone(env)
                counts = {str(color): 0 for color in colors}
                try:
                    observations, _ = env.reset(seed=2024)
                    for step in range(128):
                        for frame in observations.values():
                            self.assertEqual(frame.dtype, np.uint8)
                            self.assertEqual(frame.shape[-1], 3)
                            for color in colors:
                                matches = np.all(frame == color, axis=-1)
                                counts[str(color)] += int(np.count_nonzero(matches))
                        if all(counts.values()):
                            save_frame(key + "-emulator", next(iter(observations.values())))
                            break
                        if not env.agents:
                            observations, _ = env.reset(seed=2024 + step)
                        else:
                            observations, _, _, _, _ = env.step(
                                {agent: 0 for agent in env.agents}
                            )
                    observations_report[key] = counts
                    for color in colors:
                        self.assertGreater(counts[str(color)], 0, (key, color, counts))
                finally:
                    env.close()
        directory = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if directory:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            (path / "atari-player-palettes.json").write_text(
                json.dumps(observations_report, indent=2),
                encoding="utf-8",
            )

    def test_real_image_wrappers_and_display(self) -> None:
        """Exercise real reset/step images, state conversion, rendering, and closure.

        Returns:
            None: Raw replay pixels and float32 centralized states retain their range,
                shape, and agent ordering for all image backends used for training.
        """
        cases = (
            ("pistonball_v6", False, "('n_pistons',4),"),
            ("cooperative_pong_v5", False, ""),
            ("entombed_cooperative_v3", False, ""),
            ("entombed_cooperative_v3", True, ""),
            ("space_invaders_v2", False, ""),
            ("space_invaders_v2", True, ""),
        )
        for key, partial, kwargs in cases:
            with self.subTest(environment=key, partial=partial):
                env = _PettingZooWrapper(
                    key=key,
                    time_limit=32,
                    seed=2024,
                    render_mode="rgb_array",
                    partial_observation=partial,
                    trainable_cnn=True,
                    centralized_image_encoding=False,
                    kwargs=kwargs,
                )
                try:
                    observations, state = env.reset()
                    for _ in range(3):
                        self.assertEqual(len(observations), env.n_agents)
                        for observation in observations:
                            self.assertEqual(observation.dtype, np.uint8)
                            self.assertEqual(observation.shape, (3, 224, 224))
                            self.assertGreater(int(observation.max()), 0)
                        self.assertEqual(state.dtype, np.float32)
                        np.testing.assert_array_equal(
                            state,
                            np.stack(observations).astype(np.float32),
                        )
                        frame = env.render_frame()
                        self.assertEqual(frame.dtype, np.uint8)
                        self.assertEqual(frame.shape[-1], 3)
                        self.assertGreater(float(frame.std()), 0)
                        save_frame(key + ("-partial" if partial else "-full"), frame)
                        # The public render method catches backend errors during normal
                        # training. Treat its disabled flag as a hard failure in this test.
                        before_render = np.stack(env.get_obs()).copy()
                        env.render()
                        self.assertTrue(env.render_capable, env.internal_print_info)
                        np.testing.assert_array_equal(env._frame_viewer.read_pixels(), frame)
                        np.testing.assert_array_equal(np.stack(env.get_obs()), before_render)
                        _, done, _ = env.step([0] * env.n_agents)
                        observations, state = env.get_obs(), env.get_state()
                        if done:
                            break
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
