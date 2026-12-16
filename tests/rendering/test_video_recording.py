from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.utils.recording import record_videos
from tests.runners.test_runners import runner_case


class TestVideoRecording(unittest.TestCase):
    """Check actual MP4 files and cleanup with the FFmpeg tools installed in CI."""

    def test_camera_modes_and_multiple_views(self) -> None:
        """Exercise Gymnasium and legacy cameras without changing the displayed mode.

        Returns:
            None. Check RGB selection, mode restoration after errors and view ordering.
        """
        frame = np.ones((8, 12, 3), dtype=np.uint8)
        native = SimpleNamespace(render_mode="human")
        env = MultiAgentEnv()
        env.original_env = SimpleNamespace(unwrapped=native)

        def modern_render() -> np.ndarray:
            """Read the camera mode used by RWARE and LBF.

            Returns:
                The camera's RGB view during capture.
            """
            self.assertEqual(native.render_mode, "rgb_array")
            return frame

        def legacy_render(mode: str = "human") -> list:
            """Expose two agent views through the legacy mode argument.

            Args:
                mode: Native display or array output mode.

            Returns:
                Two RGB arrays with distinct pixel values.
            """
            self.assertEqual(mode, "rgb_array")
            return [frame, frame * 2]

        native.render = modern_render
        self.assertIs(env.render_frame(), frame)
        self.assertEqual(native.render_mode, "human")
        native.render = mock.Mock(side_effect=RuntimeError("display unavailable"))
        with self.assertRaisesRegex(RuntimeError, "display unavailable"):
            env.render_frame()
        self.assertEqual(native.render_mode, "human")
        native.render = legacy_render
        np.testing.assert_array_equal(
            env.render_frame(), np.concatenate([frame, frame * 2], axis=1)
        )

    def test_parallel_streams_are_independent(self) -> None:
        """Decode real recordings from two workers with different episode lengths.

        Returns:
            None. Check frame order, colors, padding, duration, silence and playback rate.
        """
        with tempfile.TemporaryDirectory() as directory:
            with runner_case("qmix", parallel=True) as (_, runner):
                with record_videos(directory, 3, 12) as video:
                    runner.run(test_mode=True, video=video)
            paths = sorted((Path(directory) / "videos").iterdir())
            self.assertEqual([p.name for p in paths], ["episode_000003.mp4", "episode_000004.mp4"])
            for index, path in enumerate(paths):
                streams = json.loads(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_streams",
                            "-of",
                            "json",
                            str(path),
                        ]
                    )
                )["streams"]
                self.assertEqual(len(streams), 1)
                self.assertEqual(streams[0]["codec_type"], "video")
                self.assertEqual(streams[0]["avg_frame_rate"], "12/1")
                self.assertEqual((streams[0]["height"], streams[0]["width"]), (18, 26))
                pixels = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-pix_fmt",
                        "rgb24",
                        "-f",
                        "rawvideo",
                        "pipe:1",
                    ]
                )
                frames = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, 18, 26, 3)
                expected = 3 if index == 0 else 5
                self.assertEqual(len(frames), expected)
                for step, frame in enumerate(frames):
                    np.testing.assert_allclose(
                        frame[8, 12].astype(int), [30 + index * 120, step * 50, 20], atol=6
                    )

    def test_invalid_frames_and_failed_collection_leave_no_files(self) -> None:
        """Abort open encoders on an unsupported frame, resize or simulator error.

        Returns:
            None. The original error is reported and no partial file is published.
        """
        with tempfile.TemporaryDirectory() as directory:
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            with self.assertRaisesRegex(RuntimeError, "uint8 RGB"):
                with record_videos(directory, 1, 30) as video:
                    video(0, rgb.astype(np.float32))
            with self.assertRaisesRegex(RuntimeError, "size changed"):
                with record_videos(directory, 1, 30) as video:
                    video(0, rgb)
                    video(0, rgb[:8])
            with self.assertRaisesRegex(ValueError, "rollout failed"):
                with record_videos(directory, 1, 30) as video:
                    video(0, rgb)
                    video(1, rgb)
                    raise ValueError("rollout failed")
            self.assertFalse(list((Path(directory) / "videos").iterdir()))

    def test_unavailable_encoder_is_explicit(self) -> None:
        """Fail on a missing optional executable before collecting an episode.

        Returns:
            None. No folder is created and the error identifies the required program.
        """
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch("pymarlzooplus.utils.recording.shutil.which", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg"):
                with record_videos(directory, 1, 30):
                    self.fail("An unavailable encoder must not start a rollout")
            self.assertFalse(list(Path(directory).iterdir()))


if __name__ == "__main__":
    unittest.main()
