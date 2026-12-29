from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np

from pymarlzooplus.envs import REGISTRY


class TestRealEnvironmentEndings(unittest.TestCase):
    """Check real bundled simulators and Atari ROMs with complete installed dependencies."""

    def test_overcooked_headless_uses_only_the_gym_adapter(self) -> None:
        """Collect a real episode without importing optional display or agent adapters.

        Returns:
            None. A clean process can build and step the Gym task with the
            rendering and PettingZoo packages unavailable.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "for name in ('cv2', 'pygame', 'IPython', 'ipywidgets', 'pettingzoo'):\n"
                "    sys.modules[name] = None\n"
                "from pymarlzooplus.envs import REGISTRY\n"
                "env = REGISTRY['overcooked'](key='cramped_room', time_limit=2, render=False)\n"
                "try:\n"
                "    env.reset()\n"
                "    assert not env.step([4, 4])[1]\n"
                "    assert env.step([4, 4])[1]\n"
                "finally:\n"
                "    env.close()\n",
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_collection_limits_and_native_terminal_precedence(self) -> None:
        """Exercise real budgets, task completion, and the task-defined Overcooked horizon.

        Returns:
            None: Real wrappers retain usable final observations and distinguish
            native task endpoints from external interaction/inactivity budgets.
        """
        cases = (
            ("boxpushing", "BoxPushing-6x6-2a-v0", {"random_init": False}),
            ("capturetarget", "CaptureTarget-6x6-1t-2a-v0", {}),
            ("gymma", "lbforaging:Foraging-2s-12x12-2p-2f-coop-v2", {}),
            ("gymma", "rware:rware-tiny-2ag-hard-v1", {}),
            ("pressureplate", "pressureplate-linear-4p-v0", {}),
        )
        report: List[Dict[str, object]] = []
        for kind, key, kwargs in cases:
            with self.subTest(environment=key):
                environment = REGISTRY[kind](key=key, seed=7, time_limit=1, render=False, **kwargs)
                try:
                    environment.reset()
                    raw = environment.original_env.unwrapped
                    if kind == "capturetarget":
                        raw.agent_positions = np.asarray([[0, 0], [0, 1]])
                        raw.target_positions = np.asarray([[5, 5]])
                    elif "lbforaging" in key:
                        raw._max_episode_steps = 1
                    elif "rware" in key:
                        raw.max_steps = 1
                    _, done, info = environment.step([0] * environment.n_agents)
                    self.assertTrue(done)
                    self.assertEqual(info, {"episode_limit": True})
                    final = np.asarray(environment.get_obs())
                    self.assertEqual(final.shape[0], environment.n_agents)
                    self.assertTrue(np.isfinite(final).all())
                    report.append(
                        {
                            "environment": key,
                            "episode_limit": True,
                            "observation_shape": list(final.shape),
                        }
                    )
                    # Force only the task-completion predicate/state, retaining real
                    # stepping and flag production on the same budget boundary.
                    if kind in ("boxpushing", "capturetarget") or "lbforaging" in key:
                        environment.reset()
                        if kind == "boxpushing":
                            raw.boxes[0].ycoord = raw.ylen - 0.5
                            _, done, info = environment.step([0, 0])
                        elif kind == "capturetarget":
                            with mock.patch.object(raw, "target_captured", return_value=True):
                                _, done, info = environment.step([0, 0])
                        else:
                            raw.field.fill(0)
                            _, done, info = environment.step([0] * environment.n_agents)
                        self.assertTrue(done)
                        self.assertEqual(info, {"episode_limit": False})
                    if "rware" in key:
                        environment.reset()
                        raw.max_steps = None
                        raw.max_inactivity_steps = 1
                        environment.timelimit_env._max_episode_steps = 10
                        _, done, info = environment.step([0] * environment.n_agents)
                        self.assertTrue(done)
                        self.assertEqual(info, {"episode_limit": True})
                finally:
                    environment.close()
        # A native finite-horizon task remains terminal. Do not infer truncation
        # merely because its terminal event happens at the same numeric step cap.
        overcooked = REGISTRY["overcooked"](key="cramped_room", time_limit=2, render=False)
        try:
            overcooked.reset()
            _, done, info = overcooked.step([4, 4])
            self.assertFalse(done)
            _, done, info = overcooked.step([4, 4])
            self.assertTrue(done)
            self.assertEqual(info, {"episode_limit": False})
            self.assertTrue(np.isfinite(np.asarray(overcooked.get_obs())).all())
            report.append({"environment": "overcooked/cramped_room", "episode_limit": False})
        finally:
            overcooked.close()
        artifact_root = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if artifact_root:
            output = Path(artifact_root) / "episode-endings"
            output.mkdir(parents=True, exist_ok=True)
            (output / "simulators.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def test_real_atari_truncations_retain_final_raw_image_inputs(self) -> None:
        """Exercise the actual ROM and image encoder path at the last collection step.

        Returns:
            None: Full/partial raw image policies receive finite, nonempty final
            images in their ordinary shape, together with a bootstrap-preserving flag.
        """
        for key, budget in (("entombed_cooperative_v3", 8), ("space_invaders_v2", 4)):
            for partial in (False, True):
                with self.subTest(game=key, partial=partial):
                    environment = REGISTRY["pettingzoo"](
                        key=key,
                        time_limit=budget,
                        seed=7,
                        partial_observation=partial,
                        trainable_cnn=True,
                        image_encoder_use_cuda=False,
                        centralized_image_encoding=False,
                    )
                    try:
                        initial, _ = environment.reset()
                        shape = np.asarray(initial).shape
                        for _ in range(environment.episode_limit):
                            _, done, info = environment.step([0, 0])
                            if done:
                                break
                        self.assertTrue(done)
                        self.assertEqual(info, {"episode_limit": True})
                        final = np.asarray(environment.get_obs())
                        self.assertEqual(final.shape, shape)
                        self.assertTrue(np.isfinite(final).all())
                        self.assertGreater(float(np.ptp(final)), 0.0)
                    finally:
                        environment.close()


if __name__ == "__main__":
    unittest.main()
