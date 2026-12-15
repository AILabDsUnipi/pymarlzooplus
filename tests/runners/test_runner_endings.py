from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import unittest
from pathlib import Path


class TestRunnerEndings(unittest.TestCase):
    """Bound actual subprocess rollouts and keep numerical/cleanup evidence in CI."""

    def test_wrappers_runners_replay_and_qmix_targets(self) -> None:
        """Require correct targets and parameter updates from real collected transitions.

        Returns:
            None: Validates both runners, actual OS worker processes, replayed final
            observations and masks, numerical QMIX targets, and explicit cleanup.
            CI retains stdout/stderr and the complete scenario report.
        """
        process = subprocess.Popen(
            [sys.executable, "-m", "tests.helpers.runner_ending_smoke"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=os.name == "posix",
        )
        try:
            stdout, stderr = process.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            # A broken worker protocol must fail the regression instead of hanging
            # the CI job. The process group contains only this test and its workers.
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            stdout, stderr = process.communicate(timeout=15)
            self.fail("Runner ending regression timed out:\n" + stdout + stderr)
        artifact_root = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if artifact_root:
            output = Path(artifact_root) / "episode-endings"
            output.mkdir(parents=True, exist_ok=True)
            (output / "runners.stdout.log").write_text(stdout, encoding="utf-8")
            (output / "runners.stderr.log").write_text(stderr, encoding="utf-8")
        self.assertEqual(process.returncode, 0, stdout + stderr)
        report = json.loads(stdout.strip().splitlines()[-1])
        self.assertEqual(len(report), 8)
        self.assertEqual({row["runner"] for row in report}, {"episode", "parallel"})
        self.assertTrue(
            all(row["parameters_updated"] and row["resources_closed"] for row in report)
        )
        if artifact_root:
            (output / "runners.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
