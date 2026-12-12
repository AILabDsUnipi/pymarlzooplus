from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List


class TestParallelWorkers(unittest.TestCase):
    """Use isolated interpreters and actual spawned processes for worker failure regressions."""

    def run_group(self, group: str) -> List[Dict[str, object]]:
        """Run one bounded subprocess group and retain native failure/cleanup evidence.

        Args:
            group: Fault injection or successful rollout/optimizer test group.

        Returns:
            List[Dict[str, object]]: Verified per-scenario reports from the child interpreter.
            Missing results, nonzero exits, tracebacks, or leaked children fail this test.
        """
        with tempfile.TemporaryDirectory(prefix="pymarl-workers-") as temporary:
            root = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
            output = (Path(root) / "parallel-workers" / group if root else Path(temporary))
            output = output.resolve()
            output.mkdir(parents=True, exist_ok=True)
            process = subprocess.Popen(
                [sys.executable, "-m", "tests.parallel_worker_smoke", group, str(output)],
                cwd=str(Path(__file__).resolve().parents[1]),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=os.name == "posix",
            )
            try:
                stdout, stderr = process.communicate(timeout=420)
            except subprocess.TimeoutExpired:
                # The outer guard protects CI if the production timeout mechanism
                # regresses. On Ubuntu the process group contains only these tests.
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                stdout, stderr = process.communicate(timeout=15)
                self.fail("Worker regression exceeded outer deadline:\n" + stdout + stderr)
            (output / "stdout.log").write_text(stdout, encoding="utf-8")
            (output / "stderr.log").write_text(stderr, encoding="utf-8")
            self.assertEqual(process.returncode, 0, stdout + stderr)
            self.assertNotRegex(stderr, r"Exception ignored|Traceback|resource_tracker:.*leaked")
            report = json.loads((output / "verification.json").read_text())
            self.assertTrue(all(row["resources_closed"] for row in report))
            return report

    def test_worker_failures_and_bounded_cleanup(self) -> None:
        """Require contextual errors and cleanup for crashes, hangs, and incomplete I/O.

        Returns:
            None: Every injected failure must complete its cleanup within the test budget.
        """
        report = self.run_group("faults")
        expected = 21 if os.name == "posix" else 20
        self.assertEqual(len(report), expected)
        self.assertEqual(len({row["scenario"] for row in report}), expected)

    def test_successful_rollouts_and_real_learner_updates(self) -> None:
        """Preserve ordering, masks, returns, side effects, and real optimizer updates.

        Returns:
            None: QMIX, MAVEN, EOI, HAPPO, MAT, and CommFormer all update from
            actual spawned-worker rollouts and keep evaluation counters unchanged.
        """
        report = self.run_group("rollouts")
        self.assertEqual(
            {row["algorithm"] for row in report},
            {"qmix", "maven", "eoi", "happo", "mat_dec", "commformer"},
        )
        self.assertTrue(all(row["parameters_updated"] for row in report))
        self.assertTrue(all(row["returns"] == [2.0, 4.0] and row["t_env"] == 6 for row in report))


if __name__ == "__main__":
    unittest.main()
