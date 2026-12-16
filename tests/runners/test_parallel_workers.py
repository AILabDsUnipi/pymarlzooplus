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
            group: Fault injection, successful rollout/optimizer, or thread-validation group.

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
                [sys.executable, "-m", "tests.helpers.parallel_worker_smoke", group, str(output)],
                cwd=str(Path(__file__).resolve().parents[2]),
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
        scenarios = {row["scenario"] for row in report}
        self.assertEqual(len(report), 21)
        self.assertEqual(len(scenarios), 21)
        self.assertIn("partial_reply", scenarios)

    def test_successful_rollouts_and_real_learner_updates(self) -> None:
        """Preserve ordering, masks, returns, side effects, and real optimizer updates.

        Returns:
            None: QMIX, MAVEN, EOI, HAPPO, MAT, and CommFormer all update from
            actual spawned-worker rollouts and keep evaluation counters unchanged.
            Worker initialization and rollout limits remain independent of the parent.
        """
        report = self.run_group("rollouts")
        self.assertEqual(
            {row["algorithm"] for row in report},
            {"qmix", "maven", "eoi", "happo", "mat_dec", "commformer"},
        )
        self.assertTrue(all(row["parameters_updated"] for row in report))
        self.assertTrue(all(row["returns"] == [2.0, 4.0] and row["t_env"] == 6 for row in report))
        self.assertTrue(all(row["parent_torch_num_threads"] == 3 for row in report))
        self.assertEqual({row["worker_torch_num_threads"] for row in report}, {1, 2})

    def test_invalid_or_missing_settings_fail_before_spawning(self) -> None:
        """Reject invalid counts and incomplete configuration before any child exists.

        Returns:
            None: Nine invalid counts and four missing required fields fail with a
            parameter-specific error, preserving parent threads and repeatable cleanup.
        """
        report = self.run_group("threads")
        self.assertEqual(len(report), 13)
        self.assertEqual(sum(row["error"] == "ValueError" for row in report), 9)
        self.assertEqual(
            {row["missing"] for row in report if row["error"] == "AttributeError"},
            {
                "worker_startup_timeout",
                "worker_response_timeout",
                "worker_shutdown_timeout",
                "worker_torch_num_threads",
            },
        )


if __name__ == "__main__":
    unittest.main()
