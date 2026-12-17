from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, Sequence, Tuple
from unittest import mock

import yaml

from pymarlzooplus import search
from tests.helpers.paths import FIXTURE_ROOT
from tests.plotting import test_plots_utils as integration
from tests.plotting.test_plot_metrics import make_results, write_results


def write_fixture(
    root: Path,
    algorithms: Sequence[Tuple[str, str]] = integration.ALGORITHMS,
    environments: Sequence[str] = integration.ENVIRONMENTS,
    seeds: int = integration.SEARCH_SEEDS,
    status: str = "COMPLETED",
) -> None:
    """Prepare deterministic Sacred-format inputs for test-order checks, without training.

    Args:
        root (Path): Owned directory that receives one raw result folder per run.
        algorithms (Sequence[Tuple[str, str]]): Configuration names and display labels.
        environments (Sequence[str]): Environment IDs represented by the fixture.
        seeds (int): Run count per algorithm/environment combination.
        status (str): Recorded run status, varied to check incomplete-input rejection.

    Returns:
        None: Writes realistic metrics and metadata plus stale plot sentinels. Actual
            rendering and aggregation remain unmocked in the positive regression.
    """
    for algorithm_index, (algorithm, _) in enumerate(algorithms):
        for environment_index, environment in enumerate(environments):
            for seed in range(seeds):
                path = root / algorithm / environment / str(seed + 1)
                results = make_results(offset=seed + algorithm_index + environment_index)
                results["training_time_seconds"] = [float(10 + seed)]
                results["training_time_seconds_T"] = [300]
                write_results(path, results)
                config = {
                    "name": algorithm,
                    "env_args": {"key": environment},
                    "seed": seed,
                    "test_fixture": "synthetic",
                }
                (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
                (path / "run.json").write_text(json.dumps({"status": status}), encoding="utf-8")
                (path / "plots").mkdir()
                for filename in ("return_mean.png", "normalized_return_mean.png"):
                    (path / "plots" / filename).write_bytes(b"stale plot: never use as evidence")


def snapshot_files(root: Path) -> Dict[str, str]:
    """Hash the shared fixture to detect any test writing into another test's inputs.

    Args:
        root (Path): Directory containing the complete read-only fixture tree.

    Returns:
        Dict[str, str]: Relative filenames mapped to SHA-256 content hashes.
    """
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


class TestPlotIntegrationIsolation(unittest.TestCase):
    """Run the actual integration test methods against controlled input logs.

    Attributes:
        root (Path): Owned temporary directory for synthetic raw results only.
            Real simulator training remains covered by the separate integration job.
    """

    root: Path

    def setUp(self) -> None:
        """Own independent fixture data for each regression test.

        Returns:
            None: Registers automatic fixture cleanup, including on assertion failures.
        """
        directory = tempfile.TemporaryDirectory(prefix="plot-order-fixtures-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_benchmark_alone_and_both_suite_orders(self) -> None:
        """Require all real plotting assertions to pass independently of method order.

        Returns:
            None: Runs default order, reversed order, and benchmark alone; checks
                distinct output ownership and byte-for-byte unchanged shared inputs.
        """
        write_fixture(self.root)
        before = snapshot_files(self.root)
        names = unittest.defaultTestLoader.getTestCaseNames(integration.TestPlotUtilsIntegration)
        self.assertEqual(names[0], "test_benchmark_average_plot")
        scenarios = {
            "default": names,
            "reversed": list(reversed(names)),
            "benchmark_only": ["test_benchmark_average_plot"],
        }
        report = {"input_source": "deterministic Sacred-format fixtures", "scenarios": {}}
        with mock.patch.dict(os.environ, {"PYMARL_PLOT_INPUTS": str(self.root)}), mock.patch.object(
            integration,
            "generate_training_results",
            side_effect=AssertionError("Unexpected training"),
        ), mock.patch.object(
            integration,
            "preserve_plot_evidence",
            wraps=integration.preserve_plot_evidence,
        ) as archives:
            for label, methods in scenarios.items():
                with self.subTest(order=label):
                    output = io.StringIO()
                    suite = unittest.TestSuite(
                        integration.TestPlotUtilsIntegration(name) for name in methods
                    )
                    with redirect_stdout(output):
                        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
                    self.assertTrue(result.wasSuccessful(), output.getvalue())
                    self.assertEqual(result.testsRun, len(methods))
                    self.assertEqual(snapshot_files(self.root), before)
                    report["scenarios"][label] = {"methods": methods, "passed": result.testsRun}
            paths = [call.args[0] for call in archives.call_args_list]
            self.assertEqual(len(paths), 7)
            self.assertEqual(len(set(paths)), 7)
            self.assertTrue(all(not path.exists() for path in paths))
        artifacts = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
        if artifacts:
            destination = Path(artifacts) / "plot-integration"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "order-verification.json").write_text(
                json.dumps(report, indent=2) + "\n",
                encoding="utf-8",
            )

    def test_partial_or_failed_training_inputs_are_rejected(self) -> None:
        """Fail on missing tasks, algorithms, seeds and unfinished training runs.

        Returns:
            None: Ensures a partial benchmark cannot be accepted as complete coverage.
        """
        cases = {
            "task": {"environments": integration.ENVIRONMENTS[:1]},
            "algorithm": {"algorithms": integration.ALGORITHMS[:1]},
            "seed": {"seeds": 2},
            "failed": {"status": "FAILED"},
        }
        for label, overrides in cases.items():
            with self.subTest(missing=label):
                root = self.root / label
                write_fixture(root, **overrides)
                with self.assertRaises(AssertionError):
                    integration.validate_training_results(root)

    def test_training_phases_run_the_complete_grid_with_one_deadline(self) -> None:
        """Exercise both real search subprocesses with a lightweight training entry point.

        Returns:
            None: All twelve command lines preserve the original grid and seed values.
            Only the episode runner may execute multiple seeds concurrently, and time
            spent by the first phase counts against the second phase's deadline.
        """
        phase = integration.run_training_phase
        limits = {}
        deadlines = []

        def record_phase(config: Path, cpus: int, deadline: float) -> None:
            """Record the launcher arguments in place of expensive environment training.

            Args:
                config: Isolated phase configuration written by the plotting fixture.
                cpus: Number of experiments the scheduler may run concurrently.
                deadline: Absolute monotonic limit inherited by this phase.

            Returns:
                None: Real children publish one JSON record per task and seed.
            """
            limits[config.stem] = cpus
            deadlines.append(deadline)
            (config.parent / "main.py").write_text(
                "import sys\n"
                "from tests.helpers.search_launcher_child import main\n"
                "main(sys.argv[1:] + ['output=' + sys.argv[1].split('=', 1)[1]])\n",
                encoding="utf-8",
            )
            phase(config, cpus, deadline)

        with mock.patch.object(os, "cpu_count", return_value=4), mock.patch.object(
            integration,
            "run_training_phase",
            side_effect=record_phase,
        ):
            integration.generate_training_results(self.root)

        self.assertEqual(limits, {"qplex": 3, "maa2c": 1})
        self.assertEqual(len(deadlines), 2)
        self.assertEqual(deadlines[0], deadlines[1])
        settings = yaml.safe_load((FIXTURE_ROOT / "search.config.yaml").read_text(encoding="utf-8"))
        with redirect_stdout(io.StringIO()):
            grid = search._compute_combinations(settings, shuffle=False, seeds=3)
        # Check phase identifiers separately, then compare every training override,
        # including budgets and seeds, against the original unsplit grid.
        expected = Counter(
            tuple(sorted(arg for arg in combo if not arg.startswith("hypergroup=")))
            for combo in grid
        )
        observed = Counter()
        searches = set()
        for algorithm in limits:
            phase_ids = set()
            for path in (self.root / algorithm).glob("*.json"):
                args = json.loads(path.read_text(encoding="utf-8"))["arguments"]
                ids = [arg for arg in args if arg.startswith("search_id=")]
                self.assertEqual(len(ids), 1)
                phase_ids.update(ids)
                overrides = [
                    arg
                    for arg in args
                    if arg != "with"
                    and not arg.startswith(("hypergroup=", "output=", "search_id="))
                ]
                observed[tuple(sorted(overrides))] += 1
            self.assertEqual(len(phase_ids), 1)
            searches.update(phase_ids)
        self.assertEqual(len(searches), len(limits))
        self.assertEqual(sum(observed.values()), 12)
        self.assertEqual(observed, expected)

    def test_duplicate_seed_cannot_replace_a_missing_repetition(self) -> None:
        """Reject a complete-looking set of runs that repeated one of its seeds.

        Returns:
            None: Three directories with two distinct seeds fail before rendering.
        """
        write_fixture(self.root)
        task = self.root / "qplex" / "pistonball_v6"
        (task / "3" / "config.json").write_bytes((task / "1" / "config.json").read_bytes())
        with self.assertRaisesRegex(AssertionError, "Unexpected seeds"):
            integration.validate_training_results(self.root)

    def test_missing_new_plots_cannot_pass_on_stale_outputs(self) -> None:
        """Ensure each integration test fails if its plotting function creates nothing.

        Returns:
            None: Deliberate no-op calls must fail despite pre-existing input plots
                and, for the benchmark, valid new aggregate directories and JSON files.
        """
        write_fixture(self.root)
        cases = (
            ("test_single_algo_plot", "plot_single_experiment_results"),
            ("test_multiple_algos_plot", "plot_multiple_experiment_results"),
            ("test_benchmark_average_plot", "plot_average_per_algo_for_all_tasks_of_a_benchmark"),
        )
        for method, function in cases:
            with self.subTest(method=method), mock.patch.dict(
                os.environ,
                {"PYMARL_PLOT_INPUTS": str(self.root)},
            ), mock.patch.object(integration, function, return_value=None):
                output = io.StringIO()
                suite = unittest.TestSuite([integration.TestPlotUtilsIntegration(method)])
                with redirect_stdout(output):
                    result = unittest.TextTestRunner(stream=output).run(suite)
                self.assertEqual(result.testsRun, 1, output.getvalue())
                self.assertEqual(len(result.failures), 1, output.getvalue())
                self.assertFalse(result.errors, output.getvalue())
                self.assertIn("Expected plot was not created", result.failures[0][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
