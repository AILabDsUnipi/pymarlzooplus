from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml
from matplotlib import image as mpl_image

from pymarlzooplus import search
from pymarlzooplus.utils.plotting.plot_utils import (
    plot_average_per_algo_for_all_tasks_of_a_benchmark,
    plot_multiple_experiment_results,
    plot_single_experiment_results,
)
from tests.helpers.paths import FIXTURE_ROOT, REPO_ROOT

ALGORITHMS = (("qplex", "QPLEX"), ("maa2c", "MAA2C"))
ENVIRONMENTS = ("pistonball_v6", "cooperative_pong_v5")
SEARCH_SEEDS = 3
SEARCH_TIMEOUT_SECONDS = 3600


def preserve_plot_evidence(source: Path, label: str) -> None:
    """Archive owned test outputs before temporary-directory cleanup.

    Args:
        source (Path): Temporary directory owned by this invocation.
        label (str): Test method or fixture label identifying the evidence.

    Returns:
        None: Copies files only when PYMARL_COMPAT_ARTIFACTS is configured.
            Unique names retain evidence from repeated tests and different orders.
    """
    artifacts = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
    if artifacts:
        destination = Path(artifacts) / "plot-integration" / (label + "-" + source.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)


def generate_training_results(directory: Path) -> Path:
    """Run the real plotting grid in two phases sharing one deadline and results tree.

    QPLEX collects one episode per process, so independent seeds can run together.
    MAA2C already creates ten environment workers per run. Serialize its searches
    to bound memory while retaining the same algorithms, budgets, tasks and seeds.

    Args:
        directory (Path): Empty, caller-owned directory for search scripts and results.

    Returns:
        Path: Sacred root containing the original two algorithms, two environments,
            three seeds and unchanged training budgets from tests/fixtures/search.config.yaml.

    Raises:
        RuntimeError: Search exits unsuccessfully; its log is retained in CI artifacts.
        subprocess.TimeoutExpired: Training exceeds one hour. Its owned process tree is
            terminated before the caller cleans up the temporary directory.
    """
    # search.py locates main.py beside itself. This launcher calls the real entry
    # point while get_caller_path() places results in our temporary directory.
    shutil.copy2(REPO_ROOT / "pymarlzooplus" / "search.py", directory / "search.py")
    (directory / "main.py").write_text(
        "import sys\n\nfrom pymarlzooplus.main import pymarlzooplus\n\n"
        "if __name__ == '__main__':\n    pymarlzooplus(sys.argv[:])\n",
        encoding="utf-8",
    )
    settings = yaml.safe_load((FIXTURE_ROOT / "search.config.yaml").read_text(encoding="utf-8"))
    algorithms = settings["grid-search"]["--config"]
    assert algorithms == [name for name, _ in ALGORITHMS], algorithms
    deadline = time.monotonic() + SEARCH_TIMEOUT_SECONDS
    for algorithm in algorithms:
        settings["grid-search"]["--config"] = [algorithm]
        config = directory / (algorithm + ".yaml")
        config.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        cpus = min(SEARCH_SEEDS, os.cpu_count() or 1) if algorithm == "qplex" else 1
        run_training_phase(config, cpus, deadline)
    return directory / "results" / "sacred"


def run_training_phase(config: Path, cpus: int, deadline: float) -> None:
    """Execute one algorithm's complete search through the production launcher.

    Args:
        config: Single-algorithm YAML beside the isolated search and training scripts.
        cpus: Maximum concurrent training processes, independent of environment workers.
        deadline: Shared monotonic deadline for both algorithms, in seconds.

    Returns:
        None: Write this phase's log and leave the raw Sacred results for validation.

    Raises:
        RuntimeError: One or more experiments failed.
        subprocess.TimeoutExpired: The shared deadline expired before or during this phase.
    """
    directory = config.parent
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO_ROOT), environment.get("PYTHONPATH", "")))
    )
    command = [
        sys.executable,
        str(directory / "search.py"),
        "run",
        "--config",
        str(config),
        "--yes",
        "--no-plot",
        "--no-shuffle",
        "--seeds",
        str(SEARCH_SEEDS),
        "locally",
        "--cpus",
        str(cpus),
    ]
    # Each test creates its own aggregates; search must not generate prerequisites.
    if time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(command, SEARCH_TIMEOUT_SECONDS)
    log_path = config.with_suffix(".log")
    with log_path.open("w", encoding="utf-8") as log:
        if os.name == "nt":
            # A job owns the launcher, the venv redirector and all nested workers.
            with closing(
                search._Experiment(command, cwd=str(directory), env=environment, stdout=log)
            ) as job:
                returncode = job.poll()
                while returncode is None:
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, SEARCH_TIMEOUT_SECONDS)
                    time.sleep(0.1)
                    returncode = job.poll()
        else:
            with subprocess.Popen(
                command,
                cwd=str(directory),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as process:
                try:
                    returncode = process.wait(timeout=max(0.0, deadline - time.monotonic()))
                except BaseException:
                    if process.poll() is None:
                        # The launcher owns separate sessions for training children.
                        # Interrupt it so its finally block also stops those sessions.
                        os.killpg(process.pid, signal.SIGINT)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=10)
                    raise
    if returncode != 0:
        raise RuntimeError(
            "search.py failed with exit code {}:\n{}".format(
                returncode,
                log_path.read_text(encoding="utf-8")[-12000:],
            )
        )


def validate_training_results(root: Path) -> Dict[Tuple[str, str], List[Path]]:
    """Require every intended completed run instead of accepting a partial benchmark.

    Args:
        root (Path): Fresh Sacred root, or an explicit PYMARL_PLOT_INPUTS directory.
            Existing plot files are never used as prerequisites.

    Returns:
        Dict[Tuple[str, str], List[Path]]: Ordered runs keyed by algorithm and task.
            The caller treats these shared inputs as read-only.

    Raises:
        AssertionError: A task/algorithm/run is missing, unfinished, mislabeled,
            or lacks the raw info.json required by single-run plotting.
    """
    runs: Dict[Tuple[str, str], List[Path]] = {}
    for algorithm, _ in ALGORITHMS:
        for environment in ENVIRONMENTS:
            parent = root / algorithm / environment
            assert parent.is_dir(), "Missing algorithm/environment results: {}".format(parent)
            paths = sorted(
                (path for path in parent.iterdir() if path.is_dir() and path.name.isdigit()),
                key=lambda path: int(path.name),
            )
            assert len(paths) == SEARCH_SEEDS, "Expected {} completed runs in {}, found {}".format(
                SEARCH_SEEDS,
                parent,
                len(paths),
            )
            seeds = []
            for path in paths:
                for filename in ("config.json", "run.json", "info.json"):
                    assert (path / filename).is_file(), "Missing {} in {}".format(filename, path)
                record = json.loads((path / "run.json").read_text(encoding="utf-8"))
                config = json.loads((path / "config.json").read_text(encoding="utf-8"))
                assert record["status"] == "COMPLETED", "Unfinished run: {}".format(path)
                assert config["name"] == algorithm, "Wrong algorithm in {}".format(path)
                assert config["env_args"]["key"] == environment, "Wrong task in {}".format(path)
                seeds.append(config["seed"])
            assert sorted(seeds) == list(range(SEARCH_SEEDS)), (
                "Unexpected seeds in {}: {}".format(parent, seeds)
            )
            runs[algorithm, environment] = paths
    return runs


class TestPlotUtilsIntegration(unittest.TestCase):
    """Plot shared training inputs into independently owned output directories.

    Attributes:
        source_root (Path): Read-only Sacred tree created once in setUpClass, or an
            explicitly supplied existing tree. Automatic training uses real environments.
        runs (Dict[Tuple[str, str], List[Path]]): Validated runs for all four combinations.
        output_root (Path): Fresh per-test output directory, archived and cleaned up.
    """

    source_root: Path
    runs: Dict[Tuple[str, str], List[Path]]
    output_root: Path

    @classmethod
    def setUpClass(cls) -> None:
        """Prepare training once without generating cross-test plotting inputs.

        Returns:
            None: Validates all expected runs; class cleanup also handles setup failures.
        """
        supplied = os.environ.get("PYMARL_PLOT_INPUTS")
        if supplied:
            cls.source_root = Path(supplied).resolve()
        else:
            directory = tempfile.TemporaryDirectory(prefix="pymarl-plot-inputs-")
            cls.addClassCleanup(directory.cleanup)
            cls.addClassCleanup(preserve_plot_evidence, Path(directory.name), "training")
            cls.source_root = generate_training_results(Path(directory.name))
        cls.runs = validate_training_results(cls.source_root)

    def setUp(self) -> None:
        """Own fresh outputs even when this test runs repeatedly or alone.

        Returns:
            None: Registers evidence capture before temporary-directory removal.
        """
        directory = tempfile.TemporaryDirectory(prefix="pymarl-plot-output-")
        self.addCleanup(directory.cleanup)
        self.output_root = Path(directory.name)
        self.addCleanup(preserve_plot_evidence, self.output_root, self._testMethodName)

    def assert_png(self, path: Path) -> None:
        """Require the expected nonempty, nonblank PNG rather than any directory entry.

        Args:
            path (Path): Exact plot filename produced by the operation under test.

        Returns:
            None: Decodes the image and checks its dimensions and visible RGB content.
        """
        self.assertTrue(path.is_file(), "Expected plot was not created: {}".format(path))
        self.assertGreater(path.stat().st_size, 8)
        pixels = mpl_image.imread(path)
        self.assertEqual(pixels.ndim, 3)
        self.assertGreater(min(pixels.shape[:2]), 1)
        self.assertGreater(float(np.ptp(pixels[..., :3])), 0)

    def prepare_aggregates(self, destination: Path) -> List[str]:
        """Generate this test's benchmark prerequisites from all validated raw runs.

        Args:
            destination (Path): Fresh output parent owned by the current test only.

        Returns:
            List[str]: One JSON aggregate per task, each containing both algorithms and
                all three repetitions. Plot files and CSV columns are also checked.
        """
        aggregates = []
        labels = [label for _, label in ALGORITHMS]
        for environment in ENVIRONMENTS:
            output = destination / environment
            plot_multiple_experiment_results(
                paths_to_results=[
                    self.source_root / algorithm / environment for algorithm, _ in ALGORITHMS
                ],
                algo_names=labels,
                env_name=environment,
                path_to_save=str(output),
                plot_train=False,
                plot_legend_bool=True,
            )
            for metric in ("return_mean", "normalized_return_mean"):
                self.assert_png(output / (metric + "_env=" + environment + ".png"))
            with (output / ("best_rewards_env=" + environment + ".csv")).open(
                newline="",
                encoding="utf-8",
            ) as file:
                rows = csv.DictReader(file)
                self.assertEqual(rows.fieldnames[1:], labels)
                metrics = {row[rows.fieldnames[0]] for row in rows}
                self.assertIn("test_overall_mean_max_reward", metrics)
                self.assertIn("training_time_num_runs", metrics)
                self.assertFalse(any(name.startswith("train_") for name in metrics))
            path = output / ("all_results_env=" + environment + ".json")
            self.assertTrue(path.is_file(), "Missing generated aggregate: {}".format(path))
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 1)
            self.assertEqual(data["env_name"], environment)
            self.assertEqual(data["algo_names"], labels)
            self.assertEqual(len(data["all_results_list"]), len(ALGORITHMS))
            for results in data["all_results_list"]:
                # Fields 11 and 13 retain per-run training/evaluation histories.
                self.assertEqual(len(results[11]), SEARCH_SEEDS)
                self.assertEqual(len(results[13]), SEARCH_SEEDS)
                for mean in (results[0], results[5]):
                    self.assertGreater(len(mean), 0)
                    self.assertTrue(np.isfinite(mean).all())
            aggregates.append(str(path))
        return aggregates

    def test_single_algo_plot(self) -> None:
        """Render copied raw data so automatic training plots cannot pass assertions.

        Returns:
            None: Checks both return plots without modifying the shared run.
        """
        source = self.runs["maa2c", "pistonball_v6"][0]
        shutil.copy2(source / "info.json", self.output_root / "info.json")
        plot_single_experiment_results(str(self.output_root), "maa2c", "pistonball_v6")
        for filename in ("return_mean.png", "normalized_return_mean.png"):
            self.assert_png(self.output_root / "plots" / filename)

    def test_multiple_algos_plot(self) -> None:
        """Aggregate both algorithms for both environments using this test's outputs.

        Returns:
            None: Checks plots, CSV columns, JSON contents and all input repetitions.
        """
        aggregates = self.prepare_aggregates(self.output_root / "aggregates")
        self.assertEqual(len(aggregates), len(ENVIRONMENTS))

    def test_benchmark_average_plot(self) -> None:
        """Build benchmark inputs directly, independent of all other test methods.

        Returns:
            None: Requires a new benchmark PNG in a directory separate from its inputs.
        """
        aggregates = self.prepare_aggregates(self.output_root / "inputs")
        output = self.output_root / "benchmark"
        plot_average_per_algo_for_all_tasks_of_a_benchmark(
            paths_to_json_results=aggregates,
            plot_title="PettingZoo",
            path_to_save=str(output),
            plot_legend_bool=True,
        )
        self.assert_png(output / "benchmark=PettingZoo.png")


if __name__ == "__main__":
    unittest.main(verbosity=2)
