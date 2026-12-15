from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Sequence, TextIO, Tuple
from unittest import mock

import click
import yaml
from click import utils as click_utils
from click.testing import CliRunner, Result

from pymarlzooplus import search
from tests.helpers.paths import TEST_ROOT


class TestSearchLauncher(unittest.TestCase):
    """Run actual CLI subprocesses without requiring simulators or pretrained models.

    Attributes:
        root: Owned temporary directory whose name contains spaces.
        child: Training stand-in copied to a script path containing spaces.
        output: Directory where real children record argv, statuses and lifetimes.
        config: YAML file consumed by the production Click entry point.
    """

    def setUp(self) -> None:
        """Prepare isolated configuration and child-script paths for each test.

        Returns:
            None: Registers temporary-directory cleanup and the training-entry replacement.
        """
        temporary = tempfile.TemporaryDirectory(prefix="search launcher ")
        self.addCleanup(temporary.cleanup)
        self.root: Path = Path(temporary.name)
        self.child: Path = self.root / "training child.py"
        shutil.copyfile(TEST_ROOT / "helpers" / "search_launcher_child.py", self.child)
        self.output: Path = self.root / "experiment results"
        self.config: Path = self.root / "search config.yaml"
        patcher = mock.patch.object(search, "MAIN_PY_PATH", str(self.child))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write_config()

    def write_config(self, **grid: Any) -> Dict[str, Any]:
        """Write a small grid with real CLI flags and a deliberately awkward string value.

        Args:
            **grid: Overrides for grid-search values, including scalar or list parameters.

        Returns:
            Dict[str, Any]: The serialized search mapping for optional plotting changes.
        """
        settings = {
            "grid-search": {
                "--config": ["qmix", "vdn"],
                "output": str(self.output),
                "label": 'agent "A" & B; $(literal) / path with spaces',
                **grid,
            },
            "grid-search-groups": {
                "environment": [{"--env-config": "gymma"}, {"env_args.key": "fixture"}],
            },
        }
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        return settings

    def invoke(self, arguments: Sequence[str], seeds: int = 2, plot: bool = False) -> Result:
        """Invoke the real Click tree with deterministic grid ordering.

        Args:
            arguments: Subcommand and any command-specific options.
            seeds: Requested seed count for each parameter setting.
            plot: Enable optional plotting in this invocation.

        Returns:
            Result: Click output, exit status and any exception raised by the command.
        """
        return CliRunner().invoke(
            search.cli,
            [
                "run",
                "--config",
                str(self.config),
                "--no-shuffle",
                "--yes",
                "--seeds",
                str(seeds),
                "--plot" if plot else "--no-plot",
                *arguments,
            ],
        )

    def records(self) -> List[Dict[str, Any]]:
        """Read records written by the actual child processes.

        Returns:
            List[Dict[str, Any]]: Complete per-experiment JSON records in filename order.
        """
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.output.glob("*.json"))
        ]

    def child_command(self, name: str, *overrides: str) -> List[str]:
        """Prepare one executable argument vector for scheduler lifecycle checks.

        Args:
            name: Unique hypergroup used to identify this child record.
            *overrides: Additional fixture options such as delay, exit_code or hang.

        Returns:
            List[str]: Production argv with an explicit interpreter and an intact output path.
        """
        return search._build_command(
            ["output=" + str(self.output), "hypergroup=" + name, *overrides]
        )

    def test_single_selects_first_and_last_combinations(self) -> None:
        """Select a combination from the context's list, preserving options and seed ordering.

        Returns:
            None: Only the two requested experiments execute; spaces, quotes and shell
                metacharacters survive literally, using the current interpreter without PATH.
        """
        with mock.patch.dict(os.environ, {"PATH": ""}):
            for index in (0, 3):
                result = self.invoke(["single", str(index)])
                self.assertEqual(result.exit_code, 0, result.output)
        records = self.records()
        self.assertEqual(len(records), 2)
        for record, algorithm, seed in zip(records, ("qmix", "vdn"), (0, 1)):
            arguments = record["arguments"]
            self.assertEqual(arguments[:3], ["--config=" + algorithm, "--env-config=gymma", "with"])
            self.assertIn("seed=" + str(seed), arguments)
            self.assertIn('label=agent "A" & B; $(literal) / path with spaces', arguments)
            self.assertIn("output=" + str(self.output), arguments)
            self.assertEqual(
                os.path.realpath(record["executable"]),
                os.path.realpath(sys.executable),
            )

    def test_local_search_runs_all_combinations_with_bounded_parallelism(self) -> None:
        """Observe real child overlap while enforcing the configured concurrent-job limit.

        Returns:
            None: Four combinations execute exactly once; two overlap, none exceed the cap,
                and all children finish before locally returns success.
        """
        self.write_config(delay=1)
        result = self.invoke(["locally", "--cpus", "2"])
        self.assertEqual(result.exit_code, 0, result.output)
        records = self.records()
        self.assertEqual(len(records), 4)
        events = sorted(
            event
            for record in records
            for event in ((record["started"], 1), (record["ended"], -1))
        )
        active = maximum = 0
        for _, change in events:
            active += change
            maximum = max(maximum, active)
        self.assertEqual(active, 0)
        self.assertEqual(maximum, 2)
        self.assertIn("Experiment exit codes: [0, 0, 0, 0]", result.output)

    def test_local_failures_are_reported_before_plotting(self) -> None:
        """Finish the selected grid and report failed indices without plotting incomplete data.

        Returns:
            None: The CLI exits unsuccessfully, retains each child status and omits plotting.
        """
        settings = self.write_config(**{"--config": "qmix", "exit_code": [0, 7]})
        settings["plotting"] = {"env_name": "fixture"}
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        plots = ModuleType("pymarlzooplus.utils.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock()
        with mock.patch.dict(sys.modules, {plots.__name__: plots}):
            result = self.invoke(["locally", "--cpus", "2"], seeds=1, plot=True)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Failed combinations: 1 (exit 7)", result.output)
        self.assertEqual(len(self.records()), 2)
        plots.plot_multiple_experiment_results.assert_not_called()

    def test_single_failure_returns_nonzero_with_child_status(self) -> None:
        """Expose a failed single experiment to callers and CI.

        Returns:
            None: The reported status belongs to the selected child rather than Click success.
        """
        self.write_config(exit_code=9)
        result = self.invoke(["single", "0"])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Combination 0 failed with exit status 9", result.output)
        self.assertEqual(len(self.records()), 1)

    def test_stdin_configuration_remains_open_during_execution(self) -> None:
        """Read search YAML from stdin without taking ownership of the caller's input.

        Returns:
            None: The selected real child runs after YAML loading while stdin remains open.
        """
        real_work = search.work

        def check_stdin(command: Sequence[str]) -> int:
            """Check input ownership before starting the selected experiment.

            Args:
                command: The original training argument vector prepared by the launcher.

            Returns:
                int: The real subprocess exit status after confirming stdin is open.
            """
            self.assertFalse(sys.stdin.closed)
            return real_work(command)

        with mock.patch.object(search, "work", side_effect=check_stdin):
            result = CliRunner().invoke(
                search.cli,
                ["run", "--config", "-", "--no-shuffle", "--seeds", "1", "single", "0"],
                input=self.config.read_text(encoding="utf-8"),
            )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(self.records()), 1)

    def test_scheduler_preserves_input_order_when_completion_order_differs(self) -> None:
        """Associate exit statuses with search indices rather than completion order.

        Returns:
            None: A slow failing child remains result zero even when result one finishes first.
        """
        statuses = search._run_commands(
            [
                self.child_command("slow", "delay=1", "exit_code=7"),
                self.child_command("fast", "delay=0", "exit_code=0"),
            ],
            cpus=2,
        )
        self.assertEqual(statuses, [7, 0])
        records = self.records()
        self.assertLess(records[0]["ended"], records[1]["ended"])

    def test_single_core_and_unknown_cpu_count_choose_one_process(self) -> None:
        """Keep the default valid even when there is no CPU left to reserve.

        Returns:
            None: Both operating-system boundary values run real searches successfully.
        """
        for count in (1, None):
            with self.subTest(cpu_count=count), mock.patch.object(
                search.os,
                "cpu_count",
                return_value=count,
            ):
                self.assertEqual(search._default_cpus(), 1)
                result = self.invoke(["locally"], seeds=1)
                self.assertEqual(result.exit_code, 0, result.output)

    def test_invalid_cli_values_never_launch_children(self) -> None:
        """Reject nonpositive counts and out-of-range indices before creating any processes.

        Returns:
            None: Click identifies invalid arguments, no search work is submitted, and
                opened YAML streams close before the rejected invocation returns.
        """
        cases = [
            (["locally", "--cpus", "0"], 1),
            (["locally", "--cpus", "-2"], 1),
            (["single", "0"], 0),
            (["single", "0"], -1),
            (["single", "--", "-1"], 1),
            (["single", "2"], 1),
        ]
        real_open_stream = click_utils.open_stream
        streams: List[TextIO] = []

        def tracked_open_stream(
            filename: str,
            *args: Any,
            **kwargs: Any,
        ) -> Tuple[TextIO, bool]:
            """Record real Click file handles without changing their ownership or lifecycle.

            Args:
                filename: Configuration path supplied by Click's file parameter.
                *args: Positional open-stream settings passed through unchanged.
                **kwargs: Encoding, mode and other settings passed through unchanged.

            Returns:
                Tuple[TextIO, bool]: The original stream and Click's ownership flag.
            """
            stream, owned = real_open_stream(filename, *args, **kwargs)
            if owned:
                streams.append(stream)
                self.addCleanup(stream.close)
            return stream, owned

        with mock.patch.object(search, "_run_commands") as launch, mock.patch.object(
            click_utils,
            "open_stream",
            side_effect=tracked_open_stream,
        ), mock.patch("click.types.open_stream", side_effect=tracked_open_stream):
            for arguments, seeds in cases:
                with self.subTest(arguments=arguments, seeds=seeds):
                    streams.clear()
                    result = self.invoke(arguments, seeds=seeds)
                    self.assertEqual(result.exit_code, 2, result.output)
                    if seeds > 0:
                        self.assertTrue(streams)
                    self.assertTrue(all(stream.closed for stream in streams))
            launch.assert_not_called()

    def test_declined_confirmation_never_launches_children(self) -> None:
        """Preserve the existing interactive launch confirmation.

        Returns:
            None: Declining the prompt aborts before allocating any subprocess resources.
        """
        with mock.patch.object(search, "_run_commands") as launch:
            result = CliRunner().invoke(
                search.cli,
                ["run", "--config", str(self.config), "--no-plot", "locally", "--cpus", "1"],
                input="n\n",
            )
            self.assertNotEqual(result.exit_code, 0)
            launch.assert_not_called()

    def test_invalid_yaml_and_empty_grid_never_launch_children(self) -> None:
        """Report unreadable configuration and empty products before launching experiments.

        Returns:
            None: Invalid YAML/schema and a grid with no combinations all return errors.
        """
        for contents in (
            "[invalid",
            "[]",
            "grid-search: {}\n",
            "grid-search: {}\ngrid-search-groups: {}\n",
        ):
            with self.subTest(contents=contents), mock.patch.object(
                search,
                "_run_commands",
            ) as launch:
                self.config.write_text(contents, encoding="utf-8")
                result = self.invoke(["locally"])
                self.assertNotEqual(result.exit_code, 0)
                launch.assert_not_called()

    def test_plotting_uses_scalar_algorithm_only_after_success(self) -> None:
        """Keep aggregate plotting functional for a scalar algorithm selection.

        Returns:
            None: Plotting receives one algorithm and the configured paths after children exit.
        """
        settings = self.write_config(**{"--config": "qmix"})
        settings["plotting"] = {
            "env_name": "fixture",
            "base_sacred_path": str(self.root / "sacred"),
            "base_save_path": str(self.root / "plots"),
        }
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        plots = ModuleType("pymarlzooplus.utils.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock()
        with mock.patch.dict(sys.modules, {plots.__name__: plots}):
            result = self.invoke(["locally", "--cpus", "1"], seeds=1, plot=True)
        self.assertEqual(result.exit_code, 0, result.output)
        plots.plot_multiple_experiment_results.assert_called_once()
        kwargs = plots.plot_multiple_experiment_results.call_args.kwargs
        self.assertEqual(kwargs["algo_names"], ["QMIX"])
        self.assertEqual(
            kwargs["paths_to_results"],
            [str(self.root / "sacred" / "qmix" / "fixture")],
        )

    def test_spawn_failure_reaps_an_already_started_experiment(self) -> None:
        """Clean up active experiments when a later executable cannot start.

        Returns:
            None: The launch error names its combination and the existing direct child is reaped.
        """
        real_popen = subprocess.Popen
        children: List[subprocess.Popen] = []

        def tracked_popen(arguments: Sequence[str], **kwargs: Any) -> subprocess.Popen:
            """Record real children created by the production scheduler.

            Args:
                arguments: Executable and argument list forwarded without alteration.
                **kwargs: Production Popen settings, including process-group ownership.

            Returns:
                subprocess.Popen: The real child handle retained for a post-failure assertion.
            """
            process = real_popen(arguments, **kwargs)
            children.append(process)
            return process

        with mock.patch.object(search.subprocess, "Popen", side_effect=tracked_popen):
            with self.assertRaisesRegex(click.ClickException, "Cannot start combination 1"):
                search._run_commands(
                    [
                        self.child_command("active", "hang=True"),
                        [str(self.root / "missing executable")],
                    ],
                    cpus=2,
                )
        self.assertTrue(children)
        self.assertTrue(all(child.poll() is not None for child in children))

    def test_interrupt_stops_training_and_descendant_worker(self) -> None:
        """Stop stubborn training and worker processes before propagating an interruption.

        Returns:
            None: The parent is reaped and both live listening sockets disappear; POSIX
                requires group escalation and Windows requires descendant-aware termination.
        """
        real_popen = subprocess.Popen
        children: List[subprocess.Popen] = []
        records: List[Dict[str, Any]] = []

        def interrupt_after_ready(arguments: Sequence[str], **kwargs: Any) -> subprocess.Popen:
            """Interrupt the second launch only after the first experiment's worker is ready.

            Args:
                arguments: Production argv or the deliberate interruption marker.
                **kwargs: Popen options forwarded for real children and Windows taskkill.

            Returns:
                subprocess.Popen: Real process handle when the launch is not interrupted.

            Raises:
                KeyboardInterrupt: Both parent and descendant are alive at the second launch.
                AssertionError: The controlled fixture fails to start within its bounded deadline.
            """
            if arguments[0] == "interrupt-after-ready":
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    records[:] = self.records()
                    if len(records) == 2:
                        raise KeyboardInterrupt
                    time.sleep(0.02)
                self.fail("Training and descendant worker did not both become ready")
            process = real_popen(arguments, **kwargs)
            children.append(process)
            return process

        started = time.monotonic()
        with mock.patch.object(search.subprocess, "Popen", side_effect=interrupt_after_ready):
            with self.assertRaises(KeyboardInterrupt):
                search._run_commands(
                    [
                        self.child_command("parent", "hang=True", "spawn_worker=True"),
                        ["interrupt-after-ready"],
                    ],
                    cpus=2,
                )
        self.assertLess(time.monotonic() - started, 20)
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertEqual(len(records), 2)
        for record in records:
            with self.assertRaises(OSError):
                with socket.create_connection(("127.0.0.1", record["port"]), timeout=0.2):
                    self.fail("A stopped training process or worker still accepts connections")

    def test_import_does_not_load_plotting_or_training_dependencies(self) -> None:
        """Keep search preparation usable with only its direct Click and YAML dependencies.

        Returns:
            None: A fresh interpreter imports the launcher without importing optional stacks.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import pymarlzooplus.search; "
                "assert not any(name in sys.modules for name in "
                "('matplotlib', 'pandas', 'torch', 'pymarlzooplus.main'))",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
