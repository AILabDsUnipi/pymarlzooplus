from __future__ import annotations

import io
import json
import logging
import math
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Iterator, Optional
from unittest.mock import Mock, call, patch

import numpy as np
import torch
from rich.console import Console
from rich.logging import RichHandler

from pymarlzooplus.utils.logger_utils import Logger


@contextmanager
def optional_module(name: str, module: Optional[ModuleType]) -> Iterator[None]:
    """Substitute one optional service transport without reloading unrelated packages.

    Args:
        name: Exact import name of the service being isolated.
        module: In-memory transport, or None to simulate an unavailable dependency.

    Yields:
        None: The original module entry is restored when the context exits.
    """
    existed = name in sys.modules
    original = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if existed:
            sys.modules[name] = original
        else:
            sys.modules.pop(name, None)


class TestWandbCheckpoint(unittest.TestCase):
    """Check run identity and step boundaries with local files and an in-memory SDK."""

    def setUp(self) -> None:
        """Create a checkpoint with an explicit run identity and an isolated W&B client.

        Returns:
            None. No SDK requests or experiment files escape this test.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "00050"
        self.model.mkdir()
        self.path = self.model / "wandb.json"
        self.metadata = {"entity": "team", "project": "marl", "id": "abc", "t_env": 50}
        self.path.write_text(json.dumps(self.metadata), encoding="utf-8")
        self.options = {"enable": True, "resume": True, "id": None, "entity": "", "project": ""}
        self.args = SimpleNamespace(
            learner="q_learner",
            wandb=self.options,
            evaluate=False,
            save_replay=False,
            save_video=False,
        )
        self.run = SimpleNamespace(
            id="abc", entity="team", project="marl", resumed=True, step=51, finish=Mock()
        )
        self.fresh = SimpleNamespace(
            id="new", entity="team", project="marl", resumed=False, step=0, finish=Mock()
        )
        self.service = ModuleType("wandb")
        self.service.init = Mock(return_value=self.run)
        self.service.log = Mock()
        self.service.Api = Mock()
        self.history = self.service.Api.return_value.run
        self.history.return_value.lastHistoryStep = 50
        self.console = logging.Logger("resume")
        self.logger = Logger(self.console)
        self.addCleanup(self.logger.finish_wandb)

    def start(self) -> None:
        """Initialize the production logger for the selected checkpoint.

        Returns:
            None. The client and public API are both local doubles.
        """
        with optional_module("wandb", self.service):
            with patch.dict(os.environ, {"WANDB_MODE": "online"}):
                self.logger.setup_wandb(
                    self.args,
                    {"name": "qmix"},
                    "fixture",
                    str(self.root),
                    checkpoint=str(self.model),
                )

    def test_matched_history_and_next_step(self) -> None:
        """Accept the next writable step and protect already committed history.

        Returns:
            None. Metrics at an older step remain local while new keys share a writable step.
        """
        self.start()
        self.history.assert_called_once_with("team/marl/abc")
        sent = self.service.init.call_args.kwargs
        self.assertEqual(sent["resume"], "must")
        for field in ("entity", "project", "id"):
            self.assertEqual(sent[field], self.metadata[field])
        self.assertIsNone(self.options["id"])
        with self.assertLogs(self.console, level="WARNING"):
            self.logger.log_stat("training_time_seconds", 0.1, 50)
        self.assertEqual(self.logger.stats["training_time_seconds"], [(50, 0.1)])
        self.logger.log_stat("loss", 1, 52)
        self.logger.log_stat("reward", 2, 52)
        self.assertEqual(
            self.service.log.call_args_list,
            [call({"loss": 1.0}, step=52), call({"reward": 2.0}, step=52)],
        )

    def test_sparse_history_resumes_with_warning(self) -> None:
        """Allow gaps between the last logged metric and the actual checkpoint.

        Returns:
            None. A sparse run keeps its identity and environment clock.
        """
        self.history.return_value.lastHistoryStep = 40
        self.run.step = 41
        with self.assertLogs(self.console, level="WARNING") as messages:
            self.start()
        self.assertIn("40", messages.output[0])
        self.assertIn("50", messages.output[0])
        self.assertEqual(self.service.init.call_args.kwargs["resume"], "must")
        self.logger.log_stat("loss", 3, 54)
        self.service.log.assert_called_once_with({"loss": 3.0}, step=54)

    def test_advanced_history_never_opens_old_run(self) -> None:
        """Keep newer history untouched when training restarts from an earlier checkpoint.

        Returns:
            None. The next checkpoint follows the replacement run's actual identity.
        """
        self.options["id"] = "abc"
        self.history.return_value.lastHistoryStep = 51
        self.service.init.return_value = self.fresh
        with self.assertLogs(self.console, level="WARNING"):
            self.start()
        self.service.init.assert_called_once()
        self.assertNotIn("id", self.service.init.call_args.kwargs)
        self.assertEqual(self.service.init.call_args.kwargs["resume"], "never")
        self.logger.save_wandb_checkpoint(str(self.root), 53)
        saved = json.loads((self.root / "wandb.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, dict(self.metadata, id="new", t_env=53))

    def test_history_race_or_ignored_resume_closes_candidate(self) -> None:
        """Check the SDK's actual run even after a successful history lookup.

        Returns:
            None. Only the replacement run receives metrics or successful finalization.
        """
        for change in ({"step": 52}, {"resumed": False}, {"id": "wrong"}):
            with self.subTest(change=change):
                candidate = SimpleNamespace(**dict(vars(self.run), **change, finish=Mock()))
                self.service.init.side_effect = [candidate, self.fresh]
                with self.assertLogs(self.console, level="WARNING"):
                    self.start()
                candidate.finish.assert_called_once_with(exit_code=1)
                self.assertEqual(self.service.init.call_args.kwargs["resume"], "never")
                self.logger.finish_wandb()
                self.fresh.finish.assert_called_once_with(exit_code=0)
                self.fresh.finish.reset_mock()

    def test_invalid_or_missing_metadata_starts_separately(self) -> None:
        """Avoid guessing a run from a manual ID, working directory or damaged file.

        Returns:
            None. A mismatched checkpoint step is treated as untrusted metadata.
        """
        self.options["id"] = "manual"
        self.service.init.return_value = self.fresh
        self.path.unlink()
        for data in (None, "{", "[]", "{}", json.dumps(dict(self.metadata, t_env=51))):
            with self.subTest(data=data):
                if data is not None:
                    self.path.write_text(data, encoding="utf-8")
                with self.assertLogs(self.console, level="WARNING"):
                    self.start()
                self.assertNotIn("id", self.service.init.call_args.kwargs)
                self.assertEqual(self.service.init.call_args.kwargs["resume"], "never")
                self.logger.finish_wandb()
        self.service.Api.assert_not_called()

    def test_configured_identity_conflicts_fail_before_contacting_wandb(self) -> None:
        """Refuse to redirect an existing checkpoint to another project or run.

        Returns:
            None. Explicit conflicts are configuration errors even if W&B is unreachable.
        """
        for field in ("id", "project", "entity"):
            with self.subTest(field=field), patch.dict(self.options, {field: "different"}):
                with self.assertRaisesRegex(ValueError, "wandb." + field):
                    self.start()
        self.service.Api.assert_not_called()
        self.service.init.assert_not_called()

    def test_standalone_evaluation_never_resumes_training_history(self) -> None:
        """Keep evaluation, video and trajectory collection separate from training.

        Returns:
            None. Even an explicit training ID cannot redirect evaluation to the saved run.
        """
        self.options["id"] = "abc"
        self.service.init.return_value = self.fresh
        for flag in ("evaluate", "save_video", "save_replay"):
            with self.subTest(flag=flag), patch.object(self.args, flag, True):
                self.start()
                self.assertNotIn("id", self.service.init.call_args.kwargs)
                self.assertEqual(self.service.init.call_args.kwargs["resume"], "never")
                self.logger.finish_wandb()
        self.service.Api.assert_not_called()

    def test_offline_resume_skips_remote_history(self) -> None:
        """Respect offline mode even when a checkpoint has a valid run ID.

        Returns:
            None. The logging client starts a fresh offline run without a public API query.
        """
        self.service.init.return_value = self.fresh
        with optional_module("wandb", self.service), patch.dict(os.environ, WANDB_MODE="offline"):
            with self.assertLogs(self.console, level="WARNING"):
                self.logger.setup_wandb(
                    self.args,
                    {},
                    "fixture",
                    str(self.root),
                    checkpoint=str(self.model),
                )
        self.service.Api.assert_not_called()
        self.assertEqual(self.service.init.call_args.kwargs["resume"], "never")
        self.assertTrue(self.logger.use_wandb)

    def test_resume_init_failure_falls_back_without_reusing_id(self) -> None:
        """Handle a run deleted or made inaccessible between lookup and initialization.

        Returns:
            None. The replacement run uses its own ID and a fresh timeline.
        """
        self.service.init.side_effect = [RuntimeError("gone"), self.fresh]
        with self.assertLogs(self.console, level="WARNING"):
            self.start()
        first, second = self.service.init.call_args_list
        self.assertEqual(first.kwargs["resume"], "must")
        self.assertEqual(second.kwargs["resume"], "never")
        self.assertNotIn("id", second.kwargs)
        self.assertTrue(self.logger.use_wandb)

    def test_metadata_write_failure_preserves_model_files(self) -> None:
        """Report an optional metadata failure without publishing a partial identity.

        Returns:
            None. The model writer can still publish its existing files.
        """
        self.start()
        weights = self.root / "agent.th"
        weights.write_bytes(b"weights")
        with patch.object(Path, "replace", side_effect=OSError("read only")):
            with self.assertLogs(self.console, level="WARNING") as messages:
                self.logger.save_wandb_checkpoint(str(self.root), 55)
        self.assertIn("read only", messages.output[0])
        self.assertEqual(weights.read_bytes(), b"weights")
        self.assertFalse((self.root / "wandb.json").exists())
        self.assertFalse((self.root / "wandb.json.tmp").exists())

    def test_transport_failures_do_not_prevent_training(self) -> None:
        """Keep local logging available when remote history or startup fails.

        Returns:
            None. An unavailable SDK cannot create misleading checkpoint metadata.
        """
        self.history.side_effect = RuntimeError("unavailable")
        self.service.init.side_effect = RuntimeError("offline")
        with self.assertLogs(self.console, level="WARNING"):
            self.start()
        self.assertFalse(self.logger.use_wandb)
        self.assertEqual(self.service.init.call_args.kwargs["resume"], "never")
        self.logger.log_stat("loss", 1.0, 51)
        self.assertEqual(self.logger.stats["loss"], [(51, 1.0)])
        self.logger.save_wandb_checkpoint(str(self.root), 51)
        self.assertFalse((self.root / "wandb.json").exists())


class TestLoggerUtils(unittest.TestCase):
    """Exercise the real logger with local transports and an owned Rich output stream."""

    def setUp(self) -> None:
        """Create an isolated console and metric logger for each case.

        Returns:
            None: No handlers are attached to the process-wide logging registry.
        """
        self.output = io.StringIO()
        self.console = Console(file=self.output, width=120, force_terminal=False)
        self.console_logger = logging.Logger("logger-contract")
        self.console_logger.addHandler(RichHandler(console=self.console))
        self.logger = Logger(self.console_logger)

    def test_histories_and_optional_backend_routing(self) -> None:
        """Keep values and steps aligned while respecting the Sacred-only opt-out.

        Returns:
            None: All output is collected in memory without importing Sacred or TensorBoard.
        """
        tensorboard = ModuleType("tensorboard_logger")
        configure = Mock()
        log_value = Mock()
        tensorboard.configure = configure
        tensorboard.log_value = log_value
        sacred = SimpleNamespace(info={}, log_scalar=Mock())
        with optional_module("tensorboard_logger", tensorboard):
            self.logger.setup_tb("output with spaces")
        self.logger.setup_sacred(sacred)
        self.logger.log_stat("loss", 2.0, 7)
        self.logger.log_stat("loss", 4.0, 9)
        self.logger.log_stat("loss", 8.0, 11, to_sacred=False)
        configure.assert_called_once_with("output with spaces")
        self.assertEqual(self.logger.stats["loss"], [(7, 2.0), (9, 4.0), (11, 8.0)])
        self.assertEqual(sacred.info, {"loss": [2.0, 4.0], "loss_T": [7, 9]})
        self.assertEqual(
            sacred.log_scalar.call_args_list,
            [call("loss", 2.0, 7), call("loss", 4.0, 9)],
        )
        self.assertEqual(
            log_value.call_args_list,
            [call("loss", 2.0, 7), call("loss", 4.0, 9), call("loss", 8.0, 11)],
        )

    def test_wandb_configuration_scalar_conversion_and_cleanup(self) -> None:
        """Forward configured fields, scalar values and step numbers, then close once.

        Returns:
            None: Temporary run directories and the module substitution are cleaned up.
        """
        service = ModuleType("wandb")
        run = SimpleNamespace(finish=Mock())
        service.init = Mock(return_value=run)
        service.log = Mock()
        options = {
            "enable": True,
            "project": "benchmarks",
            "entity": "",
            "id": None,
            "notes": "test run",
            "tags": [],
            "sync_tensorboard": False,
            "resume": "allow",
            "save_dir": "logs with spaces",
        }
        args = SimpleNamespace(wandb=options, learner="q_learner")
        config = {"name": "trial", "seed": 0}
        with tempfile.TemporaryDirectory() as directory:
            with optional_module("wandb", service):
                self.logger.setup_wandb(args, config, "map", directory)
            expected_directory = str(Path(directory) / "logs with spaces")
            service.init.assert_called_once_with(
                name="trial_map_q_learner_seed0",
                project="benchmarks",
                notes="test run",
                sync_tensorboard=False,
                resume="allow",
                dir=expected_directory,
                config=config,
            )
            self.assertTrue(Path(expected_directory).is_dir())
            self.logger.log_stat("reward", torch.tensor(3.5), 17)
            service.log.assert_called_once_with({"reward": 3.5}, step=17)
            self.logger.finish_wandb()
            self.logger.finish_wandb()
        run.finish.assert_called_once_with(exit_code=0)
        self.assertFalse(self.logger.use_wandb)
        self.assertIsNone(self.logger.wandb)
        self.assertIsNone(self.logger._wandb_run)
        self.assertEqual(self.output.getvalue(), "")

    def test_explicit_run_name_and_absolute_directory(self) -> None:
        """Preserve explicit names and absolute output locations without adding a seed suffix.

        Returns:
            None: Initialization is recorded by an in-memory service.
        """
        service = ModuleType("wandb")
        service.init = Mock(return_value=SimpleNamespace(finish=Mock()))
        with tempfile.TemporaryDirectory() as directory:
            options = {"enable": True, "run_name": "named run", "save_dir": directory}
            args = SimpleNamespace(wandb=options, learner="learner")
            with optional_module("wandb", service):
                self.logger.setup_wandb(args, {}, "map", "unused relative base")
            service.init.assert_called_once_with(name="named run", dir=directory, config={})
            self.logger.finish_wandb()

    def test_disabled_or_missing_wandb_does_not_prevent_local_logging(self) -> None:
        """Keep optional imports lazy and retain scalar histories when the service is absent.

        Returns:
            None: A missing module cannot start an external client.
        """
        with optional_module("wandb", None):
            for options in (None, {}, {"enable": False}, {"enable": True}):
                with self.subTest(options=options):
                    args = SimpleNamespace(wandb=options, learner="learner")
                    self.logger.setup_wandb(args, {}, "map", "unused")
                    self.assertFalse(self.logger.use_wandb)
            self.logger.log_stat("reward", 3, 5)
        self.assertEqual(self.logger.stats["reward"], [(5, 3)])
        self.assertIn("wandb not available", self.output.getvalue())

    def test_wandb_directory_failure_warns_and_uses_sdk_default(self) -> None:
        """Report a blocked output path and still let W&B choose its own directory.

        Returns:
            None: The in-memory service receives a usable run without a directory override.
        """
        service = ModuleType("wandb")
        service.init = Mock(return_value=SimpleNamespace(finish=Mock()))
        with tempfile.TemporaryDirectory() as directory:
            blocked = Path(directory) / "blocked"
            blocked.touch()
            options = {"enable": True, "save_dir": blocked.name}
            args = SimpleNamespace(wandb=options, learner="learner")
            with optional_module("wandb", service):
                with self.assertLogs(self.console_logger, level="WARNING") as captured:
                    self.logger.setup_wandb(args, {}, "map", directory)
            self.assertTrue(self.logger.use_wandb)
            service.init.assert_called_once_with(name="exp_map_learner", config={})
            self.logger.finish_wandb()
        self.assertEqual(len(captured.records), 1)
        warning = captured.records[0].getMessage()
        self.assertIn(str(blocked), warning)
        self.assertIn("FileExistsError", warning)
        self.assertIn("default", warning)

    def test_wandb_reports_consecutive_failures_recovery_and_run_total(self) -> None:
        """Limit warnings across metrics while keeping each run's failure count independent.

        Returns:
            None: Every metric reaches local history and Sacred, including failed W&B calls.
        """
        service = ModuleType("wandb")
        service.init = Mock(return_value=SimpleNamespace(finish=Mock()))
        service.log = Mock(side_effect=RuntimeError("transport unavailable"))
        args = SimpleNamespace(wandb={"enable": True}, learner="learner")
        sacred = SimpleNamespace(info={}, log_scalar=Mock())
        self.logger.setup_sacred(sacred)
        with tempfile.TemporaryDirectory() as directory, optional_module("wandb", service):
            self.logger.setup_wandb(args, {}, "map", directory)
            with self.assertLogs(self.console_logger, level="INFO") as captured:
                for step in range(1, 202):
                    key = "loss" if step % 2 else "reward"
                    self.logger.log_stat(key, 1.0, step)
                service.log.side_effect = None
                self.logger.log_stat("reward", 2.0, 202)
                self.logger.log_stat("reward", 3.0, 203)
                service.log.side_effect = ValueError("second failure")
                self.logger.log_stat("loss", 4.0, 204)
                self.logger.finish_wandb()
                self.logger.finish_wandb()

                # Reusing the logger must not produce another recovery or summary.
                service.log.side_effect = None
                self.logger.setup_wandb(args, {}, "map", directory)
                self.logger.log_stat("reward", 5.0, 205)
                self.logger.finish_wandb()

        self.assertEqual(service.log.call_count, 205)
        self.assertEqual(sacred.log_scalar.call_count, 205)
        self.assertEqual(self.logger.stats["loss"][-1], (204, 4.0))
        self.assertEqual(sacred.info["loss_T"], list(range(1, 202, 2)) + [204])
        self.assertEqual(
            [record.levelname for record in captured.records],
            ["WARNING", "WARNING", "WARNING", "INFO", "WARNING", "WARNING"],
        )
        messages = [record.getMessage() for record in captured.records]
        for message, step in zip(messages[:3], (1, 100, 200)):
            self.assertIn("loss" if step == 1 else "reward", message)
            self.assertIn(f"step {step}", message)
            self.assertIn("transport unavailable", message)
        self.assertIn("recovered after 201", messages[3])
        self.assertIn("step 204", messages[4])
        self.assertIn("second failure", messages[4])
        self.assertIn("202 metric updates", messages[5])

    def test_service_failures_preserve_metrics_and_repeatable_cleanup(self) -> None:
        """Report initialization, transport and finish errors at the optional boundary.

        Returns:
            None: Failed transports leave the local logger usable and the run cleared.
        """
        service = ModuleType("wandb")
        service.init = Mock(side_effect=RuntimeError("initialization failed"))
        args = SimpleNamespace(wandb={"enable": True}, learner="learner")
        with tempfile.TemporaryDirectory() as directory:
            with optional_module("wandb", service):
                self.logger.setup_wandb(args, {}, "map", directory)
            self.assertFalse(self.logger.use_wandb)
            self.assertIsNone(self.logger.wandb)
            run = SimpleNamespace(finish=Mock(side_effect=RuntimeError("finish failed")))
            service.init = Mock(return_value=run)
            service.log = Mock(side_effect=RuntimeError("logging failed"))
            with optional_module("wandb", service):
                self.logger.setup_wandb(args, {}, "map", directory)
            self.logger.log_stat("reward", 9, 10)
            with self.assertLogs(self.console_logger, level="WARNING") as captured:
                with self.assertRaisesRegex(ValueError, "training failed"):
                    try:
                        raise ValueError("training failed")
                    finally:
                        self.logger.finish_wandb(exit_code=1)
                self.logger.finish_wandb()
        self.assertEqual(len(captured.records), 2)
        self.assertIn("finish failed", captured.records[0].getMessage())
        self.assertIn("1 metric update", captured.records[1].getMessage())
        self.assertEqual(self.logger.stats["reward"], [(10, 9)])
        run.finish.assert_called_once_with(exit_code=1)
        self.assertFalse(self.logger.use_wandb)
        self.assertIsNone(self.logger.wandb)
        self.assertIsNone(self.logger._wandb_run)
        self.assertIn("Failed to initialize wandb", self.output.getvalue())

    def test_scalar_conversion_and_invalid_values(self) -> None:
        """Convert Python, NumPy and torch scalars and mark nonscalar values as unavailable.

        Returns:
            None: Conversion errors produce NaN without interrupting metric display.
        """
        values = (2, 2.0, np.float32(2), np.array([2]), torch.tensor(2))
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(self.logger._to_float(value), 2.0)
        for value in (None, "invalid", np.array([1, 2]), torch.tensor([1, 2])):
            with self.subTest(value=value):
                self.assertTrue(math.isnan(self.logger._to_float(value)))

    def test_recent_statistics_respect_windows_and_ignore_unavailable_values(self) -> None:
        """Render actual rolling statistics with a separate exploration-rate window.

        Returns:
            None: The owned Rich console captures the table without touching a terminal.
        """
        self.logger.log_stat("episode", 42, 1234)
        for step, value in enumerate((99.0, 2.0, float("nan"), 4.0)):
            self.logger.log_stat("loss", value, step)
        self.logger.log_stat("epsilon", 0.9, 0)
        self.logger.log_stat("epsilon", 0.2, 1)
        self.logger.print_recent_stats(default_window=3, epsilon_window=1)
        output = self.output.getvalue()
        self.assertIn("t_env: 1,234", output)
        self.assertIn("Episode: 42", output)
        loss_row = next(line for line in output.splitlines() if "loss" in line)
        epsilon_row = next(line for line in output.splitlines() if "epsilon" in line)
        self.assertIn("3.0000", loss_row)
        self.assertIn("1.0000", loss_row)
        self.assertIn("0.2000", epsilon_row)
        self.assertIn("0.0000", epsilon_row)
        self.assertLess(output.index("epsilon"), output.index("loss"))


if __name__ == "__main__":
    unittest.main()
