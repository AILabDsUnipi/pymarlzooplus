from __future__ import annotations

import io
import json
import logging
import math
import os
import random
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Dict, Iterator, List, Optional, Tuple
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


def wandb_run(run_id: str, *, resumed: bool = False, step: int = 0) -> SimpleNamespace:
    """Build an in-memory SDK handle with independent metric and shutdown calls.

    Args:
        run_id: Identifier within the fixture's team and project.
        resumed: Whether the SDK reopened existing history.
        step: Next writable environment step.

    Returns:
        A mutable handle whose calls can be checked separately from the global client.
    """
    return SimpleNamespace(
        id=run_id,
        entity="team",
        project="marl",
        resumed=resumed,
        step=step,
        log=Mock(),
        finish=Mock(),
    )


def read_tensorboard_scalars(directory: Path) -> Dict[str, List[Tuple[int, float]]]:
    """Read persisted events through TensorBoard's own reader.

    Args:
        directory: Closed writer's event directory.

    Returns:
        Every scalar tag and its ordered environment steps and values.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    return {
        tag: [(point.step, point.value) for point in events.Scalars(tag)]
        for tag in events.Tags()["scalars"]
    }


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
        self.run = wandb_run("abc", resumed=True, step=51)
        self.fresh = wandb_run("new")
        self.parent = wandb_run("parent")
        self.service = ModuleType("wandb")
        self.service.run = self.parent
        self.service.init = Mock(return_value=self.run)
        self.service.log = self.parent.log
        self.service.Api = Mock()
        self.history = self.service.Api.return_value.run
        self.history.return_value.lastHistoryStep = 50
        self.console = logging.Logger("resume")
        self.logger = Logger(self.console)
        self.addCleanup(self.logger.finish_wandb)

    def start(self, *, fresh: bool = False, mode: str = "online") -> None:
        """Initialize the production logger alongside a caller's active run.

        Args:
            fresh: Start training from scratch instead of loading the selected checkpoint.
            mode: W&B environment mode simulated by the in-memory service.

        Returns:
            None. The client and public API are both local doubles.
        """
        with optional_module("wandb", self.service):
            with patch.dict(os.environ, WANDB_MODE=mode, WANDB_RUN_ID=""):
                self.logger.setup_wandb(
                    self.args,
                    {"name": "qmix"},
                    "fixture",
                    str(self.root),
                    checkpoint=None if fresh else str(self.model),
                )
        for request in self.service.init.call_args_list:
            self.assertEqual(request.kwargs.get("reinit"), "create_new")
            self.assertIs(request.kwargs.get("sync_tensorboard"), False)

    def test_logger_startup_preserves_model_and_sampler_randomness(self) -> None:
        """Exercise startup draws before the first model and replay buffer exist.

        Returns:
            None. Check successful and failed SDK initialization as well as a
            TensorBoard writer. No network request or real run is created.
        """
        python = random.getstate()
        numpy = np.random.get_state()
        cpu = torch.get_rng_state()
        self.addCleanup(random.setstate, python)
        self.addCleanup(np.random.set_state, numpy)
        self.addCleanup(torch.set_rng_state, cpu)
        self.addCleanup(self.logger.finish_tb)

        def initialize(**options: object) -> SimpleNamespace:
            """Simulate a logger that consumes all three process-wide generators.

            Args:
                **options: SDK run options or the writer's local event directory.

            Returns:
                A local writer or a fresh W&B run.

            Raises:
                OSError: Simulate an unavailable service after consuming draws.
            """
            random.random()
            np.random.random()
            torch.rand(())
            if "log_dir" in options:
                return SimpleNamespace(add_scalar=Mock(), flush=Mock(), close=Mock())
            if backend == "unavailable":
                raise OSError("service unavailable")
            return self.fresh

        self.service.init.side_effect = initialize
        for backend in ("tensorboard", "unavailable", "wandb"):
            with self.subTest(backend=backend):
                if backend == "tensorboard":
                    with patch("torch.utils.tensorboard.SummaryWriter", side_effect=initialize):
                        self.logger.setup_tb(str(self.root))
                    self.assertTrue(self.logger.use_tb)
                else:
                    self.start(fresh=True)
                    self.assertEqual(self.logger.use_wandb, backend == "wandb")
                    self.service.init.assert_called()
                self.assertEqual(random.getstate(), python)
                np.testing.assert_equal(np.random.get_state(), numpy)
                self.assertTrue(torch.equal(torch.get_rng_state(), cpu))

    def test_disabled_sdk_leaves_parent_and_checkpoint_untouched(self) -> None:
        """Skip SDK initialization when disabled mode would install a global dummy run.

        Returns:
            None. Local logging continues without publishing a dummy checkpoint ID.
        """
        self.start(mode="disabled")
        self.logger.log_stat("loss", 4, 51)
        self.logger.save_wandb_checkpoint(str(self.root), 51)
        self.assertEqual(self.logger.stats["loss"], [(51, 4)])
        self.assertFalse((self.root / "wandb.json").exists())
        self.service.Api.assert_not_called()
        self.service.init.assert_not_called()
        self.assertFalse(self.logger.use_wandb)

    def test_tensorboard_writes_and_direct_metrics_stay_separate(self) -> None:
        """Keep SDK global TensorBoard hooks away from a caller's run.

        Returns:
            None. TensorBoard retains local steps even when a resumed W&B run
            can accept only later metrics. The caller's W&B run stays untouched.
        """
        directory = self.root / "events"
        self.addCleanup(self.logger.finish_tb)
        self.logger.setup_tb(str(directory))
        with patch.object(self.console, "warning") as warn:
            self.start()
        warn.assert_not_called()
        with self.assertLogs(self.console, level="WARNING"):
            self.logger.log_stat("loss", 2, 50)
        self.logger.log_stat("loss", 1, 51)
        self.logger.finish_tb()
        self.assertEqual(read_tensorboard_scalars(directory), {"loss": [(50, 2.0), (51, 1.0)]})
        self.run.log.assert_called_once_with({"loss": 1.0}, step=51)
        self.parent.log.assert_not_called()

    def test_existing_run_is_never_adopted_or_finished(self) -> None:
        """Refuse a caller's handle even if the SDK ignores the isolation request.

        Returns:
            None. Neither failed training resume nor its fallback can affect the parent.
        """
        self.service.init.return_value = self.parent
        with self.assertLogs(self.console, level="WARNING"):
            self.start()
        self.assertEqual(self.service.init.call_count, 2)
        self.assertFalse(self.logger.use_wandb)
        self.logger.log_stat("loss", 4, 51)
        self.logger.save_wandb_checkpoint(str(self.root), 51)
        self.logger.finish_wandb(exit_code=1)
        self.assertEqual(self.logger.stats["loss"], [(51, 4)])
        self.assertFalse((self.root / "wandb.json").exists())
        self.parent.log.assert_not_called()
        self.parent.finish.assert_not_called()

    def test_checkpoint_already_active_in_caller_starts_separately(self) -> None:
        """Avoid opening a second writer to an active training timeline.

        Returns:
            None. Only the independent fallback run is opened, written to and closed.
        """
        self.parent.id = self.run.id
        self.service.init.return_value = self.fresh
        with self.assertLogs(self.console, level="WARNING"):
            self.start()
        self.service.init.assert_called_once()
        self.assertEqual(self.service.init.call_args.kwargs["resume"], "never")
        self.assertNotIn("id", self.service.init.call_args.kwargs)
        self.logger.log_stat("loss", 2, 51)
        self.logger.finish_wandb(exit_code=1)
        self.fresh.log.assert_called_once_with({"loss": 2.0}, step=51)
        self.fresh.finish.assert_called_once_with(exit_code=1)
        self.parent.log.assert_not_called()
        self.parent.finish.assert_not_called()

    def test_two_loggers_cannot_write_the_same_run_until_released(self) -> None:
        """Track independent SDK handles that never become the module's global run.

        Returns:
            None. A second logger can claim the same ID only after the first finishes.
        """
        self.options.update(id=self.fresh.id, project="marl", entity="team")
        self.service.init.return_value = self.fresh
        self.start(fresh=True)
        other = Logger(self.console)
        self.addCleanup(other.finish_wandb)
        with optional_module("wandb", self.service), patch.dict(os.environ, WANDB_MODE="online"):
            with self.assertLogs(self.console, level="WARNING"):
                other.setup_wandb(self.args, {}, "map", str(self.root))
            self.assertFalse(other.use_wandb)
            self.service.init.assert_called_once()
            self.logger.finish_wandb()
            other.setup_wandb(self.args, {}, "map", str(self.root))
            self.assertTrue(other.use_wandb)
        self.assertEqual(self.service.init.call_count, 2)
        self.parent.finish.assert_not_called()

    def test_evaluation_ignores_inherited_training_id(self) -> None:
        """An SDK ID inherited from the launcher cannot redirect evaluation to training.

        Returns:
            None. Evaluation gets a separate ID without modifying the caller's environment.
        """
        self.args.evaluate = True
        self.service.init.return_value = self.fresh
        with optional_module("wandb", self.service):
            with patch.dict(os.environ, WANDB_MODE="online", WANDB_RUN_ID=self.parent.id):
                self.logger.setup_wandb(
                    self.args, {}, "map", str(self.root), checkpoint=str(self.model),
                )
                self.assertEqual(os.environ["WANDB_RUN_ID"], self.parent.id)
        self.service.init.assert_called_once()
        sent = self.service.init.call_args.kwargs
        self.assertEqual(sent["resume"], "never")
        self.assertTrue(sent["id"])
        self.assertNotIn(sent["id"], (self.parent.id, self.run.id))
        self.assertTrue(self.logger.use_wandb)

    def test_same_id_in_another_project_can_resume(self) -> None:
        """Scope active run conflicts to the actual W&B project and entity.

        Returns:
            None. A separate project with the same ID leaves verified resume available.
        """
        self.parent.id = self.run.id
        self.parent.project = "another-project"
        self.start()
        self.service.init.assert_called_once()
        self.assertEqual(self.service.init.call_args.kwargs["resume"], "must")
        self.logger.log_stat("loss", 1, 51)
        self.run.log.assert_called_once_with({"loss": 1.0}, step=51)
        self.parent.log.assert_not_called()

    def test_repeated_setup_keeps_the_owned_handle(self) -> None:
        """Avoid leaking a handle if setup is called twice on one logger.

        Returns:
            None. The original handle receives the metric and is finished once.
        """
        self.start()
        with self.assertLogs(self.console, level="WARNING"):
            self.start(fresh=True)
        self.service.init.assert_called_once()
        self.logger.log_stat("loss", 1, 51)
        self.run.log.assert_called_once_with({"loss": 1.0}, step=51)
        self.logger.finish_wandb()
        self.run.finish.assert_called_once_with(exit_code=0)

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
            self.run.log.call_args_list,
            [call({"loss": 1.0}, step=52), call({"reward": 2.0}, step=52)],
        )
        self.logger.finish_wandb()
        self.run.finish.assert_called_once_with(exit_code=0)
        self.parent.log.assert_not_called()
        self.parent.finish.assert_not_called()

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
        self.run.log.assert_called_once_with({"loss": 3.0}, step=54)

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
                self.logger.log_stat("test_return_mean", 3, 0)
                self.logger.finish_wandb()
        expected = call({"test_return_mean": 3.0}, step=0)
        self.assertEqual(self.fresh.log.call_args_list, [expected] * 3)
        self.parent.log.assert_not_called()
        self.parent.finish.assert_not_called()
        self.service.Api.assert_not_called()

    def test_offline_resume_skips_remote_history(self) -> None:
        """Respect offline mode even when a checkpoint has a valid run ID.

        Returns:
            None. The logging client starts a fresh offline run without a public API query.
        """
        self.service.init.return_value = self.fresh
        with self.assertLogs(self.console, level="WARNING"):
            self.start(mode="offline")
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
        environment = patch.dict(os.environ, WANDB_MODE="offline", WANDB_RUN_ID="")
        environment.start()
        self.addCleanup(environment.stop)
        self.addCleanup(self.logger.finish_wandb)

    def test_histories_and_optional_backend_routing(self) -> None:
        """Keep values and steps aligned while respecting the Sacred-only opt-out.

        Returns:
            None. TensorBoard includes all three events and Sacred receives two.
        """
        sacred = SimpleNamespace(info={}, log_scalar=Mock())
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "output with spaces"
            self.logger.setup_tb(str(directory))
            try:
                self.logger.setup_sacred(sacred)
                self.logger.log_stat("loss", 2.0, 7)
                self.logger.log_stat("loss", 4.0, 9)
                self.logger.log_stat("loss", 8.0, 11, to_sacred=False)
            finally:
                self.logger.finish_tb()
            expected = [(7, 2.0), (9, 4.0), (11, 8.0)]
            self.assertEqual(read_tensorboard_scalars(directory), {"loss": expected})
        self.assertEqual(self.logger.stats["loss"], expected)
        self.assertEqual(sacred.info, {"loss": [2.0, 4.0], "loss_T": [7, 9]})
        self.assertEqual(
            sacred.log_scalar.call_args_list,
            [call("loss", 2.0, 7), call("loss", 4.0, 9)],
        )

    def test_repeated_updates_match_across_backends(self) -> None:
        """Check all scalar events, including the contents of the TensorBoard file.

        Returns:
            None. Every backend gets a mean and numbered observations only for
            repeated keys. Interleaved keys and successive collections are independent.
        """
        sacred = SimpleNamespace(info={}, log_scalar=Mock())
        self.logger.setup_sacred(sacred)
        run = wandb_run("updates")
        self.logger.use_wandb = True
        self.logger._wandb_run = run
        expected = {
            "loss": [(100, 4.0), (200, 5.0), (300, 6.0)],
            "loss_update_1": [(100, 1.0), (200, 3.0)],
            "loss_update_2": [(100, 3.0), (200, 7.0)],
            "loss_update_3": [(100, 8.0)],
            "grad_norm": [(100, 2.0)],
        }
        with tempfile.TemporaryDirectory() as root:
            self.logger.setup_tb(root)
            try:
                with self.logger.collect_update_stats():
                    self.logger.log_stat("loss", torch.tensor(1.0, requires_grad=True), 100)
                    self.logger.log_stat("grad_norm", 2.0, 100)
                    self.logger.log_stat("loss", np.float32(3), 100)
                    self.logger.log_stat("loss", 8.0, 100)
                    run.log.assert_not_called()
                with self.logger.collect_update_stats():
                    self.logger.log_stat("loss", 3.0, 200)
                    self.logger.log_stat("loss", 7.0, 200)
                with self.logger.collect_update_stats():
                    self.logger.log_stat("loss", 6.0, 300)
            finally:
                self.logger.finish_tb()
            self.assertEqual(read_tensorboard_scalars(Path(root)), expected)
        self.assertEqual(dict(self.logger.stats), expected)
        events = [(key, v, t) for key, series in expected.items() for t, v in series]
        self.assertCountEqual(
            [entry.args for entry in sacred.log_scalar.call_args_list],
            events,
        )
        self.assertCountEqual(
            [
                (key, value, entry.kwargs["step"])
                for entry in run.log.call_args_list
                for key, value in entry.args[0].items()
            ],
            events,
        )
        for key, series in expected.items():
            self.assertEqual(sacred.info[key], [v for _, v in series])
            self.assertEqual(sacred.info[key + "_T"], [t for t, _ in series])

    def test_interrupted_update_group_releases_buffer_and_preserves_routing(self) -> None:
        """Keep emitted diagnostics while respecting the per-event Sacred opt-out.

        Returns:
            None. An empty group emits nothing. Failure leaves subsequent
            metrics on the immediate path and retains no partial group.
        """
        sacred = SimpleNamespace(info={}, log_scalar=Mock())
        self.logger.setup_sacred(sacred)
        with self.logger.collect_update_stats():
            pass
        self.assertEqual(dict(self.logger.stats), {})
        with self.assertRaises(KeyboardInterrupt):
            with self.logger.collect_update_stats():
                self.logger.log_stat("loss", 2.0, 5)
                self.logger.log_stat("loss", 4.0, 5, to_sacred=False)
                raise KeyboardInterrupt
        self.assertEqual(self.logger.stats["loss"], [(5, 3.0)])
        self.assertEqual(self.logger.stats["loss_update_2"], [(5, 4.0)])
        sacred.log_scalar.assert_called_once_with("loss_update_1", 2.0, 5)
        self.logger.log_stat("loss", 9.0, 6)
        self.assertEqual(sacred.info["loss"], [9.0])

    def test_tensorboard_writers_are_independent_across_experiments(self) -> None:
        """Interleave two real writers and reuse a logger in the same interpreter.

        Returns:
            None. Each file contains only its own metrics, including tags with
            spaces and agent IDs. Reopening or closing one writer leaves the
            other active and does not change the recorded environment steps.
        """
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        other = Logger(self.console_logger)
        self.addCleanup(self.logger.finish_tb)
        self.addCleanup(other.finish_tb)
        self.logger.setup_tb(str(root / "first"))
        other.setup_tb(str(root / "second"))
        self.logger.log_stat("agent_1/loss", torch.tensor(0.25, requires_grad=True), 5)
        other.log_stat("agent_1/loss", np.float32(0.5), 5)
        self.logger.setup_tb(str(root / "third"))
        self.logger.log_stat("vdn loss", np.array([0.75]), 101)
        self.logger.finish_tb()
        self.logger.finish_tb()
        self.logger.log_stat("local_only", 1, 102)
        other.log_stat("agent_1/loss", 1, 9)
        other.finish_tb()

        self.assertEqual(read_tensorboard_scalars(root / "first"), {"agent_1/loss": [(5, 0.25)]})
        self.assertEqual(
            read_tensorboard_scalars(root / "second"),
            {"agent_1/loss": [(5, 0.5), (9, 1.0)]},
        )
        self.assertEqual(read_tensorboard_scalars(root / "third"), {"vdn loss": [(101, 0.75)]})

    def test_tensorboard_shutdown_attempts_close_on_flush_failure(self) -> None:
        """Check both cleanup failure points without causing real filesystem errors.

        Returns:
            None. The original training exception survives, the writer is released
            once and later metrics stay local.
        """
        for failure in ("flush", "close"):
            factory = patch("torch.utils.tensorboard.SummaryWriter")
            with self.subTest(failure=failure), factory as cls:
                writer = cls.return_value
                failing_call = writer.flush if failure == "flush" else writer.close
                failing_call.side_effect = OSError("disk full")
                self.logger.setup_tb("events")
                error = RuntimeError("update failed")
                warning_log = self.assertLogs(self.console_logger, level="WARNING")
                with warning_log as warnings, self.assertRaises(RuntimeError) as raised:
                    try:
                        raise error
                    finally:
                        self.logger.finish_tb()
                self.assertIs(raised.exception, error)
                self.assertIn("disk full", warnings.output[0])
                self.logger.finish_tb()
                self.logger.log_stat("loss", 1.0, 7)
                self.assertEqual(writer.method_calls, [call.flush(), call.close()])
                self.assertFalse(self.logger.use_tb)
                self.assertIsNone(self.logger.tb_logger)
                self.assertIsNone(self.logger._tb_writer)

    def test_wandb_configuration_scalar_conversion_and_cleanup(self) -> None:
        """Forward configured fields, scalar values and step numbers, then close once.

        Returns:
            None: Temporary run directories and the module substitution are cleaned up.
        """
        service = ModuleType("wandb")
        service.run = wandb_run("parent")
        run = wandb_run("trial")
        service.init = Mock(return_value=run)
        service.log = service.run.log
        options = {
            "enable": True,
            "project": "benchmarks",
            "entity": "",
            "id": None,
            "notes": "test run",
            "tags": [],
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
                reinit="create_new",
                dir=expected_directory,
                config=config,
            )
            self.assertTrue(Path(expected_directory).is_dir())
            self.logger.log_stat("reward", torch.tensor(3.5), 17)
            run.log.assert_called_once_with({"reward": 3.5}, step=17)
            self.logger.finish_wandb()
            self.logger.finish_wandb()
        run.finish.assert_called_once_with(exit_code=0)
        service.run.log.assert_not_called()
        service.run.finish.assert_not_called()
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
        service.run = None
        service.init = Mock(return_value=wandb_run("named"))
        with tempfile.TemporaryDirectory() as directory:
            options = {"enable": True, "run_name": "named run", "save_dir": directory}
            args = SimpleNamespace(wandb=options, learner="learner")
            with optional_module("wandb", service):
                self.logger.setup_wandb(args, {}, "map", "unused relative base")
            service.init.assert_called_once_with(
                name="named run",
                dir=directory,
                reinit="create_new",
                sync_tensorboard=False,
                config={},
            )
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
        service.run = None
        service.init = Mock(return_value=wandb_run("trial"))
        with tempfile.TemporaryDirectory() as directory:
            blocked = Path(directory) / "blocked"
            blocked.touch()
            options = {"enable": True, "save_dir": blocked.name}
            args = SimpleNamespace(wandb=options, learner="learner")
            with optional_module("wandb", service):
                with self.assertLogs(self.console_logger, level="WARNING") as captured:
                    self.logger.setup_wandb(args, {}, "map", directory)
            self.assertTrue(self.logger.use_wandb)
            service.init.assert_called_once_with(
                name="exp_map_learner",
                reinit="create_new",
                sync_tensorboard=False,
                config={},
            )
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
        service.run = None
        run = wandb_run("trial")
        service.init = Mock(return_value=run)
        run.log.side_effect = RuntimeError("transport unavailable")
        args = SimpleNamespace(wandb={"enable": True}, learner="learner")
        sacred = SimpleNamespace(info={}, log_scalar=Mock())
        self.logger.setup_sacred(sacred)
        with tempfile.TemporaryDirectory() as directory, optional_module("wandb", service):
            self.logger.setup_wandb(args, {}, "map", directory)
            with self.assertLogs(self.console_logger, level="INFO") as captured:
                for step in range(1, 202):
                    key = "loss" if step % 2 else "reward"
                    self.logger.log_stat(key, 1.0, step)
                run.log.side_effect = None
                self.logger.log_stat("reward", 2.0, 202)
                self.logger.log_stat("reward", 3.0, 203)
                run.log.side_effect = ValueError("second failure")
                self.logger.log_stat("loss", 4.0, 204)
                self.logger.finish_wandb()
                self.logger.finish_wandb()

                # Reusing the logger must not produce another recovery or summary.
                run.log.side_effect = None
                self.logger.setup_wandb(args, {}, "map", directory)
                self.logger.log_stat("reward", 5.0, 205)
                self.logger.finish_wandb()

        self.assertEqual(run.log.call_count, 205)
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
        service.run = None
        service.init = Mock(side_effect=RuntimeError("initialization failed"))
        args = SimpleNamespace(wandb={"enable": True}, learner="learner")
        with tempfile.TemporaryDirectory() as directory:
            with optional_module("wandb", service):
                self.logger.setup_wandb(args, {}, "map", directory)
            self.assertFalse(self.logger.use_wandb)
            self.assertIsNone(self.logger.wandb)
            run = wandb_run("trial")
            run.log.side_effect = RuntimeError("logging failed")
            run.finish.side_effect = RuntimeError("finish failed")
            service.init = Mock(return_value=run)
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

    def test_resumed_console_windows_do_not_replay_events(self) -> None:
        """Compare Rich output through two restarts before a sparse metric is due.

        Returns:
            None. Missing samples keep their position, epsilon has its own window
            and no prior display value reaches a new history or logging backend.
        """
        for step in range(7):
            loss = float("nan") if step == 4 else float(step)
            self.logger.log_stat("loss", loss, step)
            self.logger.log_stat("epsilon", step / 10, step)
        self.logger.log_stat("score", np.float32(2.5), 1)
        self.logger.log_stat("episode", 7, 7)
        saved = {}
        self.logger.save_console_history(saved)
        self.assertEqual(saved["loss"], [2.0, 3.0, None, 5.0, 6.0])
        self.assertEqual(saved["epsilon"], [0.6])
        self.assertNotIn("episode", saved)

        for step in (8, 9):
            resumed = Logger(self.console_logger)
            sacred = SimpleNamespace(info={}, log_scalar=Mock())
            resumed.setup_sacred(sacred)
            resumed.use_tb = resumed.use_wandb = True
            resumed.tb_logger = Mock()
            resumed._wandb_run = Mock()
            resumed.restore_console_history(json.loads(json.dumps(saved, allow_nan=False)))
            self.assertFalse(resumed.stats)
            self.assertFalse(sacred.info)
            sacred.log_scalar.assert_not_called()
            resumed.tb_logger.assert_not_called()
            resumed._wandb_run.log.assert_not_called()

            tables = []
            for logger in (self.logger, resumed):
                # The first resumed summary has no new metrics at all.
                if step == 9:
                    logger.log_stat("loss", 9.0, step)
                logger.log_stat("episode", step, step)
                self.output.seek(0)
                self.output.truncate(0)
                logger.print_recent_stats()
                tables.append(self.output.getvalue())
            self.assertIn("score", tables[0])
            self.assertEqual(tables[0], tables[1])
            self.assertNotIn("score", resumed.stats)
            self.assertNotIn("score", sacred.info)
            resumed.save_console_history(saved)
            expected = {}
            self.logger.save_console_history(expected)
            self.assertEqual(saved, expected)

    def test_invalid_console_history_is_rejected(self) -> None:
        """Keep unbounded, nonnumeric or invocation-specific rows out of summaries.

        Returns:
            None. Reject malformed values before installing any part of a window.
        """
        for invalid in (
            {"loss": [float("inf")]},
            {"loss": [False]},
            {"loss": [1.0] * 6},
            {"epsilon": [0.2, 0.1]},
            {"episode": [1.0]},
            {"training_time_seconds": [10.0]},
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "console"):
                self.logger.restore_console_history({"valid": [0.1], **invalid})
            saved = {}
            self.logger.save_console_history(saved)
            self.assertFalse(saved)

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
