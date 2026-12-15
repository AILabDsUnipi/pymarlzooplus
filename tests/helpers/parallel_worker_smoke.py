from __future__ import annotations

import json
import os
import signal
import struct
import sys
import threading
import time
from multiprocessing import active_children, get_context
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np
import torch

from pymarlzooplus.envs import REGISTRY
from pymarlzooplus.runners import parallel_runner as runner_module
from pymarlzooplus.runners.parallel_runner import CloudpickleWrapper, ParallelRunner
from pymarlzooplus.utils.image_encoder_utils import ImageEncoder
from pymarlzooplus.utils.worker_utils import WorkerError
from tests.helpers.component_helpers import (
    Logger,
    make_case,
    policy_parameters,
    seed_everything,
    train_case,
)
from tests.components.test_prioritized_replay import OneHot
from tests.runners.test_runners import ContractEnvironment


class FaultEnvironment(ContractEnvironment):
    """Use deterministic transitions and actual process-local failures for lifecycle tests.

    Args:
        seed: Worker index and deterministic observation identity.
        mode: Operation/failure scenario, or healthy for normal rollouts.
        output: Directory for per-worker initialization and close evidence.
        time_limit: Preserve the existing fixture's terminal/truncation selection.
    """

    def __init__(
        self,
        seed: int,
        mode: str,
        output: str,
        time_limit: bool = False,
    ) -> None:
        """Record process identity and CPU thread count before backend initialization.

        Args:
            seed: Stable worker index, propagated into policy observations.
            mode: Fault to inject at a documented worker operation.
            output: Existing evidence directory shared with the parent test.
            time_limit: Whether normal episode endings remain bootstrappable.

        Returns:
            None: Creates the same state/action contract as ContractEnvironment.
        """
        self.seed = seed
        self.mode: str = mode
        self.output: Path = Path(output)
        (self.output / "started-{}.txt".format(seed)).write_text(str(os.getpid()))
        (self.output / "threads-{}.json".format(seed)).write_text(
            json.dumps({"initialization": torch.get_num_threads()}),
            encoding="utf-8",
        )
        if mode == "startup_hang" and seed == 1:
            time.sleep(120)
        self._fault("initialize")
        super().__init__(seed, time_limit)

    def _fault(self, command: str) -> None:
        """Inject errors only in the selected process while preserving other workers.

        Args:
            command: Backend operation currently being executed.

        Returns:
            None: Normal commands proceed; injected hangs/exits intentionally never return.

        Raises:
            ValueError: The selected operation is configured to report a remote traceback.
        """
        target = 0 if self.mode in ("render", "save_replay", "close") else 1
        if self.mode == command and self.seed == target:
            raise ValueError("injected {} failure".format(command))
        if command == "step":
            if self.mode == "exit" and self.seed == 1:
                os._exit(23)
            if self.mode in ("hang", "ignore_term") and self.seed == 1:
                if self.mode == "ignore_term" and os.name == "posix":
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                (self.output / "entered-hang.txt").write_text("step")
                time.sleep(120)
            if self.mode == "mixed":
                if self.seed == 0:
                    time.sleep(120)
                raise ValueError("injected step failure")
            if self.mode == "healthy" and self.seed == 0:
                # The later batch slot finishes first. Collection must retain slot
                # ordering even though I/O completion order differs.
                time.sleep(0.03)

    def reset(self) -> None:
        """Reset the real fixture state or inject a worker-local reset exception.

        Returns:
            None: Resets timestep on successful commands.
        """
        self._fault("reset")
        super().reset()

    def step(self, actions: Sequence[int]) -> Tuple[float, bool, Dict[str, bool]]:
        """Run the deterministic action/transition contract after any injected fault.

        Args:
            actions: Two CPU action indices; unavailable actions still fail the test.

        Returns:
            Tuple: Unit reward, per-worker episode ending, and time-limit metadata.
        """
        self._fault("step")
        return super().step(actions)

    def get_env_info(self) -> Dict[str, int]:
        """Exercise metadata errors during the explicit startup handshake.

        Returns:
            Dict[str, int]: Original fixture dimensions and episode limit.
        """
        self._fault("get_env_info")
        return super().get_env_info()

    def get_print_info(self) -> None:
        """Exercise diagnostics errors during startup and rollout requests.

        Returns:
            None: Healthy fixtures have no optional diagnostic text.
        """
        self._fault("get_print_info")
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Exercise the post-rollout statistics request/reply path.

        Returns:
            Dict[str, Any]: Diagnostic RGB array exercising complete large pipe replies,
            plus the actual worker-local PyTorch CPU thread count during operation.
        """
        self._fault("get_stats")
        # This payload exceeds typical pipe buffers. It exercises normal complete
        # transfers as well as the partial-message failure test below.
        frame = np.arange(512 * 512 * 3, dtype=np.uint32).astype(np.uint8).reshape(512, 512, 3)
        return {"frame": frame, "torch_num_threads": torch.get_num_threads()}

    def render(self) -> None:
        """Exercise acknowledgement of rendering and its remote exceptions.

        Returns:
            None: No graphical surface is needed for protocol fault injection.
        """
        self._fault("render")

    def save_replay(self) -> None:
        """Persist a marker before returning a replay acknowledgement.

        Returns:
            None: A successful parent call must observe the marker immediately.
        """
        self._fault("save_replay")
        (self.output / "replay.txt").write_text("saved")

    def close(self) -> None:
        """Record backend cleanup once, including exceptions in the close operation.

        Returns:
            None: Releases the controlled backend's logical resources.
        """
        marker = self.output / "closed-{}.txt".format(self.seed)
        assert not marker.exists(), "backend close called more than once"
        marker.write_text("closing")
        if self.mode == "close_hang" and self.seed == 1:
            time.sleep(120)
        self._fault("close")
        super().close()
        marker.write_text("closed")


def transport_worker(
    remote: Connection,
    env_fn: CloudpickleWrapper,
    image_encoder: Optional[ImageEncoder],
    worker_torch_num_threads: int,
) -> None:
    """Exercise actual full-pipe writes and incomplete framed reads in the parent.

    Args:
        remote: Real child pipe endpoint supplied by production startup.
        env_fn: FaultEnvironment factory carrying the transport scenario.
        image_encoder: Unused production entry-point argument; no model is mocked.
        worker_torch_num_threads: Positive CPU thread limit passed by production startup.

    Returns:
        None: Echo mode acknowledges complete arrays; the other modes deliberately
        require the parent's timeout and process cleanup. Partial-frame injection
        uses the POSIX Connection framing used by the Ubuntu compatibility matrix.
    """
    torch.set_num_threads(worker_torch_num_threads)
    env = env_fn.x()
    try:
        ready = {"env_info": env.get_env_info(), "print_info": None}
        remote.send({"command": "initialize", "data": ready, "error": None})
        if env.mode == "blocked_send" and env.seed == 1:
            time.sleep(120)
        while True:
            command, data = remote.recv()
            if env.mode == "partial_reply" and command == "step" and env.seed == 1:
                # Announce a large payload but supply only its beginning. poll/wait
                # reports readability here, although a direct recv would stay blocked.
                os.write(remote.fileno(), struct.pack("!i", 1024 * 1024) + b"partial")
                time.sleep(120)
            remote.send({"command": command, "data": data, "error": None})
            if command == "close":
                return
    finally:
        env.close()
        remote.close()


def configured_runner(
    mode: str,
    output: Path,
    algorithm: str = "qmix",
) -> Tuple[Any, ParallelRunner]:
    """Prepare real controller/learner components and an inspectable uninitialized runner.

    Args:
        mode: Fault scenario or healthy rollout selection.
        output: Dedicated per-scenario evidence directory.
        algorithm: Existing algorithm catalog entry for successful learning checks.

    Returns:
        Tuple: Component fixture and runner allocated before __init__, allowing tests
        to inspect owned resources even when construction fails part way through.
    """
    output.mkdir(parents=True, exist_ok=True)
    case = make_case(algorithm, batch_size_run=2, batch_size=2, render=True)
    case.args.env = "worker_fault_fixture"
    case.args.env_args = dict(
        seed=0,
        mode=mode,
        output=str(output),
        time_limit=algorithm in ("mat_dec", "commformer"),
    )
    case.args.test_nepisode = 2
    case.args.worker_startup_timeout = 60.0
    case.args.worker_response_timeout = 10.0
    # Fault cases use a short grace period to exercise escalation. Successful
    # processes retain the production budget for native interpreter finalization.
    case.args.worker_shutdown_timeout = 5.0 if mode == "healthy" else 0.5
    return case, ParallelRunner.__new__(ParallelRunner)


def setup_runner(case: Any, runner: ParallelRunner) -> None:
    """Bind the real schema/controller/explorer after the startup handshake.

    Args:
        case: Heterogeneous algorithm fixture containing args, batch, models, and learner.
        runner: Initialized production runner with live environment processes.

    Returns:
        None: Installs the original EpisodeBatch schema and real algorithm components.
    """
    scheme = {
        key: value
        for key, value in case.batch.scheme.items()
        if key not in ("filled", "actions_onehot")
    }
    runner.setup(
        scheme,
        {"agents": case.args.n_agents},
        {"actions": ("actions_onehot", [OneHot(case.args.n_actions)])},
        case.mac,
        case.explorer,
    )


def assert_closed(runner: ParallelRunner) -> None:
    """Verify native processes, pipe endpoints, and parent I/O threads are all released.

    Args:
        runner: Fully or partially initialized runner after explicit/error cleanup.

    Returns:
        None: Assertions fail on surviving resources or a non-idempotent second close.
    """
    runner.close_env()
    assert all(not process.is_alive() for process in runner.ps)
    assert all(connection.closed for connection in (*runner.parent_conns, *runner.worker_conns))
    assert all(channel.join(0) for channel in runner._channels)
    assert not [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("pymarl-worker-io-")
    ]
    assert not active_children(), active_children()


def fault_scenario(mode: str, root: Path) -> Dict[str, object]:
    """Require bounded, contextual errors from real failing and unresponsive processes.

    Args:
        mode: Initialization, operation, transport, process-exit, or interruption fault.
        root: Evidence root for initialized/closed backend markers.

    Returns:
        Dict: Failure context, elapsed operation time, and verified cleanup status.
    """
    output = root / mode
    case, runner = configured_runner(mode, output)
    context = get_context("spawn")
    created = []

    def process_factory(**kwargs: Any) -> Any:
        """Fail the second Process.start after an earlier real process has started.

        Args:
            kwargs: Production Process constructor arguments forwarded unchanged.

        Returns:
            Any: Real SpawnProcess, with only the deliberate second start replaced.
        """
        process = context.Process(**kwargs)
        created.append(process)
        if mode == "partial_start" and len(created) == 2:
            def failing_start() -> None:
                """Model failure before the second child is launched.

                Returns:
                    None: Always raises the injected startup error.
                """
                raise RuntimeError("injected process start failure")
            process.start = failing_start
        return process

    factory_context = SimpleNamespace(Process=process_factory, Pipe=context.Pipe)
    entry = (transport_worker if mode in ("partial_reply", "blocked_send")
             else runner_module.env_worker)
    if mode == "startup_hang":
        case.args.worker_startup_timeout = 10.0
    error_text = ""
    started = time.monotonic()
    with mock.patch.dict(REGISTRY, {case.args.env: FaultEnvironment}), \
            mock.patch.object(runner_module, "get_context", return_value=factory_context), \
            mock.patch.object(runner_module, "env_worker", entry):
        try:
            runner.__init__(case.args, Logger())
            setup_runner(case, runner)
            started = time.monotonic()
            if mode in ("hang", "ignore_term", "partial_reply", "blocked_send"):
                runner.worker_response_timeout = 0.75
            if mode == "idle_kill":
                runner.ps[1].kill()
                runner.ps[1].join(timeout=5)
                runner.reset()
            elif mode == "parent_eof":
                runner.parent_conns[1].close()
                runner._send(1, "reset")
                runner._receive(1)
            elif mode == "interrupt":
                runner._send(0, "reset")
                with mock.patch.object(runner, "_check_workers", side_effect=KeyboardInterrupt):
                    runner._receive(0)
            elif mode == "save_replay":
                runner.save_replay()
            elif mode in ("close", "close_hang"):
                runner.close_env()
            elif mode in ("partial_reply", "blocked_send"):
                payload = np.zeros(8 * 1024 * 1024, dtype=np.uint8)
                runner._send(1, "step", payload)
                runner._receive(1)
            else:
                runner.run(test_mode=mode == "render")
        except (WorkerError, KeyboardInterrupt, RuntimeError) as error:
            error_text = str(error) or type(error).__name__
        else:
            if mode != "close_hang":
                raise AssertionError("Expected worker failure for " + mode)
            error_text = "Unresponsive backend was forcibly stopped during bounded shutdown"
        finally:
            # Even an unexpected assertion must not leave the test's children alive.
            runner.close_env()
    elapsed = time.monotonic() - started
    assert_closed(runner)
    assert elapsed < (
        20.0
        if mode in ("startup_hang", "initialize", "get_env_info", "get_print_info", "partial_start")
        else 8.0
    ), elapsed
    if mode in (
        "initialize",
        "get_env_info",
        "get_print_info",
        "reset",
        "step",
        "render",
        "save_replay",
        "get_stats",
        "close",
        "mixed",
    ):
        command = "step" if mode == "mixed" else mode
        assert "injected {} failure".format(command) in error_text, error_text
        assert "Traceback" in error_text and "ValueError" in error_text, error_text
        assert "worker 0" in error_text if mode in ("render", "save_replay", "close") \
            else "worker 1" in error_text, error_text
    if mode in ("hang", "ignore_term", "partial_reply", "blocked_send", "startup_hang"):
        assert "timed out" in error_text, error_text
    if mode == "ignore_term" and os.name == "posix":
        assert runner.ps[1].exitcode == -signal.SIGKILL, runner.ps[1].exitcode
    if mode == "exit":
        assert "23" in error_text, error_text
    if mode in ("reset", "step", "render", "save_replay", "get_stats", "close"):
        for index in range(2):
            expected = "closing" if mode == "close" and index == 0 else "closed"
            assert (output / "closed-{}.txt".format(index)).read_text() == expected
    return {
        "scenario": mode,
        "error": error_text,
        "elapsed": elapsed,
        "processes": len(runner.ps),
        "resources_closed": True,
    }


def healthy_scenario(algorithm: str, root: Path) -> Dict[str, object]:
    """Check independent thread limits with real rollouts, masks, and optimizer updates.

    Args:
        algorithm: QMIX, MAVEN, EOI, HAPPO, MAT, or CommFormer configuration name.
        root: Root for thread-count, replay-acknowledgement, and backend-close evidence.

    Returns:
        Dict: Verified collection, evaluation accounting, weight updates, and independent
        parent/worker thread counts during initialization and subsequent operations.
    """
    seed_everything()
    output = root / algorithm
    case, runner = configured_runner("healthy", output, algorithm)
    worker_threads = 1 if algorithm == "qmix" else 2
    if algorithm != "qmix":
        case.args.worker_torch_num_threads = worker_threads
    # QMIX retains the value loaded from default.yaml; other cases override it explicitly.
    assert case.args.worker_torch_num_threads == worker_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(3)
    with mock.patch.dict(REGISTRY, {case.args.env: FaultEnvironment}):
        try:
            runner.__init__(case.args, Logger())
            assert torch.get_num_threads() == 3
            for index in range(2):
                started = json.loads((output / "threads-{}.json".format(index)).read_text())
                assert started["initialization"] == worker_threads, started
            setup_runner(case, runner)
            batch, returns = runner.run()
            assert returns == [2.0, 4.0] and runner.t_env == 6
            assert batch["filled"].sum(dim=1).flatten().tolist() == [3, 5]
            for index, length in enumerate((2, 4)):
                assert batch["obs"][index, length, :, 0].tolist() == [length, length]
                assert batch["obs"][index, :length + 1, :, 2].eq(index).all()
            expected_terminal = 0 if case.args.env_args["time_limit"] else 2
            assert batch["terminated"].sum().item() == expected_terminal
            for name in case.args.extra_in_buffer:
                assert torch.isfinite(batch[name]).all(), name
            # HAPPO's public controller delegates collection to independently trained
            # per-agent policies; its template weights are intentionally unchanged.
            # Use the same live-policy selection as the algorithm contract suite.
            parameters = policy_parameters(case)
            before = [parameter.detach().clone() for parameter in parameters]
            case.batch = batch
            train_case(case)
            parameters = policy_parameters(case)
            assert all(torch.isfinite(parameter).all() for parameter in parameters)
            assert any(not torch.equal(old, new) for old, new in zip(before, parameters))
            gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
            assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
            _, evaluation_returns = runner.run(test_mode=True)
            assert evaluation_returns == [2.0, 4.0] and runner.t_env == 6
            runner.save_replay()
            assert (output / "replay.txt").read_text() == "saved"
            # Large, valid array replies must complete before timeout and retain bytes.
            expected = np.arange(512 * 512 * 3, dtype=np.uint32).astype(np.uint8)
            expected = expected.reshape(512, 512, 3)
            for index in range(2):
                runner._send(index, "get_stats")
                statistics = runner._receive(index)
                np.testing.assert_array_equal(statistics["frame"], expected)
                assert statistics["torch_num_threads"] == worker_threads, statistics
            assert torch.get_num_threads() == 3
        finally:
            try:
                runner.close_env()
            finally:
                torch.set_num_threads(previous_threads)
    assert_closed(runner)
    assert all(process.exitcode == 0 for process in runner.ps)
    assert all(
        (output / "closed-{}.txt".format(index)).read_text() == "closed"
        for index in range(2)
    )
    return {
        "algorithm": algorithm,
        "returns": returns,
        "t_env": runner.t_env,
        "parameters_updated": True,
        "resources_closed": True,
        "parent_torch_num_threads": 3,
        "worker_torch_num_threads": worker_threads,
    }


def invalid_worker_settings(root: Path) -> List[Dict[str, object]]:
    """Reject invalid or missing worker settings before allocating native resources.

    Args:
        root: Dedicated evidence directory; rejected constructors must leave no worker
            initialization markers here.

    Returns:
        List[Dict[str, object]]: Reports for nine invalid thread counts and four missing
        required fields. Every rejected constructor supports repeated resource cleanup.

    Raises:
        AssertionError: Validation occurs too late, leaks resources, changes the parent's
            thread count, or omits the offending configuration key from its error.
    """
    case, _ = configured_runner("healthy", root)
    parent_threads = torch.get_num_threads()
    report: List[Dict[str, object]] = []
    for value in (0, -1, True, False, 1.0, 1.5, "2", None, float("inf")):
        case.args.worker_torch_num_threads = value
        runner = ParallelRunner.__new__(ParallelRunner)
        with mock.patch.dict(REGISTRY, {case.args.env: FaultEnvironment}), mock.patch.object(
            runner_module,
            "get_context",
            side_effect=AssertionError("Invalid thread count reached process creation"),
        ):
            try:
                runner.__init__(case.args, Logger())
            except ValueError as error:
                assert "worker_torch_num_threads" in str(error), error
            else:
                raise AssertionError("Accepted invalid thread count: {!r}".format(value))
        assert not runner.ps and not runner.parent_conns and not runner.worker_conns
        assert not runner._channels
        assert_closed(runner)
        assert torch.get_num_threads() == parent_threads
        report.append({"value": repr(value), "error": "ValueError", "resources_closed": True})

    case.args.worker_torch_num_threads = 1
    for name in (
        "worker_startup_timeout",
        "worker_response_timeout",
        "worker_shutdown_timeout",
        "worker_torch_num_threads",
    ):
        # Deliberately omit one declared setting to reproduce an incomplete direct caller.
        incomplete = SimpleNamespace(**vars(case.args))
        delattr(incomplete, name)
        runner = ParallelRunner.__new__(ParallelRunner)
        with mock.patch.dict(REGISTRY, {case.args.env: FaultEnvironment}), mock.patch.object(
            runner_module,
            "get_context",
            side_effect=AssertionError("Missing worker setting reached process creation"),
        ):
            try:
                runner.__init__(incomplete, Logger())
            except AttributeError as error:
                assert name in str(error), error
            else:
                raise AssertionError("Accepted missing worker setting: " + name)
        assert not runner.ps and not runner.parent_conns and not runner.worker_conns
        assert not runner._channels
        assert_closed(runner)
        assert torch.get_num_threads() == parent_threads
        report.append({"missing": name, "error": "AttributeError", "resources_closed": True})

    assert not list(root.glob("started-*.txt"))
    return report


def main(group: str, output: Path) -> None:
    """Run a bounded child-process regression group and persist its complete report.

    Args:
        group: Fault injection, successful rollout/learning, or thread-validation group.
        output: Dedicated evidence directory retained by CI.

    Returns:
        None: Writes and prints JSON only after every requested assertion succeeds.
    """
    output.mkdir(parents=True, exist_ok=True)
    if group == "faults":
        modes = [
            "initialize",
            "get_env_info",
            "get_print_info",
            "partial_start",
            "reset",
            "step",
            "render",
            "save_replay",
            "get_stats",
            "close",
            "exit",
            "idle_kill",
            "parent_eof",
            "hang",
            "ignore_term",
            "mixed",
            "interrupt",
            "startup_hang",
            "close_hang",
            "blocked_send",
        ]
        if os.name == "posix":
            modes.append("partial_reply")
        report = []
        for mode in modes:
            print("FAULT " + mode, flush=True)
            report.append(fault_scenario(mode, output))
            (output / "verification.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
    elif group == "threads":
        report = invalid_worker_settings(output)
    else:
        report = []
        for name in ("qmix", "maven", "eoi", "happo", "mat_dec", "commformer"):
            print("ROLLOUT " + name, flush=True)
            report.append(healthy_scenario(name, output))
            (output / "verification.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
    (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
