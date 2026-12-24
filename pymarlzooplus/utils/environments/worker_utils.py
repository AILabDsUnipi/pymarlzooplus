from __future__ import annotations

from concurrent.futures import Future
from multiprocessing.connection import Connection
from queue import Queue
from threading import Thread
from time import monotonic
from typing import Any, Optional, Tuple


class WorkerError(RuntimeError):
    """Identify the environment process and command responsible for a failed rollout.

    Args:
        worker_id: Fixed batch-slot index of the failed environment worker.
        command: Lifecycle or rollout command being processed when failure occurred.
        detail: Remote traceback, process exit information, or timeout explanation.
        transport: Whether pipe I/O failed, rather than a backend/protocol operation.

    Attributes:
        worker_id: Worker index retained independently of the human-readable message.
        command: Operation whose response could not be completed.
        transport: Identifies pipe errors expected during forced shutdown.
    """

    def __init__(
        self,
        worker_id: int,
        command: str,
        detail: str,
        transport: bool = False,
    ) -> None:
        """Store failure context without attempting to pickle a backend exception.

        Args:
            worker_id: Environment's fixed index in the collection batch.
            command: Pending command, or ``idle`` for an unexpected idle-process exit.
            detail: Diagnostic text, including the original traceback when available.
            transport: True for native pipe failures that forced shutdown can cause.

        Returns:
            None: Initializes a normal RuntimeError usable by experiment loggers.
        """
        self.worker_id: int = worker_id
        self.command: str = command
        self.transport: bool = transport
        super().__init__(
            "Environment worker {} failed during {}:\n{}".format(worker_id, command, detail)
        )


class WorkerChannel:
    """Own one parent's ordered pipe I/O while its training thread enforces deadlines.

    Connection.recv can block after receiving only part of a large image message;
    send can also block when a worker stops reading. A single daemon I/O thread per
    process performs both operations. The runner waits on Futures, checks process
    liveness, and terminates failed workers before joining these threads. No model,
    batch mutation, or policy calculation runs on the I/O thread.

    Args:
        connection: Parent endpoint; only this channel performs its pipe I/O.
        worker_id: Fixed worker/batch index used in error reports.
        startup_timeout: Maximum seconds allowed for the initial ready response.

    Attributes:
        pending: Current response Future, or None after its result is consumed.
        command: Pending operation name; None when idle.
        deadline: Absolute monotonic response deadline, measured at submission.
    """

    def __init__(
        self,
        connection: Connection,
        worker_id: int,
        startup_timeout: float,
    ) -> None:
        """Start reading the worker's explicit initialization response.

        Args:
            connection: Parent pipe endpoint owned by the runner.
            worker_id: Stable worker index for diagnostics and thread naming.
            startup_timeout: Positive finite initialization deadline in seconds.

        Returns:
            None: Starts one I/O thread and exposes the initialization Future.
        """
        self.connection: Connection = connection
        self.worker_id: int = worker_id
        self.pending: Optional[Future] = Future()
        self.command: Optional[str] = "initialize"
        self.deadline: float = monotonic() + startup_timeout
        self._requests: Queue[Optional[Tuple[str, Any, Future]]] = Queue()
        self._thread: Thread = Thread(
            target=self._communicate,
            args=(self.pending,),
            name="pymarl-worker-io-{}".format(worker_id),
            daemon=True,
        )
        self._thread.start()

    def _read_reply(self, command: str, future: Future) -> None:
        """Decode one complete response, retaining command identity and remote errors.

        Args:
            command: Operation for which this response is expected.
            future: Result container observed by the parent training thread.

        Returns:
            None: Completes the Future with the command payload and any diagnostic
            from the same reply. Only the runner thread writes to the logger.

        Raises:
            WorkerError: The response is malformed, out of order, or reports failure.
            Exception: Reading or deserializing the pipe payload fails.
        """
        reply = self.connection.recv()
        if not isinstance(reply, dict) or reply.get("command") != command:
            raise WorkerError(self.worker_id, command, "Unexpected worker response")
        if reply.get("error") is not None:
            raise WorkerError(self.worker_id, command, str(reply["error"]))
        if "data" not in reply:
            raise WorkerError(self.worker_id, command, "Worker response has no data field")
        future.set_result((reply["data"], reply.get("print_info")))

    def _communicate(self, future: Future) -> None:
        """Serialize complete request/reply exchanges on this worker's pipe.

        Args:
            future: Initial ready-response Future; later requests supply their own.

        Returns:
            None: Exits after shutdown or the first I/O/remote failure. Every active
            exchange receives a result or exception, even on a broken pipe.
        """
        command = "initialize"
        try:
            self._read_reply(command, future)
            while True:
                request = self._requests.get()
                if request is None:
                    return
                command, data, future = request
                self.connection.send((command, data))
                self._read_reply(command, future)
                if command == "close":
                    return
        except BaseException as error:
            if not future.done():
                failure = (
                    error
                    if isinstance(error, WorkerError)
                    else WorkerError(
                        self.worker_id,
                        command,
                        "{}: {}".format(type(error).__name__, error),
                        transport=True,
                    )
                )
                future.set_exception(failure)

    def send(self, command: str, data: Any, timeout: float) -> None:
        """Submit one operation without blocking on native pipe I/O.

        Args:
            command: Environment lifecycle, observation, or rendering operation.
            data: Pickleable operation payload, such as a joint-action NumPy array.
            timeout: Positive finite seconds allowed from submission to completion.

        Returns:
            None: Creates the response Future and records its absolute deadline.

        Raises:
            RuntimeError: Another response has not yet been consumed.
        """
        if self.pending is not None:
            raise RuntimeError("Consume the previous worker response before sending again")
        self.command = command
        self.deadline = monotonic() + timeout
        self.pending = Future()
        self._requests.put_nowait((command, data, self.pending))

    def take_result(self) -> Tuple[Any, Optional[str]]:
        """Consume an already-completed response without changing its array ownership.

        Returns:
            Tuple: Original command payload and optional diagnostic text. The
            payload can be metadata, observations, transition data, a video
            frame, explicit statistics, or None for acknowledged side effects.

        Raises:
            RuntimeError: No completed response exists.
            WorkerError: The worker or its transport reported an error.
        """
        if self.pending is None or not self.pending.done():
            raise RuntimeError("Worker response is not complete")
        result = self.pending.result()
        self.pending = None
        self.command = None
        return result

    def request_close(self) -> Future:
        """Queue shutdown after any in-flight response, including large image payloads.

        Returns:
            Future: Close acknowledgement, including an environment.close traceback
            on failure. Submission itself never waits for a worker to read the pipe.
        """
        result = Future()
        self._requests.put_nowait(("close", None, result))
        return result

    def stop(self) -> None:
        """Wake an idle I/O thread once the owned process has exited.

        Returns:
            None: Queues a local sentinel. Busy I/O is released by worker termination
            and pipe closure; it never relies on cancellation of a running Future.
        """
        self._requests.put_nowait(None)

    def join(self, timeout: float) -> bool:
        """Wait a bounded time for the pipe-I/O thread to exit.

        Args:
            timeout: Maximum seconds remaining in the group's thread-cleanup budget.

        Returns:
            bool: True if the thread has exited; False if cleanup is incomplete.
        """
        self._thread.join(timeout=max(0.0, timeout))
        return not self._thread.is_alive()
