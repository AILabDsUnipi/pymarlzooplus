from __future__ import annotations

import datetime
import math
import sys
import traceback
import warnings
from concurrent.futures import TimeoutError as FutureTimeout
from functools import partial
from multiprocessing.connection import Connection
from time import monotonic
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch as th
from torch.multiprocessing import get_context

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.envs import REGISTRY as env_REGISTRY
from pymarlzooplus.runners.episode_stats import log_episode_stats
from pymarlzooplus.utils.environments.env_utils import check_env_installation
from pymarlzooplus.utils.environments.worker_utils import WorkerChannel, WorkerError
from pymarlzooplus.utils.learning.exploration_utils import make_explorer_hooks
from pymarlzooplus.utils.media.image_encoder_utils import ImageEncoder
from pymarlzooplus.utils.runtime import checkpoint_rng
from pymarlzooplus.utils.runtime.config_utils import resolve_image_encoding
from pymarlzooplus.utils.runtime.evaluation import evaluation_batch_count
from pymarlzooplus.utils.torch_utils import to_cuda, validate_torch_num_threads

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

    from pymarlzooplus.components.data_processing.transforms import Transform
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
    from pymarlzooplus.modules.explorers.cds_explorer import cdsExplorer
    from pymarlzooplus.modules.explorers.eoi_explorer import eoiExplorer
    from pymarlzooplus.modules.explorers.ices_explorer import icesExplorer
    from pymarlzooplus.modules.explorers.maven_explorer import mavenExplorer
    from pymarlzooplus.utils.logger_utils import Logger
    from pymarlzooplus.utils.media.recording import FrameSink


def _worker_seeds(experiment_seed: int, count: int) -> List[int]:
    """Derive reproducible environment seeds without drawing from the learner's RNG.

    Args:
        experiment_seed: Resolved experiment seed, shared across algorithm comparisons.
        count: Number of parallel environment slots.

    Returns:
        List[int]: Distinct unsigned 32-bit values as Python integers, in slot order.
        Increasing the worker count preserves the existing prefix.

    Raises:
        ValueError: More unique worker seeds are requested than fit in uint32.
    """
    if count > 2**32:
        raise ValueError("Cannot assign more than 2**32 distinct environment seeds")
    root = np.random.SeedSequence(experiment_seed)
    # Legacy environments such as MPE accept only a single uint32. If two children
    # reduce to the same integer, keep the first and draw another in spawn order.
    seeds: Dict[int, None] = {}
    while len(seeds) < count:
        for child in root.spawn(count - len(seeds)):
            seeds[int(child.generate_state(1, dtype=np.uint32)[0])] = None
    return list(seeds)


# Based (very) heavily on SubprocVecEnv from OpenAI Baselines
# https://github.com/openai/baselines/blob/master/baselines/common/vec_env/subproc_vec_env.py
class ParallelRunner:
    """Collect one episode per subprocess into fixed episode-batch slots.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
        shared_encoder: Optional frozen PettingZoo encoder from the training runner.
            Both runners retain it until their own workers have stopped.
    """

    def __init__(
        self,
        args: SimpleNamespace,
        logger: Logger,
        *,
        shared_encoder: Optional[ImageEncoder] = None,
    ) -> None:
        """Create environment workers, communication pipes, and optional shared image encoding.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.
            shared_encoder: Already shared, frozen encoder for periodic evaluation.
                Training and evaluation have the same preprocessing settings.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AttributeError: Required worker settings are missing from the resolved arguments.
            ValueError: A worker timeout, batch size, CPU thread count or image mode is invalid.
                Thread counts are validated before creating processes or image encoders.
        """

        # Check if the requirements for the selected environment are installed
        check_env_installation(args.env, env_REGISTRY, logger)

        self.preprocess = None
        self.groups = None
        self.scheme = None
        self.new_batch = None
        self.batch = None
        self.env_steps_this_run = None
        self.mac = None
        self.explorer = None
        if args.explorer == "maven":  # MAVEN uses a noise vector which augments the observation
            self.noise = None

        self.args = args
        self.logger = logger
        self.batch_size = self.args.batch_size_run
        self.parent_conns: List[Connection] = []
        self.worker_conns: List[Connection] = []
        self.ps: List[BaseProcess] = []
        self._channels: List[WorkerChannel] = []
        self._closed: bool = False
        self._resources_closed: bool = False
        # Defaults belong to configuration loading. Direct runner callers must provide
        # the same explicit fields before any subprocess or image encoder is created.
        self.worker_startup_timeout: float = self._timeout(
            args.worker_startup_timeout,
            "worker_startup_timeout",
        )
        self.worker_response_timeout: float = self._timeout(
            args.worker_response_timeout,
            "worker_response_timeout",
        )
        self.worker_shutdown_timeout: float = self._timeout(
            args.worker_shutdown_timeout,
            "worker_shutdown_timeout",
        )
        self.worker_torch_num_threads: int = validate_torch_num_threads(
            args.worker_torch_num_threads,
            "worker_torch_num_threads",
        )
        if self.batch_size < 1:
            raise ValueError("batch_size_run must be positive")
        # A local spawn context supports CUDA and consistent pipe ownership without
        # changing the application's global multiprocessing start method.
        context = get_context("spawn")

        # Direct callers can bypass training startup. Resolve sharing before
        # allocating a frozen encoder or copying the settings into each worker.
        if self.args.env == "pettingzoo":
            resolve_image_encoding(self.args.env_args, self.batch_size, self.logger.console_logger)

        # Spawn drops the parent's process arguments after start. Keep the original
        # CUDA tensors alive until every consumer of the shared encoder has exited.
        self.image_encoder: Optional[ImageEncoder] = None
        if (
            self.args.env == "pettingzoo"
            and self.args.env_args["centralized_image_encoding"] is True
        ):
            # Windows spawn cannot share CUDA tensors between processes. Only
            # the shared frozen encoder falls back, leaving the learner on CUDA.
            if sys.platform == "win32" and self.args.env_args["image_encoder_use_cuda"]:
                self.args.env_args["image_encoder_use_cuda"] = False
                self.logger.console_logger.warning(
                    "Using CPU for the shared image encoder on Windows. "
                    "Disable centralized_image_encoding for per-worker CUDA encoders."
                )
            # Both pools read the same frozen weights. Keep the environment
            # instances separate without allocating a second model on the GPU.
            self.image_encoder = shared_encoder
            if self.image_encoder is None:
                image_encoder_args = [
                    "parallel_runner",
                    self.args.env_args["centralized_image_encoding"],
                    self.args.env_args["trainable_cnn"],
                    self.args.env_args["image_encoder"],
                    self.args.env_args["image_encoder_batch_size"],
                    self.args.env_args["image_encoder_use_cuda"],
                ]
                self.image_encoder = ImageEncoder(*image_encoder_args)
                self.image_encoder.share_memory()
                self.logger.console_logger.info(self.image_encoder.print_info)
            self.args.env_args["given_observation_space"] = self.image_encoder.observation_space

        # ---------------- Worker creation and readiness ---------------- #
        try:
            env_fn = env_REGISTRY[self.args.env]
            # Adding the slot to the seed overlaps streams for consecutive experiments
            # and overflows the maximum MPE seed. Spawn from the unmodified root instead.
            self.worker_seeds = _worker_seeds(self.args.env_args["seed"], self.batch_size)
            for index, seed in enumerate(self.worker_seeds):
                parent_conn, worker_conn = context.Pipe()
                self.parent_conns.append(parent_conn)
                self.worker_conns.append(worker_conn)
                env_arg = self.args.env_args.copy()
                if self.args.env == "pettingzoo" and self.args.name == "updet":
                    env_arg["collect_entities"] = True
                env_arg["seed"] = seed
                process = context.Process(
                    target=env_worker,
                    args=(
                        worker_conn,
                        CloudpickleWrapper(partial(env_fn, **env_arg)),
                        self.image_encoder,
                        self.worker_torch_num_threads,
                    ),
                    daemon=True,
                )
                process.start()
                self.ps.append(process)
                # The child has its own handle after spawn. Keeping this copy open
                # would suppress EOF when that child crashes or closes its endpoint.
                worker_conn.close()
                self._channels.append(
                    WorkerChannel(parent_conn, index, self.worker_startup_timeout)
                )
            ready = [self._receive(index) for index in range(self.batch_size)]
            self.env_info = ready[0]["env_info"]
            self.episode_limit = self.env_info["episode_limit"]
            self.observation_fields = ("state", "avail_actions", "obs")
            if "updet_boxes" in self.env_info:
                self.observation_fields += ("updet_boxes",)
            print_info = ready[0]["print_info"]
            if print_info != "None" and print_info is not None:
                self.logger.console_logger.info(print_info)
        except BaseException:
            # run_sequential cannot enter its finally block until this constructor
            # returns. Partially created worker groups therefore clean up here.
            self._abort_workers()
            raise
        # -------------- End Worker creation and readiness -------------- #

        self.t = 0
        self.t_env = 0
        self.train_returns: List[float] = []
        self.test_returns: List[float] = []
        self.train_lengths: List[int] = []
        self.test_lengths: List[int] = []
        self.train_stats: Dict[str, float] = {}
        self.test_stats: Dict[str, float] = {}
        # Match the episode runner even for intervals longer than the run.
        self.log_train_stats_t: Optional[int] = None

    @staticmethod
    def _timeout(raw: Union[int, float, str], name: str) -> float:
        """Validate a finite positive worker budget before any process starts.

        Args:
            raw: Configured duration in seconds, supplied explicitly by the caller.
            name: Configuration field naming the initialization, response, or close budget.

        Returns:
            float: Deadline duration in seconds; None, infinity, and zero are rejected.

        Raises:
            ValueError: The supplied value does not define a finite positive duration.
        """
        try:
            value = float(raw)
        except (ValueError, TypeError) as error:
            raise ValueError("{} must be a positive finite number".format(name)) from error
        if isinstance(raw, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError("{} must be a positive finite number".format(name))
        return value

    def _abort_workers(self, primary: Optional[BaseException] = None) -> None:
        """Clean up after a primary failure without replacing its diagnostic traceback.

        Args:
            primary: Original failure, optionally augmented with the worker's exit code.

        Returns:
            None: Secondary cleanup failures are reported while the caller reraises
            the original worker, controller, or interruption exception.
        """
        try:
            self.close_env()
        except BaseException as error:
            warnings.warn("Parallel worker cleanup failed: {}".format(error), RuntimeWarning)
        if isinstance(primary, WorkerError) and 0 <= primary.worker_id < len(self.ps):
            code = self.ps[primary.worker_id].exitcode
            primary.args = ("{}\nWorker exit code after cleanup: {}".format(primary, code),)

    def _check_workers(self) -> None:
        """Detect failures in any worker, including one later in batch order.

        Returns:
            None: All owned workers are alive and have no completed error response.

        Raises:
            WorkerError: A remote operation failed or a process exited unexpectedly.
        """
        for index, (process, channel) in enumerate(zip(self.ps, self._channels)):
            pending = channel.pending
            alive = process.is_alive()
            if not alive and pending is not None and not pending.done():
                # Let the I/O thread collect an already-sent traceback before falling
                # back to the exit code. This wait is bounded even for a partial frame.
                try:
                    pending.result(timeout=0.05)
                except FutureTimeout:
                    pass
                except WorkerError:
                    pass

            if pending is not None and pending.done() and pending.exception() is not None:
                raise pending.exception()
            if not alive:
                raise WorkerError(
                    index,
                    channel.command or "idle",
                    "Process exited with code {}".format(process.exitcode),
                )

    def _send(self, index: int, command: str, data: Any = None) -> None:
        """Submit an ordered worker operation without waiting on the pipe itself.

        Args:
            index: Fixed worker/batch index.
            command: Operation whose reply will be consumed through _receive.
            data: Command-specific payload, including joint actions for step.

        Returns:
            None: Starts the response deadline at submission, not at sequential receipt.

        Raises:
            Exception: Worker/protocol failure; all owned workers are cleaned up first.
        """
        try:
            if self._closed:
                raise RuntimeError("ParallelRunner is closed")
            self._check_workers()
            self._channels[index].send(command, data, self.worker_response_timeout)
        except BaseException as error:
            self._abort_workers(error)
            raise

    def _receive(self, index: int) -> Any:
        """Wait for a complete response while monitoring all workers and its deadline.

        Log optional diagnostics on the runner thread in receive order. They travel
        separately from the command payload so frames and replay fields stay intact.

        Args:
            index: Original worker index; response completion order never reorders batches.

        Returns:
            Any: Operation-specific metadata, observations, transition data, or acknowledgement.

        Raises:
            WorkerError: Remote error, unexpected exit, or exceeded response deadline.
            Exception: Interruption/protocol failure; owned workers are cleaned up first.
        """
        try:
            if self._closed:
                raise RuntimeError("ParallelRunner is closed")
            channel = self._channels[index]
            while True:
                self._check_workers()
                if channel.pending is None:
                    raise RuntimeError("No response is pending for worker {}".format(index))
                if channel.pending.done():
                    data, print_info = channel.take_result()
                    if print_info is not None:
                        self.logger.console_logger.info(print_info)
                    return data
                remaining = channel.deadline - monotonic()
                if remaining <= 0:
                    raise WorkerError(index, channel.command or "idle", "Response timed out")
                try:
                    channel.pending.result(timeout=min(remaining, 0.05))
                except FutureTimeout:
                    continue
        except BaseException as error:
            self._abort_workers(error)
            raise

    def setup(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        preprocess: Dict[str, Tuple[str, Sequence[Transform]]],
        mac: Union[basicController, nonSharedController, maddpgController],
        explorer: Optional[Union[eoiExplorer, icesExplorer, mavenExplorer, cdsExplorer]],
    ) -> None:
        """Bind the batch schema, controller, and optional explorer after environment discovery.

        The batch factory allocates episode_limit + 1 time positions. Network and
        learner construction happens in ``run_sequential``; setup reuses those same
        objects for collection rather than constructing independent policies.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            preprocess (Dict[str, Tuple[str, Sequence[Transform]]]): Mapping from source fields
                to a derived field name and the transforms applied when the source is written.
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            explorer (Optional[Union[eoiExplorer, icesExplorer, mavenExplorer, cdsExplorer]]): Optional
                exploration component that supplies intrinsic rewards, episode latents, or
                action modifications.

        Returns:
            None: No value is returned.
        """
        self.new_batch = partial(
            EpisodeBatch,
            scheme,
            groups,
            self.batch_size,
            self.episode_limit + 1,
            preprocess=preprocess,
            device=self.args.device,
        )
        self.mac = mac
        self.explorer = explorer
        self.explorer_hooks = make_explorer_hooks(self.args.explorer, explorer)
        self.scheme = scheme
        self.groups = groups
        self.preprocess = preprocess

    def get_env_info(self) -> Dict[str, Any]:
        """Return environment dimensions and episode limits used to construct the batch scheme.

        Returns:
            Dict[str, Any]: Environment dimensions, agent/action counts, and episode limit used
                to allocate rollout tensors.
        """
        return self.env_info

    def capture_rng(self) -> Dict[str, Any]:
        """Collect training worker streams in stable rollout row order.

        Returns:
            JSON-compatible state from every idle worker. Keep process streams
            as well as environment generators since simulators can use either.
        """
        for index in range(self.batch_size):
            self._send(index, "get_rng", self.args.env)
        workers = [self._receive(index) for index in range(self.batch_size)]
        return {"runner": "parallel", "workers": workers}

    def restore_rng(self, state: Dict[str, Any]) -> None:
        """Restore each training worker before the next batched reset.

        Args:
            state: Parallel snapshot with one entry per rollout row.

        Returns:
            None. All workers acknowledge restoration through the same bounded
            channels used for rollout commands.

        Raises:
            ValueError: There is no one-to-one mapping from saved workers.
            WorkerError: A worker rejected its snapshot or failed to respond.
        """
        if not isinstance(state, dict) or state.get("runner") != "parallel":
            raise ValueError("Expected replay random state for the parallel runner")
        workers = state.get("workers")
        if not isinstance(workers, list) or len(workers) != self.batch_size:
            raise ValueError("Replay random state requires the same parallel worker count")
        for index, snapshot in enumerate(workers):
            self._send(index, "set_rng", (self.args.env, snapshot))
        for index in range(self.batch_size):
            self._receive(index)

    def save_replay(self) -> None:
        """Ask the first environment worker to save its replay.

        Returns:
            None: Returns after the worker confirms its replay was saved successfully.
        """
        self._send(0, "save_replay")
        self._receive(0)

    def close_env(self) -> None:
        """Shut down owned environment workers and close both ends of their pipes.

        Close requests are queued through I/O threads so a full pipe cannot block
        shutdown. All workers share the configured grace period, then group-wide
        one-second terminate and kill budgets. I/O threads are joined before pipe
        handles are released. Retain the shared encoder while any worker survives.
        Repeated calls after successful cleanup are no-ops.

        Returns:
            None: Releases only this runner's processes, I/O threads, and pipe handles.

        Raises:
            WorkerError: A backend close failed or a process/I/O thread survived cleanup.
        """
        if self._resources_closed:
            return
        self._closed = True
        replies = [
            channel.request_close()
            for process, channel in zip(self.ps, self._channels)
            if process.is_alive()
        ]
        interrupted = None
        try:
            # Configuration validation can fail before the shutdown budget is assigned.
            # No processes exist then, so cleanup needs no timeout or replacement value.
            if self.ps:
                deadline = monotonic() + self.worker_shutdown_timeout
                for worker in self.ps:
                    worker.join(timeout=max(0.0, deadline - monotonic()))
        except BaseException as error:
            interrupted = error
        finally:
            # Escalation affects only owned processes. A worker stuck inside native
            # code or ignoring SIGTERM must not hold the experiment open indefinitely.
            for force_kill in (False, True):
                for worker in self.ps:
                    if worker.is_alive():
                        if force_kill:
                            worker.kill()
                        else:
                            worker.terminate()
                deadline = monotonic() + 1.0
                for worker in self.ps:
                    worker.join(timeout=max(0.0, deadline - monotonic()))
            for channel in self._channels:
                channel.stop()
            deadline = monotonic() + 1.0
            threads_closed = [
                channel.join(deadline - monotonic()) for channel in self._channels
            ]
            for connection in (*self.parent_conns, *self.worker_conns):
                connection.close()
        alive = [index for index, worker in enumerate(self.ps) if worker.is_alive()]
        if not alive:
            self.image_encoder = None
        self._resources_closed = not alive and all(threads_closed)
        if interrupted is not None:
            raise interrupted
        if not self._resources_closed:
            raise WorkerError(
                -1,
                "close",
                "Surviving workers {}; I/O stopped {}".format(alive, threads_closed),
            )
        for reply in replies:
            if reply.done() and reply.exception() is not None:
                error = reply.exception()
                if not isinstance(error, WorkerError) or not error.transport:
                    raise error

    def reset(self, *, uniform_skills: bool = False) -> Dict[str, Any]:
        """Reset workers and store the initial data for each episode.

        Args:
            uniform_skills: Draw an independent uniform skill per MAVEN test worker.

        Returns:
            Initial observations, states and action masks in worker order.
        """
        # Drop the old rollout before the allocator constructs its replacement.
        self.batch = None
        self.batch = self.new_batch()

        # Reset the envs
        for index in range(self.batch_size):
            self._send(index, "reset")

        # Reset hidden states
        self.mac.init_hidden(batch_size=self.batch_size)

        pre_transition_data = {field: [] for field in self.observation_fields}

        # Get the obs, state and avail_actions back
        for index in range(self.batch_size):
            data = self._receive(index)
            for field in self.observation_fields:
                pre_transition_data[field].append(data[field])

        if (
            "hidden_states" in self.args.extra_in_buffer
            or "hidden_states_critic" in self.args.extra_in_buffer
        ):
            hidden_states_dict = self.mac.get_hidden_states()
            if "hidden_states" in self.args.extra_in_buffer:
                pre_transition_data["hidden_states"] = hidden_states_dict["hidden_states"]
            if "hidden_states_critic" in self.args.extra_in_buffer:
                pre_transition_data["hidden_states_critic"] = hidden_states_dict[
                    "hidden_states_critic"
                ]

        self.batch.update(pre_transition_data, ts=0)

        self.noise = self.explorer_hooks.episode_start(self.batch, uniform_skills=uniform_skills)

        self.t = 0
        self.env_steps_this_run = 0

        return pre_transition_data

    @th.no_grad()
    def run(
        self,
        test_mode: bool = False,
        video: Optional[FrameSink] = None,
        *,
        uniform_skills: bool = False,
    ) -> Tuple[EpisodeBatch, List[float]]:
        """Collect complete episodes and return their batch and episode returns.

        Args:
            test_mode (bool): Use evaluation action selection and statistics without increasing
                the training environment-step counter. Defaults to False.
            video: Optional callback receiving each worker's reset and post-step RGB frames.
            uniform_skills: Run the extra MAVEN test with a uniform skill per
                episode. Its environment statistics and returns use test_uni_.

        Returns:
            Tuple[EpisodeBatch, List[float]]: ``(batch, episode_returns)`` with initial and final
                observations stored.  The stored terminated flag distinguishes genuine terminal
                transitions from time-limit endings so value learners can retain the intended
                bootstrap term.

        Raises:
            ValueError: Uniform skills were requested for a training rollout.
            Exception: Collection or worker communication fails; all owned workers
                are cleaned up and the incomplete batch is not returned for replay.
        """
        if uniform_skills and not test_mode:
            raise ValueError("Uniform skills require test_mode=True")
        try:
            return self._run_episode(test_mode, video, uniform_skills)
        except BaseException:
            self._abort_workers()
            raise

    def _record_frames(self, video: FrameSink, workers: Sequence[int]) -> None:
        """Collect one frame from each worker that just reset or stepped.

        Args:
            video: Parent-owned encoder callback indexed by the original batch slot.
            workers: Workers whose preceding replies have already been received.

        Returns:
            None. All frame replies are consumed before another command is issued.
        """
        for index in workers:
            self._send(index, "render_frame")
        for index in workers:
            video(index, self._receive(index))

    def _run_episode(
        self,
        test_mode: bool,
        video: Optional[FrameSink],
        uniform_skills: bool,
    ) -> Tuple[EpisodeBatch, List[float]]:
        """Collect the existing synchronized rollout under run's cleanup boundary.

        Track each worker's executed transitions alongside its raw return. Only
        logging uses the per-step rates. Replay and callers retain the raw rewards.
        Report the first training batch on a fresh runner. Full replay restores
        the previous report step. Close the final window once all workers finish,
        even if their combined steps exceed the budget. Evaluation still waits for
        all test batches.

        Args:
            test_mode: Select evaluation actions/statistics without advancing t_env.
            video: Optional sink for reset and post-step frames from active workers.
            uniform_skills: Select the uniform MAVEN sampler and its metric prefix.

        Returns:
            Tuple: Complete EpisodeBatch and per-worker episode returns in fixed
            batch order, including the final bootstrap-only observation position.
        """
        pre_transition_data = self.reset(uniform_skills=uniform_skills)
        if video is not None:
            self._record_frames(video, range(self.batch_size))

        episode_returns = [0 for _ in range(self.batch_size)]
        episode_lengths = [0 for _ in range(self.batch_size)]
        terminated = [False for _ in range(self.batch_size)]
        envs_not_terminated = [b_idx for b_idx, termed in enumerate(terminated) if not termed]
        # Terminal step replies already carry the episode metrics used by the logger.
        final_env_infos = []

        while True:
            # Pass the entire batch of experiences up till now to the agents
            # Receive the actions for each agent at this timestep in a batch for each unterminated env
            actions, extra_returns = self.mac.select_actions(
                self.batch,
                t_ep=self.t,
                t_env=self.t_env,
                bs=envs_not_terminated,
                test_mode=test_mode,
            )

            # In the case of EOI, choose actions based on the explorer.
            actions = self.explorer_hooks.select_actions(
                actions,
                self.t,
                test_mode,
                dict(pre_transition_data, worker_ids=envs_not_terminated),
                self.batch,
            )

            cpu_actions = to_cuda(actions, "cpu").numpy()

            # Update the actions taken
            # Store behavior-policy statistics with the action that produced them;
            # PPO-style learners compare these against recomputed policy statistics.
            actions_chosen = {"actions": actions.unsqueeze(1)}
            if "log_probs" in self.args.extra_in_buffer:
                actions_chosen["log_probs"] = extra_returns["log_probs"].unsqueeze(1)
            if "values" in self.args.extra_in_buffer:
                actions_chosen["values"] = extra_returns["values"].unsqueeze(1)

            self.batch.update(actions_chosen, bs=envs_not_terminated, ts=self.t, mark_filled=False)

            # Send actions to each env
            # The action array contains active environments only, whereas pipe and
            # batch indices remain fixed for the full collection batch.
            action_idx = 0
            for idx, parent_conn in enumerate(self.parent_conns):
                if idx in envs_not_terminated:  # We produced actions for this env
                    if not terminated[
                        idx
                    ]:  # Only send the actions to the env if it hasn't terminated
                        self._send(idx, "step", cpu_actions[action_idx])
                    action_idx += 1  # actions is not a list over every env

            # Update envs_not_terminated
            envs_not_terminated = [b_idx for b_idx, termed in enumerate(terminated) if not termed]
            all_terminated = all(terminated)
            if all_terminated:
                break

            # Post-step data we will insert for the current timestep
            post_transition_data = {"reward": [], "terminated": []}
            # Data for the next step we will insert in order to select an action
            pre_transition_data = {field: [] for field in self.observation_fields}
            # HAPPO returns both histories in fixed worker order, including
            # workers that only needed a final value. Store rows for the workers
            # we just stepped, before their replies change the active set.
            # EpisodeBatch copies the rows, so a full batch needs no gather.
            # For a subset, share one index of known length across both GRUs.
            # Boolean CUDA indexing would rediscover that length on the host.
            active_rows = None
            for key in ("hidden_states", "hidden_states_critic"):
                if key not in self.args.extra_in_buffer:
                    continue
                states = extra_returns[key]
                if len(envs_not_terminated) == self.batch_size:
                    pre_transition_data[key] = states
                    continue
                if active_rows is None or active_rows.device != states.device:
                    active_rows = th.as_tensor(
                        envs_not_terminated,
                        dtype=th.long,
                        device=states.device,
                    )
                pre_transition_data[key] = states.index_select(0, active_rows)

            # Receive data back for each unterminated env
            for idx, parent_conn in enumerate(self.parent_conns):
                if not terminated[idx]:
                    data = self._receive(idx)
                    # Remaining data for this current timestep
                    post_transition_data["reward"].append((data["reward"],))

                    episode_returns[idx] += data["reward"]
                    episode_lengths[idx] += 1
                    if not test_mode:
                        self.env_steps_this_run += 1

                    env_terminated = False
                    if data["terminated"]:
                        final_env_infos.append(data["info"])
                    # Time-limit endings stop collection but remain nonterminal for the
                    # learner bootstrap mask.
                    if data["terminated"] and not data["info"].get("episode_limit", False):
                        env_terminated = True
                    terminated[idx] = data["terminated"]
                    post_transition_data["terminated"].append((env_terminated,))

                    # Data for the next timestep needed to select an action
                    for field in self.observation_fields:
                        pre_transition_data[field].append(data[field])

            if video is not None:
                # The pre-step active set still includes workers that ended on this step.
                self._record_frames(video, envs_not_terminated)

            # Acknowledging side effects keeps render/save failures attached to the
            # correct command, rather than consuming them as the next step's reply.
            if 0 in envs_not_terminated and test_mode and self.args.render:
                self._send(0, "render")
                self._receive(0)

            # Add post-transition data into the batch
            self.batch.update(
                post_transition_data, bs=envs_not_terminated, ts=self.t, mark_filled=False
            )

            # Move onto the next timestep
            self.t += 1

            # Add the pre-transition data
            self.batch.update(
                pre_transition_data, bs=envs_not_terminated, ts=self.t, mark_filled=True
            )

        if not test_mode:
            self.t_env += self.env_steps_this_run

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        cur_lengths = self.test_lengths if test_mode else self.train_lengths
        test_prefix = "test_uni_" if uniform_skills else "test_"
        log_prefix = test_prefix if test_mode else ""
        infos = [cur_stats] + final_env_infos
        cur_stats.update(
            {k: sum(d.get(k, 0) for d in infos) for k in set.union(*[set(d) for d in infos])}
        )

        # Both lists use worker order, even when workers finish out of order.
        cur_returns.extend(episode_returns)
        cur_lengths.extend(episode_lengths)

        # Each completed collection contributes exactly one return per worker.
        log_test = test_mode and len(cur_returns) // self.batch_size >= evaluation_batch_count(
            self.args.test_nepisode,
            self.batch_size,
        )
        log_train = not test_mode and (
            self.log_train_stats_t is None
            or self.t_env - self.log_train_stats_t >= self.args.runner_log_interval
            or self.t_env >= self.args.t_max
        )
        if log_test or log_train:
            log_episode_stats(
                self.logger,
                self.t_env,
                log_prefix,
                cur_returns,
                cur_lengths,
                cur_stats,
            )
        if log_train:
            if (
                self.mac.action_selector is not None
                and self.mac.action_selector.epsilon is not None
            ):
                self.logger.log_stat("epsilon", self.mac.action_selector.epsilon, self.t_env)
            self.log_train_stats_t = self.t_env

        return self.batch, episode_returns


def _worker_observation(
    env: MultiAgentEnv,
    image_encoder: Optional[ImageEncoder],
    shared_state: bool = False,
) -> Dict[str, Any]:
    """Collect the successor inputs without changing existing image/vector layouts.

    Args:
        env: Initialized environment owned by this worker.
        image_encoder: Optional shared frozen encoder supplied for PettingZoo teams.
            Named frames can be wrapped in a one-element tuple on reset or step.
        shared_state: The parent can derive state from obs, so omit the duplicate payload.

    Returns:
        Dict: State, availability mask, and per-agent observations in environment
        order. Encoded agent vectors concatenate to one float32 centralized state.
    """
    avail_actions = env.get_avail_actions()
    state = None if shared_state else env.get_state()
    obs = env.get_obs()
    if image_encoder is not None:
        # Only the PettingZoo adapter defers encoding. Encode actual frames only,
        # since a black image can produce nonzero features in a frozen encoder.
        frames = obs[0] if isinstance(obs, tuple) else obs
        obs = image_encoder.observation(frames) if frames else ()
        if len(obs) != len(avail_actions):
            named = dict(zip(frames, obs))
            obs = tuple(
                named[name] if name in named else np.zeros(env.get_obs_size(), np.float32)
                for name in env.get_agent_prefix()
            )
        # Flatten the complete team, including any zero-filled departed slots.
        if not shared_state:
            state = np.concatenate(obs, axis=0).astype(np.float32)
    return {"state": state, "avail_actions": avail_actions, "obs": obs}


def _worker_print_info(env: MultiAgentEnv) -> Optional[str]:
    """Format the backend diagnostic using the existing experiment-log convention.

    Args:
        env: Environment providing optional human-readable rendering/setup information.

    Returns:
        Optional[str]: Timestamped diagnostic, or None when no information is available.
    """
    print_info = env.get_print_info()
    if print_info is None or print_info == "None":
        return None
    current_time = datetime.datetime.now().strftime("%H:%M:%S")
    return f"\n[INFO {current_time}] parallel_runner " + print_info


def env_worker(
    remote: Connection,
    env_fn: CloudpickleWrapper,
    image_encoder: Optional[ImageEncoder],
    worker_torch_num_threads: int,
) -> None:
    """Serve acknowledged operations and report remote failures before releasing resources.

    Args:
        remote: Child-owned pipe endpoint, with no retained parent endpoint in the child.
        env_fn: Serialized factory; initialization failures are reported before any rollout.
        image_encoder: Optional shared observation encoder with the existing input contract.
        worker_torch_num_threads: Positive PyTorch CPU thread count for this worker only.
            Supplied explicitly by the parent from the validated runner configuration.

    Returns:
        None: Sends one ready response and one tagged response per command. Observation
        and rendering replies can include a diagnostic alongside their data. Errors
        carry text tracebacks instead of potentially unpickleable backend exceptions.
        Environment and pipe cleanup run on command errors, parent EOF, and interruption.
    """
    env: Optional[MultiAgentEnv] = None
    command = "initialize"
    try:
        # Spawn starts a fresh interpreter, so the parent's PyTorch thread limit is
        # not inherited. Apply this before the backend or its image encoder runs.
        th.set_num_threads(
            validate_torch_num_threads(worker_torch_num_threads, "worker_torch_num_threads"),
        )
        env = env_fn.x()
        ready = {"env_info": env.get_env_info(), "print_info": _worker_print_info(env)}
        shared_state = "image_layout" in ready["env_info"]
        remote.send({"command": command, "data": ready, "error": None})
        while True:
            command, data = remote.recv()
            if command == "step":
                reward, terminated, env_info = env.step(data)
                payload = _worker_observation(env, image_encoder, shared_state)
                payload.update(reward=reward, terminated=terminated, info=env_info)
            elif command == "reset":
                env.reset()
                payload = _worker_observation(env, image_encoder, shared_state)
            elif command == "get_rng":
                payload = {
                    "environment": checkpoint_rng.capture_environment_rng(env, data),
                    "process": checkpoint_rng.capture_process_rng(),
                }
            elif command == "set_rng":
                kind, snapshot = data
                checkpoint_rng.restore_environment_rng(env, kind, snapshot["environment"])
                checkpoint_rng.restore_process_rng(snapshot["process"])
                payload = None
            elif command == "get_env_info":
                payload = env.get_env_info()
            elif command == "get_stats":
                payload = env.get_stats()
            elif command == "get_print_info":
                payload = _worker_print_info(env)
            elif command == "render_frame":
                payload = env.render_frame()
            elif command == "render":
                env.render()
                payload = None
            elif command == "save_replay":
                env.save_replay()
                payload = None
            elif command == "close":
                # Detach ownership before close: a failing close is reported once,
                # and the finally block must not invoke a non-idempotent backend twice.
                closing_env, env = env, None
                closing_env.close()
                payload = None
            else:
                raise NotImplementedError("Unknown worker command: {}".format(command))
            if command in ("reset", "step") and "updet_boxes" in ready["env_info"]:
                payload["updet_boxes"] = env.get_updet_boxes()
            reply = {"command": command, "data": payload, "error": None}
            if command in ("reset", "step", "render_frame", "render"):
                # Wrappers clear a pending message when read. Drain it after each
                # operation so rendering cannot overwrite an observation warning
                # and the last frame needs no subsequent step to deliver its own.
                print_info = _worker_print_info(env)
                if print_info is not None:
                    reply["print_info"] = print_info
            remote.send(reply)
            # Release the serialized observations or frame before building the next reply.
            del reply, payload
            if command == "close":
                return
    except BaseException:
        # Send before backend cleanup: even a broken/hanging close must not conceal
        # the original reset/step/initialization traceback from the parent.
        try:
            remote.send({"command": command, "data": None, "error": traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass  # The parent has already exited or is terminating this worker.
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            remote.close()


class CloudpickleWrapper:
    """Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)

    Args:
        x (Callable[[], MultiAgentEnv]): Environment factory serialized to each spawned
            worker process.
    """

    def __init__(self, x: Callable[[], MultiAgentEnv]) -> None:
        """Retain the environment factory to be transferred to a spawned worker.

        Args:
            x (Callable[[], MultiAgentEnv]): Environment factory serialized to each spawned
                worker process.

        Returns:
            None: Initializes the instance in place.
        """
        self.x = x

    def __getstate__(self) -> bytes:
        """Serialize the wrapped factory with cloudpickle for multiprocessing transport.

        Returns:
            bytes: Cloudpickle payload encoding the wrapped environment factory.
        """
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob: bytes) -> None:
        """Restore the serialized factory when the wrapper is unpickled in a worker.

        Args:
            ob (bytes): Serialized payload produced by the wrapper's __getstate__ method.

        Returns:
            None: No value is returned.
        """
        import pickle

        self.x = pickle.loads(ob)
