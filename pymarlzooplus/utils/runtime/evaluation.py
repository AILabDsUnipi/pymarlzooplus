from __future__ import annotations

import copy
import logging
import random
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch as th

from pymarlzooplus.utils.runtime import checkpoint_rng

if TYPE_CHECKING:
    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.runners.parallel_runner import ParallelRunner


def evaluation_batch_count(requested: int, batch_size: int) -> int:
    """Return the number of complete collections in one evaluation pass.

    Args:
        requested: Number of episodes requested for this pass.
        batch_size: Number of episodes completed by one runner call.

    Returns:
        The number of whole batches that fit the request, with a minimum of
        one batch. All workers finish their episodes together as a collection.

    Raises:
        ValueError: Either count is not a positive integer.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size_run must be a positive integer")
    # Apply the minimum only to a real request smaller than the worker pool.
    # Otherwise zero or a negative count silently starts a full evaluation.
    if type(requested) is not int or requested <= 0:
        raise ValueError("test_nepisode must be a positive integer")
    return max(1, requested // batch_size)


def resolve_evaluation_episodes(config: Dict[str, Any], logger: logging.Logger) -> None:
    """Record the effective per-pass evaluation count before observers start.

    Args:
        config: Merged settings with the final test_nepisode and batch_size_run.
        logger: Experiment logger that reports adjustments to the requested count.

    Returns:
        None. Store the request as generated metadata and replace test_nepisode
        with the count collected by the runner. A second call during runtime
        validation preserves the request and does not repeat the warning.

    Raises:
        ValueError: The episode count or collection size is invalid.
    """
    requested = config["test_nepisode"]
    workers = config["batch_size_run"]
    effective = evaluation_batch_count(requested, workers) * workers
    config.setdefault("requested_test_nepisode", requested)
    if effective != requested:
        logger.warning(
            f"Requested test_nepisode={requested} with batch_size_run={workers}. "
            f"Using {effective} episodes per evaluation pass to collect complete batches."
        )
        config["test_nepisode"] = effective


def evaluation_passes(args: SimpleNamespace) -> Tuple[bool, ...]:
    """Choose skill sampling for successive full evaluation budgets.

    With its learned bandit enabled, the authors' MAVEN trainer first evaluates
    the learned policy and then tests the same networks with uniform skills.
    Keep the first pass even when the second is requested. Each pass finishes
    its own test_nepisode episodes before the runner logs and clears statistics.

    Args:
        args: Validated algorithm settings for periodic or standalone evaluation.

    Returns:
        One uniform_skills flag per pass, in execution order. False selects
        ordinary behavior for every algorithm, including MAVEN.
    """
    if args.name == "maven" and args.evaluate_uniform_skills:
        return (False, True)
    return (False,)


@contextmanager
def preserve_training_rng() -> Iterator[bool]:
    """Keep synchronous evaluation or logger startup from changing training draws.

    Yields:
        True when CUDA generators are included. CPU-only runs leave CUDA uninitialized.
        Python, NumPy and PyTorch states are restored even if the operation raises.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    # fork_rng always saves the CPU generator. An explicit empty device list
    # avoids touching CUDA when the learner and encoders are entirely on CPU.
    devices = range(th.cuda.device_count()) if th.cuda.is_initialized() else []
    with th.random.fork_rng(devices=devices):
        try:
            yield bool(devices)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


class EvaluationStreams:
    """Keep periodic evaluation from advancing training random streams.

    The same controller serves all runners. Its samplers use the process-wide
    generators, so temporarily switch those generators for the entire evaluation,
    including environment construction. Environments with their own generators
    also need a separate runner, seeded once and reused across evaluations.

    Args:
        args: Resolved experiment settings, including the final environment seed.
        uniform_skills: Whether these streams belong to MAVEN's extra test pass.

    Attributes:
        args: Evaluation runner settings with a private environment configuration.
        runner: Collector created on the first evaluation or full restoration.
        root_seed: Original seed used to reproduce simulator construction.
        uniform_skills: Whether to sample skills uniformly in this runner.
    """

    def __init__(self, args: SimpleNamespace, *, uniform_skills: bool = False) -> None:
        """Derive evaluation seeds without drawing from any training generator.

        Args:
            args: Settings after the environment seed override has been applied.
            uniform_skills: Give the optional uniform pass its own environment
                and policy seeds, leaving the ordinary evaluation sequence intact.

        Returns:
            None. No environments or CUDA contexts are created here.
        """
        self.uniform_skills: bool = uniform_skills
        self.runner: Optional[Union[EpisodeRunner, ParallelRunner]] = None
        self.args: SimpleNamespace = copy.copy(args)
        self.args.env_args = copy.deepcopy(args.env_args)
        self.seed_for_setup(args.env_args["seed"])

    def seed_for_setup(self, root_seed: int) -> None:
        """Reproduce the initial environment and policy streams for construction.

        A simulator may draw fixed parameters from the global generators in
        its constructor. Recreate those draws even if the resume command used
        another seed. After setup the saved states take over for the next test.

        Args:
            root_seed: Resolved experiment seed before deriving per-pass seeds.

        Returns:
            None. Prepare private generator states without advancing training.
        """
        self.root_seed: int = int(root_seed)
        # Preserve stream 1 exactly. Extra resets or skill draws on stream 2
        # must not shift subsequent learned-skill scores or training actions.
        root = np.random.SeedSequence([self.root_seed, 2 if self.uniform_skills else 1])
        env_seed, policy_seed = map(int, root.generate_state(2))
        self.args.seed = self.args.env_args["seed"] = env_seed
        self._policy_seed: int = policy_seed
        self._python = random.Random(policy_seed).getstate()
        self._numpy = np.random.RandomState(policy_seed).get_state()
        self._cpu: th.Tensor = th.Generator(device="cpu").manual_seed(policy_seed).get_state()
        self._cuda: Optional[List[th.Tensor]] = None

    def close(self) -> None:
        """Release this pass's workers under their own random streams.

        Returns:
            None. A second call or a run that never reached evaluation is a no-op.
        """
        if self.runner is not None:
            runner, self.runner = self.runner, None
            with self.activate():
                runner.close_env()

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Resume the evaluation streams and restore training state on every exit.

        Yields:
            None. Run synchronous evaluation in this scope. Successful calls advance
            the evaluation streams, so successive stochastic tests get fresh samples.
            Training keeps the same next draws even if a test raises or is interrupted.
        """
        with preserve_training_rng() as use_cuda:
            random.setstate(self._python)
            np.random.set_state(self._numpy)
            th.set_rng_state(self._cpu)
            if use_cuda:
                if self._cuda is None:
                    th.cuda.manual_seed_all(self._policy_seed)
                else:
                    th.cuda.set_rng_state_all(self._cuda)

            yield

            self._python = random.getstate()
            self._numpy = np.random.get_state()
            self._cpu = th.get_rng_state()
            if use_cuda:
                self._cuda = th.cuda.get_rng_state_all()


class PeriodicEvaluation:
    """Track the last completed test and the random streams for each active pass.

    Args:
        args: Resolved training configuration, including the current test interval.
        batch_size: Number of episodes collected by each runner call.
        setup: Create and register an evaluation runner for cleanup, then attach
            the live policy. Called under the corresponding pass's private streams.

    Attributes:
        last_step: Training step of the last completed evaluation, or None before
            the first collection. This clock is shared by all evaluation passes.
    """

    def __init__(
        self,
        args: SimpleNamespace,
        batch_size: int,
        setup: Callable[[EvaluationStreams], None],
    ) -> None:
        """Prepare pass-specific streams without starting any simulator.

        Args:
            args: Resolved training settings.
            batch_size: Number of parallel episodes per call.
            setup: Populate the supplied stream's runner and register its cleanup.

        Returns:
            None. A fresh run opens its runners on the first evaluation.

        Raises:
            ValueError: The episode count or batch size is invalid.
        """
        self.last_step: Optional[int] = None
        self._interval: float = args.test_interval
        self._batches: int = evaluation_batch_count(args.test_nepisode, batch_size)
        self._setup: Callable[[EvaluationStreams], None] = setup
        self._passes: Dict[str, EvaluationStreams] = {
            "uniform" if uniform else "ordinary": EvaluationStreams(args, uniform_skills=uniform)
            for uniform in evaluation_passes(args)
        }

    def due(self, step: int) -> bool:
        """Check the periodic clock independently of the final collection.

        Args:
            step: Current training interaction count.

        Returns:
            True on the first collection or once the current interval has
            elapsed since the previous test, including across a full resume.
        """
        return self.last_step is None or step - self.last_step >= self._interval

    def run(self, step: int) -> None:
        """Evaluate the updated policy once for each configured pass.

        Args:
            step: Training interaction count used to timestamp all results.

        Returns:
            None. Advance the clock only after all passes complete. Release
            their batches and restore training generators on every exit.
        """
        for stream in self._passes.values():
            with stream.activate():
                if stream.runner is None:
                    self._setup(stream)
                runner = stream.runner
                runner.t_env = step
                try:
                    for _ in range(self._batches):
                        if stream.uniform_skills:
                            runner.run(test_mode=True, uniform_skills=True)
                        else:
                            runner.run(test_mode=True)
                finally:
                    runner.batch = None
        self.last_step = step

    def capture(self) -> Dict[str, Any]:
        """Save the clock and private policy and collector state between rollouts.

        Returns:
            JSON-compatible state. Each active pass includes the seed used to
            construct its simulator and the next draws of all supported generators.
            The optional uniform pass can be newly enabled and still awaiting a test.

        Raises:
            RuntimeError: No ordinary evaluation has completed yet.
        """
        if self.last_step is None or self._passes["ordinary"].runner is None:
            raise RuntimeError("Cannot checkpoint before the first periodic evaluation")
        state: Dict[str, Any] = {"last_step": self.last_step, "uniform": None}
        for name, stream in self._passes.items():
            if stream.runner is None:
                continue
            # The process generators normally belong to training at save time.
            # Temporarily select this pass, including its initialized CUDA devices.
            with stream.activate():
                state[name] = {
                    "root_seed": stream.root_seed,
                    "collection": stream.runner.capture_rng(),
                    "policy": checkpoint_rng.capture_process_rng(),
                }
        return state

    def restore(self, state: Dict[str, Any], step: int) -> None:
        """Restore evaluation before resuming logging or collecting any training data.

        Args:
            state: Evaluation metadata captured alongside the replay ring.
            step: Selected training checkpoint step. The previous test can
                precede the save by several collections.

        Returns:
            None. Reopen saved active runners now so their worker counts and
            simulator state are verified before training resumes. Newly enabled
            uniform evaluation starts independently at the next scheduled test.

        Raises:
            ValueError: The clock or an active pass's saved state is malformed.
        """
        if not isinstance(state, dict) or set(state) != {"last_step", "ordinary", "uniform"}:
            raise ValueError("Missing or invalid periodic evaluation state")
        last = state["last_step"]
        if type(last) is not int or not 0 < last <= step:
            raise ValueError("Invalid last periodic evaluation step")
        for name, stream in self._passes.items():
            saved = state[name]
            if name == "uniform" and saved is None:
                continue
            if (
                not isinstance(saved, dict)
                or set(saved) != {"root_seed", "collection", "policy"}
                or type(saved["root_seed"]) is not int
                or not 0 <= saved["root_seed"] < 2**32
            ):
                raise ValueError(f"Invalid {name} evaluation state")
            stream.seed_for_setup(saved["root_seed"])
            with stream.activate():
                # Construction and setup can consume random draws. Install the
                # checkpoint only afterwards, with the parent policy restored
                # last. Leaving this scope stores its next draw and puts the
                # training generators back, including on a failed restore.
                self._setup(stream)
                stream.runner.restore_rng(saved["collection"])
                checkpoint_rng.restore_process_rng(saved["policy"])
        self.last_step = last
