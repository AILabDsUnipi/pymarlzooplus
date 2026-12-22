from __future__ import annotations

import copy
import random
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch as th

if TYPE_CHECKING:
    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.runners.parallel_runner import ParallelRunner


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
        runner: Lazily created collector reused only for this pass.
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
        # Preserve stream 1 exactly. Extra resets or skill draws on stream 2
        # must not shift subsequent learned-skill scores or training actions.
        root = np.random.SeedSequence([args.env_args["seed"], 2 if uniform_skills else 1])
        env_seed, policy_seed = map(int, root.generate_state(2))
        self.args: SimpleNamespace = copy.copy(args)
        self.args.env_args = copy.deepcopy(args.env_args)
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
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        # The learner and encoders are already constructed. Avoid initializing
        # CUDA in CPU-only runs. fork_rng always saves and restores the CPU RNG.
        devices = range(th.cuda.device_count()) if th.cuda.is_initialized() else []
        with th.random.fork_rng(devices=devices):
            try:
                random.setstate(self._python)
                np.random.set_state(self._numpy)
                th.set_rng_state(self._cpu)
                if devices:
                    if self._cuda is None:
                        th.cuda.manual_seed_all(self._policy_seed)
                    else:
                        th.cuda.set_rng_state_all(self._cuda)

                yield

                self._python = random.getstate()
                self._numpy = np.random.get_state()
                self._cpu = th.get_rng_state()
                if devices:
                    self._cuda = th.cuda.get_rng_state_all()
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
