from __future__ import annotations

import copy
import random
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Iterator, List, Optional

import numpy as np
import torch as th


class EvaluationStreams:
    """Keep periodic evaluation from advancing training random streams.

    The same controller serves both runners. Its samplers use the process-wide
    generators, so temporarily switch those generators for the entire evaluation,
    including environment construction. Environments with their own generators
    also need a separate runner, seeded once and reused across evaluations.

    Args:
        args: Resolved experiment settings, including the final environment seed.

    Attributes:
        args: Evaluation runner settings with a private environment configuration.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Derive evaluation seeds without drawing from any training generator.

        Args:
            args: Settings after the environment seed override has been applied.

        Returns:
            None. No environments or CUDA contexts are created here.
        """
        # Use a distinct seed sequence from the training runner and its spawned
        # workers. The policy and the evaluation environment get separate seeds.
        root = np.random.SeedSequence([args.env_args["seed"], 1])
        env_seed, policy_seed = map(int, root.generate_state(2))
        self.args: SimpleNamespace = copy.copy(args)
        self.args.env_args = copy.deepcopy(args.env_args)
        self.args.seed = self.args.env_args["seed"] = env_seed
        self._policy_seed: int = policy_seed
        self._python = random.Random(policy_seed).getstate()
        self._numpy = np.random.RandomState(policy_seed).get_state()
        self._cpu: th.Tensor = th.Generator(device="cpu").manual_seed(policy_seed).get_state()
        self._cuda: Optional[List[th.Tensor]] = None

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
