from __future__ import annotations

import copy
import os
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple
from unittest import mock

import numpy as np
import torch
import yaml

from pymarlzooplus.utils.runtime.evaluation import EvaluationStreams
from tests.helpers.import_helpers import load_functions
from tests.components.test_proportional import Experience
from tests.utilities.test_torch_utils import torch_utils


ROOT = Path(__file__).resolve().parents[2]


class TestStartupSeeding(unittest.TestCase):
    """Exercise production seed resolution with real RNGs and replay sampling.

    Only operating-system entropy and the training-launch boundary are replaced.
    Sacred observers, simulator startup and experiment logging are not initialized.
    """

    def setUp(self) -> None:
        """Load complete startup functions and preserve caller-owned CPU runtime state.

        Returns:
            None: Register restoration of Python, NumPy and PyTorch CPU RNG states
            and the thread count, including when a test raises an assertion.
        """
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.namespace: Dict[str, Any] = {
            "deepcopy": copy.deepcopy,
            "np": np,
            "th": torch,
            "random": random,
            "os": os,
            "validate_torch_num_threads": torch_utils.validate_torch_num_threads,
        }
        load_functions(
            ROOT / "pymarlzooplus/main.py",
            ("config_copy", "generate_seed", "my_main"),
            self.namespace,
        )

    def run_startup(
        self,
        config: Dict[str, Any],
        initial_seed: int,
        generated_seed: int = 17,
    ) -> Dict[str, Any]:
        """Capture real random draws and replay batches at the training-launch boundary.

        Args:
            config (Dict[str, Any]): Seed/environment overrides and required thread limits.
            initial_seed (int): Earlier experiment seed used to perturb all CPU RNGs.
            generated_seed (int): Controlled result of the real OS-entropy conversion.

        Returns:
            Dict[str, Any]: Resolved configuration, launch count, entropy-call count,
            and Python/NumPy/PyTorch draws plus replay indices and importance weights.
            The caller's input configuration must remain unchanged.
        """
        random.seed(initial_seed)
        np.random.seed(initial_seed)
        torch.manual_seed(initial_seed)
        # Prior setup may consume randomness even when its seed matches the final one.
        random.random()
        np.random.random()
        torch.rand(1)
        original = copy.deepcopy(config)
        records = []
        run_token, log_token = object(), object()

        def capture(run: object, resolved: Dict[str, Any], log: object) -> None:
            """Observe the actual startup boundary without launching an experiment.

            Args:
                run (object): Opaque Sacred run forwarded unchanged by my_main.
                resolved (Dict[str, Any]): Copied configuration after seed resolution.
                log (object): Opaque logger forwarded unchanged by my_main.

            Returns:
                None: Append real RNG outputs and populated proportional/uniform replay draws.
            """
            self.assertIs(run, run_token)
            self.assertIs(log, log_token)
            replay_samples = {}
            streams = {
                "python": [random.random() for _ in range(3)],
                "numpy": np.random.random(3).tolist(),
                "torch": torch.rand(3).tolist(),
            }
            for alpha in (0.0, 0.6, 1.0):
                replay = Experience(16, alpha=alpha)
                for priority in range(1, 17):
                    replay.add(priority)
                replay_samples[alpha] = replay.select(8, beta=0.4)
            streams["replay"] = replay_samples
            records.append({"config": resolved, "streams": streams})

        entropy = mock.Mock(return_value=(2**64 + generated_seed).to_bytes(16, "big"))
        self.namespace["run"] = capture
        self.namespace["os"] = SimpleNamespace(urandom=entropy)
        self.namespace["my_main"](run_token, config, log_token)
        self.assertEqual(len(records), 1)
        self.assertEqual(config, original)
        if entropy.called:
            entropy.assert_called_once_with(16)
        records[0]["entropy_calls"] = entropy.call_count
        return records[0]

    def test_periodic_evaluation_random_streams(self) -> None:
        """Interleave training, two evaluations and an interrupt in the same process.

        Returns:
            None. Training continues from its exact next draw. Evaluation advances
            across calls and a second run with the same seed reproduces both draws.
        """
        args = SimpleNamespace(env_args={"seed": 19})
        if torch.cuda.is_available():
            self.addCleanup(torch.cuda.set_rng_state_all, torch.cuda.get_rng_state_all())

        def draw() -> Tuple[float, ...]:
            """Read the process generators used by collection, exploration and replay.

            Returns:
                One sample per CPU generator and per initialized CUDA device.
            """
            samples = [random.random(), np.random.random(), torch.rand(()).item()]
            if torch.cuda.is_initialized():
                for device in range(torch.cuda.device_count()):
                    samples.append(torch.rand((), device=f"cuda:{device}").item())
            return tuple(samples)

        seed = 19
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        expected = [draw() for _ in range(3)]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        streams = EvaluationStreams(args)
        with streams.activate():
            first = draw()
        self.assertEqual(draw(), expected[0])
        with streams.activate():
            second = draw()
        self.assertEqual(draw(), expected[1])
        with self.assertRaises(KeyboardInterrupt), streams.activate():
            draw()
            raise KeyboardInterrupt
        self.assertEqual(draw(), expected[2])
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, expected[0])
        repeated = EvaluationStreams(args)
        self.assertEqual(repeated.args.env_args["seed"], streams.args.env_args["seed"])
        with repeated.activate():
            self.assertEqual((draw(), draw()), (first, second))

    def test_presets_inherit_the_search_seed(self) -> None:
        """Use actual preset data to detect null overrides of a top-level seed."""
        for name in ("capturetarget", "boxpushing"):
            path = ROOT / "pymarlzooplus" / "config" / "envs" / f"{name}.yaml"
            preset = yaml.safe_load(path.read_text(encoding="utf-8"))
            with self.subTest(environment=name):
                self.assertNotIn("seed", preset["env_args"])

    def test_environment_override_controls_all_rngs_and_replay(self) -> None:
        """Make identical resolved seeds independent of earlier experiment RNG state.

        Returns:
            None: Initial seeds 101/202 and a repeated 101 yield identical random
            draws, replay indices and importance weights after env_args.seed=17.
            Both alpha-zero and prioritized sampling use the resolved Python seed.
        """
        records = []
        for initial_seed in (101, 202, 101):
            config = {
                "seed": initial_seed,
                "env_args": {"seed": 17},
                "torch_num_threads": 1,
                "worker_torch_num_threads": 1,
            }
            record = self.run_startup(config, initial_seed)
            self.assertEqual(record["config"]["seed"], 17)
            self.assertEqual(record["config"]["env_args"]["seed"], 17)
            self.assertEqual(record["entropy_calls"], 0)
            records.append(record["streams"])
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[0], records[2])

    def test_precedence_generated_seeds_and_integer_boundaries(self) -> None:
        """Seed every RNG from the resolved value for each existing precedence branch.

        Returns:
            None: Explicit environment seeds override top-level seeds; missing environment
            seeds inherit the top-level value; None generates a seed, including when it
            explicitly overrides a non-None top-level seed. Zero and 2**32-1 are valid.
        """
        cases = (
            (17, {}, 17, 0),
            (101, {"seed": 17}, 17, 0),
            (None, {"seed": 17}, 17, 0),
            (None, {}, 17, 1),
            (101, {"seed": None}, 17, 1),
            (None, {"seed": None}, 17, 1),
            (0, {}, 0, 0),
            (101, {"seed": 0}, 0, 0),
            (101, {"seed": 2**32 - 1}, 2**32 - 1, 0),
            (None, {}, 0, 1),
            (None, {}, 2**32 - 1, 1),
        )
        for seed, env_args, expected, entropy_calls in cases:
            with self.subTest(seed=seed, env_args=env_args, expected=expected):
                record = self.run_startup(
                    {
                        "seed": seed,
                        "env_args": env_args,
                        "torch_num_threads": 1,
                        "worker_torch_num_threads": 1,
                    },
                    initial_seed=202,
                    generated_seed=expected,
                )
                self.assertEqual(record["config"]["seed"], expected)
                self.assertEqual(record["config"]["env_args"]["seed"], expected)
                self.assertEqual(record["entropy_calls"], entropy_calls)
                python_rng = random.Random(expected)
                numpy_rng = np.random.RandomState(expected)
                torch_rng = torch.Generator().manual_seed(expected)
                self.assertEqual(
                    record["streams"]["python"],
                    [python_rng.random() for _ in range(3)],
                )
                self.assertEqual(record["streams"]["numpy"], numpy_rng.random_sample(3).tolist())
                self.assertEqual(
                    record["streams"]["torch"],
                    torch.rand(3, generator=torch_rng).tolist(),
                )

    def test_invalid_threads_fail_before_seeding_or_training(self) -> None:
        """Keep thread validation ahead of runtime RNG mutations and training startup.

        Returns:
            None: Either invalid thread limit rejects startup without changing CPU RNG
            state, consuming OS entropy, or calling the runner.
        """
        for field in ("torch_num_threads", "worker_torch_num_threads"):
            with self.subTest(field=field):
                config = {
                    "seed": 101,
                    "env_args": {"seed": None},
                    "torch_num_threads": 1,
                    "worker_torch_num_threads": 1,
                }
                config[field] = 0
                before_python = random.getstate()
                before_numpy = np.random.get_state()
                before_torch = torch.get_rng_state()
                launch = mock.Mock()
                entropy = mock.Mock()
                self.namespace["run"] = launch
                self.namespace["os"] = SimpleNamespace(urandom=entropy)
                with self.assertRaisesRegex(ValueError, field):
                    self.namespace["my_main"](None, config, None)
                launch.assert_not_called()
                entropy.assert_not_called()
                self.assertEqual(random.getstate(), before_python)
                after_numpy = np.random.get_state()
                self.assertEqual(before_numpy[0], after_numpy[0])
                np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
                self.assertEqual(before_numpy[2:], after_numpy[2:])
                self.assertTrue(torch.equal(before_torch, torch.get_rng_state()))
