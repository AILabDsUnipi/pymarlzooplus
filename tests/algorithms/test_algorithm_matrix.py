"""Behavioral integration tests for every shipped algorithm and registered QTRAN learner.

Each algorithm has its own unittest class so CI can select it without skipping cases.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tests.algorithm_catalog import ALGORITHMS
from tests.helpers.component_helpers import (
    assert_nested_equal,
    collect_actions,
    learner_units,
    make_case,
    optimizer_snapshot,
    policy_parameters,
    seed_everything,
    train_case,
)


class AlgorithmContract:
    """Shared behavioral assertions executed independently for every algorithm."""

    def setUp(self):
        seed_everything()
        self.case = make_case(self.algorithm)

    def test_action_selection_respects_masks_and_preserves_inputs(self):
        case = self.case
        case.batch["avail_actions"][..., -1] = 0
        observations = case.batch["obs"].clone()
        states = case.batch["state"].clone()
        available = case.batch["avail_actions"].clone()
        for test_mode in (False, True):
            with self.subTest(test_mode=test_mode):
                actions = collect_actions(case, test_mode=test_mode)
                self.assertEqual(actions.shape, available.shape[:-1])
                self.assertEqual(actions.dtype, torch.long)
                self.assertTrue(available.gather(-1, actions.unsqueeze(-1)).all())
                torch.testing.assert_close(case.batch["obs"], observations, rtol=0, atol=0)
                torch.testing.assert_close(case.batch["state"], states, rtol=0, atol=0)
                torch.testing.assert_close(case.batch["avail_actions"], available, rtol=0, atol=0)
                for key in ("values", "log_probs"):
                    if key in case.batch.scheme:
                        self.assertTrue(torch.isfinite(case.batch[key]).all(), key)

    def test_learning_updates_policy_with_finite_gradients_and_statistics(self):
        case = self.case
        collect_actions(case)
        parameters = policy_parameters(case)
        before = [p.detach().clone() for p in parameters]
        train_case(case)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, parameters)))
        gradients = [p.grad for p in parameters if p.grad is not None]
        self.assertTrue(gradients, "The policy must receive gradients from a real loss")
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        for snapshot in optimizer_snapshot(case).values():
            self.assertTrue(all(torch.isfinite(p).all() for p in snapshot["parameters"]))
        for unit in learner_units(case):
            self.assertTrue(unit.logger.stats, "A real update should report training statistics")
            for name, value in unit.logger.stats.items():
                self.assertTrue(
                    np.isfinite(torch.as_tensor(value).detach().cpu().numpy()).all(), name
                )
            for name in ("target_mac", "target_critic", "target_mixer", "soft_target_mac"):
                if name in vars(unit) and vars(unit)[name] is not None:
                    self.assertTrue(
                        all(p.grad is None for p in vars(unit)[name].parameters()), name
                    )

    def test_resume_uses_current_optimizer_settings_and_saved_history(self) -> None:
        """Restore a trained learner with different main and auxiliary optimizer settings.

        Returns:
            None. Every group keeps the receiving optimizer's own settings. The
            checkpoint supplies the parameters, moments and update counters.
        """
        source = self.case
        collect_actions(source)
        train_case(source)
        saved = optimizer_snapshot(source)
        resumed = make_case(
            self.algorithm,
            lr=0.000037,
            weight_decay=0.0017,
            optim_eps=0.000023,
            optim_alpha=0.91,
            edge_lr=0.000063,
            intrinsic_actor_lr=0.000071,
            intrinsic_critic_lr=0.000082,
        )
        requested = optimizer_snapshot(resumed)
        with tempfile.TemporaryDirectory() as directory:
            source.learner.save_models(directory)
            with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
                resumed.learner.load_models(directory)
        self.assertIn("lr", " ".join(logs.output))
        actual = optimizer_snapshot(resumed)
        for key, snapshot in saved.items():
            with self.subTest(optimizer=key):
                expected = snapshot["optimizer"]
                expected["param_groups"] = requested[key]["optimizer"]["param_groups"]
                assert_nested_equal(self, actual[key], snapshot)

    def test_checkpoint_restores_all_optimizer_weights_and_resumes_learning(self) -> None:
        """Check model compatibility and continue training with the saved optimizers.

        Returns:
            None. Every registered learner must validate the shared metadata,
            restore a compatible checkpoint and make a finite parameter update.
        """
        case = self.case
        collect_actions(case)
        train_case(case)
        expected = optimizer_snapshot(case)
        restored = make_case(self.algorithm)
        with tempfile.TemporaryDirectory() as directory:
            case.learner.save_models(directory)
            path = Path(directory) / "checkpoint_metadata.json"
            metadata = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["algorithm"], self.algorithm)
            self.assertEqual(metadata["n_agents"], case.args.n_agents)
            path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint_metadata.json"):
                restored.learner.load_models(directory)
            metadata["n_agents"] += 1
            path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "n_agents"):
                restored.learner.load_models(directory)
            metadata["n_agents"] = case.args.n_agents
            path.write_text(json.dumps(metadata), encoding="utf-8")
            restored.learner.load_models(directory)
        assert_nested_equal(self, optimizer_snapshot(restored), expected)
        collect_actions(restored)
        before = [p.detach().clone() for p in policy_parameters(restored)]
        train_case(restored, t_env=20)
        self.assertTrue(
            any(not torch.equal(p, q) for p, q in zip(before, policy_parameters(restored)))
        )
        self.assertTrue(all(torch.isfinite(p).all() for p in policy_parameters(restored)))


for _algorithm in ALGORITHMS:
    _name = "Test_" + _algorithm
    globals()[_name] = type(
        _name,
        (AlgorithmContract, unittest.TestCase),
        {
            "algorithm": _algorithm,
            "__module__": __name__,
            "__doc__": "Action, learning, and checkpoint contracts for " + _algorithm + ".",
        },
    )


if __name__ == "__main__":
    unittest.main()
