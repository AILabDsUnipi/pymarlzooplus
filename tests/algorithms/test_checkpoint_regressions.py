from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from tests.components.test_prioritized_replay import config, make_data, make_learner
from tests.algorithms.test_training_regressions import rollout

if TYPE_CHECKING:
    from torch.optim import Optimizer


class TestCheckpointRegressions(unittest.TestCase):
    """Restore trained state into freshly initialized components rather than the saved instance."""

    @classmethod
    def setUpClass(cls) -> None:
        """Use one CPU thread for the small checkpoint fixtures.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def assert_state_equal(self, actual: Any, expected: Any) -> None:
        """Compare nested optimizer/model state, including all tensor values.

        Args:
            actual (Any): Nested checkpoint value: mappings, sequences, tensors, and scalar
                leaves are compared recursively.
            expected (Any): Nested checkpoint value: mappings, sequences, tensors, and scalar
                leaves are compared recursively.

        Returns:
            None: No value is returned.
        """
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_state_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_state_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    @staticmethod
    def populate_optimizer(optimizer: Optimizer) -> None:
        """Create genuine optimizer moments and change weights using a deterministic gradient.

        Args:
            optimizer (Optimizer): Optimizer that owns the parameters updated by this operation.

        Returns:
            None: No value is returned.
        """
        optimizer.zero_grad()
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = torch.full_like(parameter, 0.1)
        optimizer.step()
        optimizer.zero_grad()

    def test_transformer_checkpoints_restore_models_and_training_state(self) -> None:
        """MAT and CommFormer implement the save/load interface used by run.py.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("mat_dec", "commformer"):
            with self.subTest(algorithm=name):
                _, mac, learner, _ = rollout(name, value_normalization="popart")
                self.populate_optimizer(learner.optimizer)
                if name == "commformer":
                    self.populate_optimizer(learner.edge_optimizer)
                learner.value_normalizer(torch.tensor([[2.0], [8.0]]))
                expected_model = copy.deepcopy(mac.agent.state_dict())
                expected_optimizer = copy.deepcopy(learner.optimizer.state_dict())
                _, restored_mac, restored, _ = rollout(name, value_normalization="popart")
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    restored.load_models(directory)
                self.assert_state_equal(restored_mac.agent.state_dict(), expected_model)
                self.assert_state_equal(restored.optimizer.state_dict(), expected_optimizer)
                self.assert_state_equal(
                    restored.value_normalizer.state_dict(), learner.value_normalizer.state_dict()
                )
                if name == "commformer":
                    self.assert_state_equal(
                        restored.edge_optimizer.state_dict(), learner.edge_optimizer.state_dict()
                    )

    def test_maddpg_restores_critic_and_critic_optimizer(self) -> None:
        """Resuming MADDPG must not combine the saved policy with a newly randomized critic.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("maddpg", "maddpg_ns"):
            with self.subTest(algorithm=name):
                args = config(name)
                scheme, groups, _, _ = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                self.populate_optimizer(learner.critic_optimiser)
                _, restored, _ = make_learner(args, scheme, groups)
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    restored.load_models(directory)
                self.assert_state_equal(restored.critic.state_dict(), learner.critic.state_dict())
                self.assert_state_equal(
                    restored.target_critic.state_dict(), learner.target_critic.state_dict()
                )
                self.assert_state_equal(
                    restored.critic_optimiser.state_dict(), learner.critic_optimiser.state_dict()
                )

    def test_mixers_require_the_saved_target_network(self) -> None:
        """Restore the delayed mixer exactly and reject a missing target checkpoint.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("qmix", "ices", "maser", "qtran"):
            with self.subTest(algorithm=name):
                args = config(name)
                scheme, groups, _, _ = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                with torch.no_grad():
                    for parameter in learner.mixer.parameters():
                        parameter.add_(0.25)
                _, restored, _ = make_learner(args, scheme, groups)
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    restored.load_models(directory)
                    self.assert_state_equal(
                        restored.target_mixer.state_dict(), learner.target_mixer.state_dict()
                    )
                    (Path(directory) / "targets.th").unlink()
                    with self.assertRaisesRegex(FileNotFoundError, "targets.th"):
                        restored.load_models(directory)

    def test_auxiliary_checkpoint_components_are_required(self) -> None:
        """Reject incomplete vector checkpoints for ICES and CDS.

        Returns:
            None: Each error identifies the missing component.
        """
        for name, filename in (
            ("ices", "intrinsic.th"),
            ("cds", "cds_predictor_optimizers.th"),
            ("cds", "cds_targets.th"),
        ):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                _, _, learner, _ = rollout(name)
                learner.save_models(directory)
                (Path(directory) / filename).unlink()
                with self.assertRaisesRegex(FileNotFoundError, filename):
                    learner.load_models(directory)

    def test_target_schedule_and_networks_must_match(self) -> None:
        """Reject partial target state even when the checkpoint file exists.

        Returns:
            None: Missing counters and networks both fail before a target refresh.
        """
        _, _, learner, _ = rollout("qmix")
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            path = Path(directory) / "targets.th"
            saved = torch.load(path, map_location="cpu")
            for section, key in (("counters", "training_steps"), ("targets", "mixer")):
                with self.subTest(section=section):
                    incomplete = copy.deepcopy(saved)
                    del incomplete[section][key]
                    torch.save(incomplete, path)
                    with self.assertRaisesRegex(ValueError, key):
                        learner.load_models(directory)

    def test_maven_loads_the_saved_target_agent(self) -> None:
        """MAVEN restores its target agent through the agent module, not a nonexistent controller API.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config("maven")
        scheme, groups, _, _ = make_data(args)
        _, learner, _ = make_learner(args, scheme, groups)
        with torch.no_grad():
            for parameter in learner.target_mac.parameters():
                parameter.add_(0.25)
        _, restored, _ = make_learner(args, scheme, groups)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored.load_models(directory)
        self.assert_state_equal(
            restored.target_mac.agent.state_dict(), learner.target_mac.agent.state_dict()
        )

    def test_happo_restores_each_agents_value_normalization(self) -> None:
        """A restored normalized critic must retain the scale used to interpret its predictions.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, _, learner, _ = rollout("happo")
        for index, unit in enumerate(learner.learners):
            unit.value_normalizer(torch.tensor([[2.0 + index], [8.0 + index]]))
        _, _, restored, _ = rollout("happo")
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored.load_models(directory)
        for old, new in zip(learner.learners, restored.learners):
            self.assert_state_equal(
                new.value_normalizer.state_dict(), old.value_normalizer.state_dict()
            )

    def test_emc_restores_its_curiosity_models(self) -> None:
        """EMC checkpoints retain the auxiliary predictor and its optimizer alongside the main policy.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config("emc")
        scheme, groups, _, _ = make_data(args)
        _, learner, _ = make_learner(args, scheme, groups)
        self.populate_optimizer(learner.vdn_learner.predict_optimiser)
        _, restored, _ = make_learner(args, scheme, groups)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored.load_models(directory)
        self.assert_state_equal(
            restored.vdn_learner.predict_mac.agent.state_dict(),
            learner.vdn_learner.predict_mac.agent.state_dict(),
        )
        self.assert_state_equal(
            restored.vdn_learner.predict_optimiser.state_dict(),
            learner.vdn_learner.predict_optimiser.state_dict(),
        )


if __name__ == "__main__":
    unittest.main()
