"""Checkpoint round trips for learners, target networks, optimizers, and value normalization."""

import copy
import tempfile
import unittest

import torch

from tests.test_prioritized_replay import config, make_data, make_learner
from tests.test_training_regressions import rollout


class TestCheckpointRegressions(unittest.TestCase):
    """Restore trained state into freshly initialized components rather than the saved instance."""

    @classmethod
    def setUpClass(cls):
        """Use one CPU thread for the small checkpoint fixtures."""
        torch.set_num_threads(1)

    def assert_state_equal(self, actual, expected):
        """Compare nested optimizer/model state, including all tensor values."""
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
    def populate_optimizer(optimizer):
        """Create genuine optimizer moments and change weights using a deterministic gradient."""
        optimizer.zero_grad()
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = torch.full_like(parameter, 0.1)
        optimizer.step()
        optimizer.zero_grad()

    def test_transformer_checkpoints_restore_models_and_training_state(self):
        """MAT and CommFormer implement the save/load interface used by run.py."""
        for name in ("mat_dec", "commformer"):
            with self.subTest(algorithm=name):
                _, mac, learner, _ = rollout(name, use_popart=True)
                self.populate_optimizer(learner.optimizer)
                if name == "commformer":
                    self.populate_optimizer(learner.edge_optimizer)
                learner.value_normalizer(torch.tensor([[2.0], [8.0]]))
                expected_model = copy.deepcopy(mac.agent.state_dict())
                expected_optimizer = copy.deepcopy(learner.optimizer.state_dict())
                _, restored_mac, restored, _ = rollout(name, use_popart=True)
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

    def test_maddpg_restores_critic_and_critic_optimizer(self):
        """Resuming MADDPG must not combine the saved policy with a newly randomized critic."""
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
                    restored.target_critic.state_dict(), learner.critic.state_dict()
                )
                self.assert_state_equal(
                    restored.critic_optimiser.state_dict(), learner.critic_optimiser.state_dict()
                )

    def test_loaded_mixers_initialize_the_target_network(self):
        """Learners without separate target checkpoints synchronize targets from loaded weights."""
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
                    restored.target_mixer.state_dict(), learner.mixer.state_dict()
                )

    def test_maven_loads_the_saved_target_agent(self):
        """MAVEN restores its target agent through the agent module, not a nonexistent controller API."""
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

    def test_happo_restores_each_agents_value_normalization(self):
        """A restored normalized critic must retain the scale used to interpret its predictions."""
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

    def test_emc_restores_its_curiosity_models(self):
        """EMC checkpoints retain the auxiliary predictor and its optimizer alongside the main policy."""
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
