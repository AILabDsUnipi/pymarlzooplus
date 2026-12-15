from __future__ import annotations

import math
import unittest

import torch
from torch import Tensor

from tests.helpers.component_helpers import AlgorithmCase, make_case, seed_everything
from tests.images.test_image_observations import image_rollout


class TestCDSNumericalStability(unittest.TestCase):
    """Check CDS policy-diversity rewards and real updates with finite, separated Q-values."""

    def setUp(self) -> None:
        """Seed model construction and create the small production CDS learner.

        Returns:
            None: Owns a fresh CPU learner and episode batch for each test.
        """
        seed_everything(11)
        self.case: AlgorithmCase = make_case("cds")

    def _probability_reference(self, utilities: Tensor, coefficient: float) -> Tensor:
        """Evaluate the original probability-space definition in double precision.

        Args:
            utilities: Finite Q-values with axes (batch, time, agents, actions). Test
                magnitudes keep all reference probabilities representable in float64.
            coefficient: Scale applied to each agent's policy logits, but not to the
                distributions forming the population mean.

        Returns:
            Tensor: Detached float64 divergences with axes (batch, agents, time, 1).
                This independent oracle uses ordinary probabilities and logarithms.
        """
        values = utilities.detach().double()
        mean_policy = values.softmax(dim=-1).mean(dim=2, keepdim=True)
        agent_policy = (coefficient * values).softmax(dim=-1)
        divergence = (agent_policy * (agent_policy.log() - mean_policy.log())).sum(dim=-1)
        return divergence.permute(0, 2, 1).unsqueeze(-1)

    def test_divergence_matches_probability_reference(self) -> None:
        """Preserve coefficient scaling, arithmetic policy averaging and all output axes."""
        utilities = torch.arange(120, dtype=torch.float64).sin().reshape(2, 3, 4, 5) * 3
        utilities.requires_grad_()
        saved = utilities.detach().clone()
        for coefficient in (0.0, 0.5, 1.0, 2.0):
            with self.subTest(coefficient=coefficient):
                actual = self.case.learner._cds_policy_divergence(utilities, coefficient)
                expected = self._probability_reference(utilities, coefficient)
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                self.assertEqual(actual.shape, (2, 4, 3, 1))
                self.assertEqual(actual.dtype, utilities.dtype)
                self.assertEqual(actual.device, utilities.device)
                self.assertFalse(actual.requires_grad)
        torch.testing.assert_close(utilities, saved, rtol=0, atol=0)
        self.assertIsNone(utilities.grad)

    def test_extreme_values_match_double_precision_reference(self) -> None:
        """Keep rare probabilities, identical policies and disagreeing agents finite."""
        utilities = torch.tensor(
            [
                [
                    [[200.0, -200.0, 0.0], [200.0, -200.0, 0.0]],
                    [[200.0, -200.0, 0.0], [-200.0, 200.0, 0.0]],
                ],
                [
                    [[0.0, -200.0, 200.0], [200.0, 0.0, -200.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                ],
            ],
            dtype=torch.float32,
        )
        for coefficient in (0.0, 0.5, 1.0):
            with self.subTest(coefficient=coefficient):
                actual = self.case.learner._cds_policy_divergence(utilities, coefficient)
                expected = self._probability_reference(utilities, coefficient).float()
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)

    def test_agent_logit_offsets_preserve_divergence(self) -> None:
        """Independent constant shifts leave each action distribution unchanged."""
        utilities = torch.arange(24, dtype=torch.float64).cos().reshape(2, 2, 2, 3)
        offsets = torch.tensor([1000.0, -1000.0], dtype=utilities.dtype).view(1, 1, 2, 1)
        baseline = self.case.learner._cds_policy_divergence(utilities, 0.5)
        shifted = self.case.learner._cds_policy_divergence(utilities + offsets, 0.5)
        torch.testing.assert_close(shifted, baseline, rtol=1e-10, atol=1e-12)

    def test_extreme_values_keep_real_updates_finite(self) -> None:
        """Update real vector/image agents with ordinary/PER sampling and mixed endings.

        The shared Q bias reproduces the original underflow failure. Both predictors,
        the policy and the mixer retain their shipped nonzero objective coefficients.
        Every optimizer state and gradient must remain finite, policy weights must
        actually change, and detached target networks must receive no gradients.
        """
        for images in (False, True):
            for prioritized in (False, True):
                with self.subTest(images=images, prioritized=prioritized):
                    seed_everything(11)
                    if images:
                        case = AlgorithmCase(
                            *image_rollout("cds", runner="parallel", prioritized_buffer=prioritized)
                        )
                    else:
                        case = make_case("cds", prioritized_buffer=prioritized)
                    learner = case.learner
                    # The first episode truncates; the second retains true termination.
                    case.batch["terminated"][0].zero_()
                    with torch.no_grad():
                        case.mac.agent.fc2.bias.copy_(torch.tensor([200.0, -200.0, 0.0]))
                        learner.target_mac.agent.fc2.bias.copy_(case.mac.agent.fc2.bias)
                    policy = list(case.mac.parameters())
                    before = [parameter.detach().clone() for parameter in policy]
                    self.assertTrue(all(torch.isfinite(parameter).all() for parameter in policy))
                    weights = (0.25, 1.0) if prioritized else None
                    priorities = learner.train(case.batch, 10, 0, per_weights=weights)

                    self.assertTrue(learner.logger.stats)
                    for name, value in learner.logger.stats.items():
                        self.assertTrue(math.isfinite(value), name)
                    self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, policy)))
                    gradients = [
                        parameter.grad for parameter in policy if parameter.grad is not None
                    ]
                    self.assertTrue(gradients)
                    self.assertTrue(any(torch.count_nonzero(gradient) for gradient in gradients))
                    for optimizer in (
                        learner.optimiser,
                        learner.explorer.eval_predict_with_id.optimizer,
                        learner.explorer.eval_predict_without_id.optimizer,
                    ):
                        self.assertTrue(optimizer.state)
                        for group in optimizer.param_groups:
                            for parameter in group["params"]:
                                self.assertTrue(torch.isfinite(parameter).all())
                                if parameter.grad is not None:
                                    self.assertTrue(torch.isfinite(parameter.grad).all())
                        for state in optimizer.state.values():
                            for value in state.values():
                                if isinstance(value, Tensor):
                                    self.assertTrue(torch.isfinite(value).all())
                    for target in (
                        learner.target_mac.agent,
                        learner.target_mixer,
                        learner.explorer.target_predict_with_id,
                        learner.explorer.target_predict_without_id,
                    ):
                        self.assertTrue(
                            all(parameter.grad is None for parameter in target.parameters())
                        )
                    if prioritized:
                        self.assertEqual(priorities.shape, (case.batch.batch_size,))
                        self.assertTrue(torch.isfinite(torch.as_tensor(priorities)).all())
                    else:
                        self.assertIsNone(priorities)


if __name__ == "__main__":
    unittest.main()
