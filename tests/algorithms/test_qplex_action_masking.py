from __future__ import annotations

import math
import unittest
from typing import Optional
from unittest import mock

import torch

from tests.helpers.component_helpers import AlgorithmCase, make_case, seed_everything
from tests.algorithms.test_algorithm_configs import validate_algorithm_config
from tests.images.test_image_observations import image_rollout


class TestQplexActionMasking(unittest.TestCase):
    """Check legal bootstrap actions through real QPLEX networks and optimizer updates."""

    def _case(
        self, mixer: Optional[str], images: bool = False, double_q: bool = False
    ) -> AlgorithmCase:
        """Build constant-output networks with an analytically known bootstrap value.

        Args:
            mixer: Supported QPLEX mixer name or None for per-agent TD targets.
            images: Whether to use real CNN encoders and raw image observations.
            double_q: Whether online outputs select the target-network action.

        Returns:
            AlgorithmCase: CPU components with live Q-values zero and target values
                [1, 100, 0]. Initially only one transition and its successor are filled;
                the final observation is a truncation bootstrap. State weighting is
                disabled so the real mixer's value branch sums the two agents' values.
                The live advantage is zero because all live utilities are equal.
        """
        seed_everything(7)
        options = dict(
            mixer=mixer,
            double_q=double_q,
            standardise_rewards=False,
            gamma=1.0,
            use_mixer_state_weights=False,
        )
        if images:
            case = AlgorithmCase(*image_rollout("qplex", runner="parallel", **options))
        else:
            case = make_case("qplex", **options)
        validate_algorithm_config(case.args)
        case.batch["filled"].zero_()
        case.batch["filled"][:, :2] = 1
        case.batch["terminated"].zero_()
        case.batch["reward"].zero_()
        case.batch["actions"].zero_()
        case.batch["actions_onehot"].zero_()
        case.batch["actions_onehot"][..., 0] = 1
        case.batch["avail_actions"].fill_(1)
        with torch.no_grad():
            for controller in (case.mac, case.learner.target_mac):
                for parameter in controller.parameters():
                    parameter.zero_()
            case.learner.target_mac.agent.fc2.bias.copy_(torch.tensor([1.0, 100.0, 0.0]))
        return case

    def _assert_update(
        self, case: AlgorithmCase, expected_loss: float, expected_td_error: float
    ) -> None:
        """Check target-dependent losses, gradients, updates and one complete target unroll.

        Args:
            case: Real learner and replay data prepared with known current/target values.
            expected_loss: Mean squared TD error over valid transitions and value outputs.
            expected_td_error: Mean absolute TD error over the same entries.

        Returns:
            None: Asserts numerical targets through logged losses, finite nonzero policy
                gradients, changed weights, finite optimizer state and no target gradients.
                The target RNN visits every stored timestep once, starting at zero; hooks
                only observe calls, and replay observations/availability stay unchanged.
        """
        learner = case.learner
        policy = list(case.mac.parameters())
        before = [parameter.detach().clone() for parameter in policy]
        observations = case.batch["obs"].clone()
        availability = case.batch["avail_actions"].clone()
        with mock.patch.object(
            learner.target_mac, "forward", wraps=learner.target_mac.forward
        ) as forward:
            learner.train(case.batch, t_env=10, episode_num=0)
        self.assertAlmostEqual(learner.logger.stats["loss"], expected_loss, places=5)
        self.assertAlmostEqual(learner.logger.stats["td_error_abs"], expected_td_error, places=5)
        self.assertEqual(
            [call.kwargs["t"] for call in forward.call_args_list],
            list(range(case.batch.max_seq_length)),
        )
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, policy)))
        gradients = [parameter.grad for parameter in policy if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertTrue(any(torch.count_nonzero(gradient) for gradient in gradients))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in learner.params))
        self.assertTrue(all(math.isfinite(value) for value in learner.logger.stats.values()))
        self.assertTrue(learner.optimiser.state)
        for state in learner.optimiser.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(
            all(parameter.grad is None for parameter in learner.target_mac.parameters())
        )
        if learner.mixer is not None:
            self.assertTrue(
                all(parameter.grad is None for parameter in learner.target_mixer.parameters())
            )
        torch.testing.assert_close(case.batch["obs"], observations, rtol=0, atol=0)
        torch.testing.assert_close(case.batch["avail_actions"], availability, rtol=0, atol=0)

    def test_unavailable_maximum_is_ignored(self) -> None:
        """A truncated transition bootstraps from Q=1 while the forbidden action has Q=100."""
        for mixer in (None, "qplex"):
            for images in (False, True):
                with self.subTest(mixer=mixer, images=images):
                    case = self._case(mixer, images=images)
                    # The action is legal now but illegal in the successor observation.
                    case.batch["avail_actions"][:, 1, :, 1] = 0
                    value = 1.0 if mixer is None else float(case.args.n_agents)
                    self._assert_update(case, value**2, value)

    def test_masks_follow_each_successor_and_agent(self) -> None:
        """Ordinary and final truncated transitions use distinct legal actions per agent."""
        for mixer in (None, "qplex"):
            with self.subTest(mixer=mixer):
                case = self._case(mixer)
                case.batch["filled"][:, :3] = 1
                case.batch["avail_actions"][:, 1] = torch.tensor([[1, 0, 1], [0, 0, 1]])
                case.batch["avail_actions"][:, 2] = torch.tensor([[0, 0, 1], [1, 1, 0]])
                case.batch["actions"][:, 1] = 2
                case.batch["actions_onehot"][:, 1] = 0
                case.batch["actions_onehot"][:, 1, :, 2] = 1
                # Agent targets are [1, 0] then [0, 100]; the latter 100 is legal.
                outputs = 4.0 if mixer is None else 2.0
                self._assert_update(case, (1.0 + 100.0**2) / outputs, 101.0 / outputs)

    def test_true_termination_removes_bootstrap(self) -> None:
        """A terminal reward is learned even when every final-observation action is unavailable."""
        for mixer in (None, "qplex"):
            for images in (False, True):
                with self.subTest(mixer=mixer, images=images):
                    case = self._case(mixer, images=images)
                    case.batch["terminated"][:, 0] = 1
                    case.batch["reward"][:, 0] = 3.0
                    case.batch["avail_actions"][:, 1] = 0
                    self._assert_update(case, 9.0, 3.0)

    def test_double_q_preserves_online_action_selection(self) -> None:
        """Online and target legal argmax actions differ, distinguishing the two algorithms."""
        for double_q in (False, True):
            with self.subTest(double_q=double_q):
                case = self._case(None, double_q=double_q)
                case.batch["avail_actions"][:, 1, :, 1] = 0
                with torch.no_grad():
                    case.mac.agent.fc2.bias.copy_(torch.tensor([0.0, 100.0, 2.0]))
                    case.learner.target_mac.agent.fc2.bias.copy_(torch.tensor([5.0, 1000.0, 3.0]))
                # Double Q selects online action 2; ordinary Q selects target action 0.
                value = 3.0 if double_q else 5.0
                self._assert_update(case, value**2, value)


if __name__ == "__main__":
    unittest.main()
