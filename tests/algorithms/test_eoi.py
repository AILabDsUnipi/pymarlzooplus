from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from pymarlzooplus.utils.runtime.config_utils import validate_algorithm_config
from tests.helpers.component_helpers import (
    AlgorithmCase,
    assert_nested_equal,
    collect_actions,
    make_case,
    seed_everything,
    train_case,
)


QMIX = {
    "learner": "q_learner",
    "agent_output_type": "q",
    "action_selector": "epsilon_greedy",
}


class TestEOI(unittest.TestCase):
    """Check how the EOI classifier changes MAA2C and QMIX targets and actions."""

    def setUp(self) -> None:
        """Fix the network initialization and action sampling for each test.

        Returns:
            None: Uses the shared tiny CPU fixtures.
        """
        seed_everything()

    def controlled_case(self, mode: str, qmix: bool = False) -> AlgorithmCase:
        """Build a terminal transition with a known reward and identity distribution.

        Args:
            mode: EOI integration to exercise.
            qmix: Select the documented QMIX options instead of the default MAA2C.

        Returns:
            A two-agent case. The classifier assigns the correct identities
            probabilities 0.75 and 0.5 at the current observations and 0.5 at
            both final observations. The shared task reward is 2.
        """
        case = make_case(
            "eoi",
            eoi_mode=mode,
            eoi_intrinsic_reward_coef=0.4,
            standardise_rewards=False,
            learner_log_interval=1,
            **(QMIX if qmix else {}),
        )
        validate_algorithm_config(case.args)
        case.batch = case.batch[:, :2]
        case.batch["terminated"][:, 0] = 1
        case.batch["reward"][:, 0] = 2.0
        case.batch["obs"].zero_()
        case.batch["obs"][:, 0, 0, 0] = math.log(3)
        net = case.explorer.eoi_net
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
            for layer in (net.fc1, net.fc2, net.fc3):
                layer.weight[0, 0] = 1.0
        collect_actions(case)
        return case

    def test_maa2c_learns_from_individual_bonuses(self) -> None:
        """Exercise the actual n-step return builder with distinct classifier scores.

        Returns:
            None: Shaping changes each agent's target independently, while the
            original task reward and the classifier gradient remain untouched.
        """
        case = self.controlled_case("reward_shaping")
        task_reward = case.batch["reward"].clone()
        learner = case.learner
        with mock.patch.object(learner, "nstep_returns", wraps=learner.nstep_returns) as build:
            train_case(case)
        rewards = build.call_args.args[0]
        expected = torch.tensor([2.3, 2.2]).expand(case.batch.batch_size, 1, 2)
        torch.testing.assert_close(rewards, expected)
        self.assertAlmostEqual(learner.logger.stats["target_mean"], 2.25, places=5)
        self.assertFalse(rewards.requires_grad)
        self.assertTrue(all(p.grad is None for p in case.explorer.eoi_net.parameters()))
        torch.testing.assert_close(case.batch["reward"], task_reward)
        self.assertNotIn("eoi_override", case.batch.scheme)

    def test_qmix_uses_one_team_reward_and_updates_the_mixer(self) -> None:
        """Check both QMIX integrations against known terminal TD targets.

        Returns:
            None: Exploration uses the unmodified task reward. Shaping averages
            the two probabilities, with no second scaling by the number of agents.
        """
        for mode, expected in (("reward_shaping", 2.25), ("exploration", 2.0)):
            with self.subTest(mode=mode):
                case = self.controlled_case(mode, qmix=True)
                self.assertEqual(case.args.mixer, "qmix")
                self.assertNotIn("eoi_override", case.batch.scheme)
                task_reward = case.batch["reward"].clone()
                mixer = case.learner.mixer
                before = [p.detach().clone() for p in mixer.parameters()]
                train_case(case)
                self.assertAlmostEqual(case.learner.logger.stats["target_mean"], expected, places=5)
                self.assertTrue(
                    any(not torch.equal(p, q) for p, q in zip(before, mixer.parameters()))
                )
                self.assertTrue(all(torch.isfinite(p).all() for p in mixer.parameters()))
                self.assertTrue(all(p.grad is None for p in case.explorer.eoi_net.parameters()))
                torch.testing.assert_close(case.batch["reward"], task_reward)

    def test_shaping_uses_fresh_scores_and_excludes_padding(self) -> None:
        """Check classifier alignment and minibatch boundaries on repeated replay.

        Returns:
            None: Invalid rows never enter the classifier or reward statistics.
            A change to the classifier affects the next update on the same batch.
        """
        case = make_case("eoi", eoi_batch_size=5)
        self.assertEqual(case.args.eoi_mode, "reward_shaping")
        self.assertEqual(case.args.learner, "actor_critic_learner")
        case.batch["filled"][0, 3:] = 0
        case.batch["terminated"][0, 1] = 1
        case.batch["reward"][0, 2:] = 1e6
        explorer = case.explorer
        net = explorer.eoi_net
        with mock.patch.object(net, "forward", wraps=net.forward) as forward:
            explorer.train(case.batch)
            self.assertEqual([len(c.args[0]) for c in forward.call_args_list], [5, 5, 2])
            self.assertTrue(all(c.args[0].size(1) == 3 for c in forward.call_args_list))
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
            net.fc3.bias[0] = math.log(3)
        scores = explorer.get_intrinsic_rewards(case.batch)
        self.assertFalse(scores.requires_grad)
        torch.testing.assert_close(scores[0, 2:], torch.zeros_like(scores[0, 2:]))
        torch.testing.assert_close(scores[1], torch.tensor([0.75, 0.25]).expand(4, 2))
        train_case(case)
        moments = case.learner.rew_ms
        expected = 0.1 * torch.tensor([0.75, 0.25])
        task_mean = torch.cat((case.batch["reward"][0, :2], case.batch["reward"][1, :4])).mean()
        torch.testing.assert_close(moments.mean, (task_mean + expected) * (6 / moments.count))
        with torch.no_grad():
            net.fc3.bias.zero_()
        updated = explorer.get_intrinsic_rewards(case.batch)
        torch.testing.assert_close(updated[1], torch.full_like(updated[1], 0.5))

    def test_shaping_checkpoint_requires_only_the_classifier(self) -> None:
        """Save, restore and resume the classifier without intrinsic value files.

        Returns:
            None: The next classifier update matches the uninterrupted run.
        """
        case = make_case("eoi")
        explorer = case.explorer
        self.assertIsNone(explorer.ivf)
        self.assertIsNone(explorer.ivf_tar)
        self.assertIsNone(explorer.trainer.eoi_trainer.optimizer_ivf)
        before = [p.detach().clone() for p in explorer.eoi_net.parameters()]
        explorer.train(case.batch)
        self.assertTrue(
            any(not torch.equal(p, q) for p, q in zip(before, explorer.eoi_net.parameters()))
        )
        restored = make_case("eoi").explorer
        with tempfile.TemporaryDirectory() as directory:
            explorer.save_models(directory)
            self.assertEqual(
                {p.name for p in Path(directory).iterdir()},
                {"eoi_net.th", "eoi_optimizer.th"},
            )
            restored.load_models(directory)
        for instance in (explorer, restored):
            instance.train(case.batch)
        assert_nested_equal(self, explorer.eoi_net.state_dict(), restored.eoi_net.state_dict())
        assert_nested_equal(
            self,
            explorer.trainer.eoi_trainer.optimizer_eoi.state_dict(),
            restored.trainer.eoi_trainer.optimizer_eoi.state_dict(),
        )
