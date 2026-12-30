from __future__ import annotations

import copy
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
    """Check how EOI changes MAA2C and QMIX targets, actions and gradients."""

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
        """Check all QMIX integrations against known terminal TD targets.

        Returns:
            None: Exploration and auxiliary gradients retain task rewards. Shaping averages
            the two probabilities, with no second scaling by the number of agents.
        """
        for mode, expected in (
            ("reward_shaping", 2.25),
            ("exploration", 2.0),
            ("auxiliary_gradient", 2.0),
        ):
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

    def test_identity_update_with_one_confidently_wrong_prediction(self) -> None:
        """Check the direction of a real classifier step for every supported integration.

        Returns:
            None. With a shared feature, the released loss favors the easy row.
            Log-softmax restores the other row's influence on the same weights.
        """
        for options, mode in (
            ({}, "reward_shaping"),
            ({}, "exploration"),
            (QMIX, "reward_shaping"),
            (QMIX, "exploration"),
            (QMIX, "auxiliary_gradient"),
        ):
            for scoring in ("original", "logits"):
                with self.subTest(learner=options, mode=mode, scoring=scoring):
                    case = make_case(
                        "eoi",
                        **options,
                        eoi_mode=mode,
                        eoi_log_prob_mode=scoring,
                        eoi_batch_size=256,
                    )
                    validate_algorithm_config(case.args)
                    # Give current and successor observations the same features so
                    # every integration fits the same two identities in one step.
                    obs = case.batch["obs"]
                    obs.zero_()
                    obs[:, :, 0, 0] = math.log(9) / 23
                    obs[:, :, 1, 0] = 1.0
                    net = case.explorer.eoi_net
                    with torch.no_grad():
                        for parameter in net.parameters():
                            parameter.zero_()
                        net.fc1.weight[0, 0] = 1.0
                        net.fc2.weight[0, 0] = 1.0
                        net.fc3.weight[0, 0] = 23.0
                    # P(0 | obs_0) = 0.9 and P(1 | obs_1) is about 1e-10.
                    before = net(obs[0, 0])[1, 1].item()
                    case.explorer.train(case.batch)
                    after = net(obs[0, 0])[1, 1].item()
                    if scoring == "original":
                        self.assertLess(after, before)
                    else:
                        self.assertGreater(after, before)

    def test_learner_defaults_and_auxiliary_validation(self) -> None:
        """Resolve defaults after learner selection and validate active options.

        Returns:
            None. Both learners default to the released classifier loss and reject
            unknown scoring modes. The auxiliary mode requires QMIX with a finite
            nonnegative coefficient.
        """
        for options, expected in (({}, "reward_shaping"), (QMIX, "exploration")):
            case = make_case("eoi", **options)
            self.assertEqual(case.args.eoi_mode, expected)
            self.assertEqual(case.args.eoi_log_prob_mode, "original")
            self.assertEqual(case.explorer.mode, expected)
            self.assertNotIn("eoi_q_values", case.batch.scheme)
            case.args.eoi_mode = "auto"
            validate_algorithm_config(case.args)
            self.assertEqual(case.args.eoi_mode, "auto")
            for invalid in ("unknown", True, 1, None):
                with self.subTest(learner=options, scoring=invalid):
                    case.args.eoi_log_prob_mode = invalid
                    with self.assertRaisesRegex(AssertionError, "eoi_log_prob_mode"):
                        validate_algorithm_config(case.args)
        with self.assertRaisesRegex(AssertionError, "requires QMIX"):
            make_case("eoi", eoi_mode="auxiliary_gradient")
        args = make_case("eoi", **QMIX, eoi_mode="auxiliary_gradient").args
        self.assertEqual(args.eoi_auxiliary_gradient_coef, 0.05)
        for bad in (-1.0, math.nan, math.inf, True, 1e-50, 1e40):
            args.eoi_auxiliary_gradient_coef = bad
            with self.assertRaisesRegex(AssertionError, "eoi_auxiliary_gradient_coef"):
                validate_algorithm_config(args)

    def test_only_active_eoi_coefficients_need_fp32_weights(self) -> None:
        """Check both shaping learners and the independent exploration mode.

        Returns:
            None. Zero is accepted as an explicit ablation in both weighted
            modes. Inactive coefficients never restrict exploration.
        """
        for options in ({}, QMIX):
            args = make_case("eoi", eoi_mode="reward_shaping", **options).args
            args.eoi_auxiliary_gradient_coef = 1e40
            args.eoi_intrinsic_reward_coef = 0.0
            validate_algorithm_config(args)
            for bad in (1e-50, 1e40):
                args.eoi_intrinsic_reward_coef = bad
                with self.assertRaisesRegex(AssertionError, "eoi_intrinsic_reward_coef"):
                    validate_algorithm_config(args)
            args.eoi_mode = "exploration"
            validate_algorithm_config(args)
        args = make_case(
            "eoi",
            eoi_mode="auxiliary_gradient",
            eoi_auxiliary_gradient_coef=0.0,
            eoi_intrinsic_reward_coef=1e40,
            **QMIX,
        ).args
        validate_algorithm_config(args)

    def test_auxiliary_values_use_behavior_live_and_target_vectors(self) -> None:
        """Calculate the scalar TD regression and the exact gradient on live Q.

        Returns:
            None. Only valid current legal actions receive the importance-weighted
            gradient. The classifier, target and fitted IVF have no remaining gradients.
        """
        case = make_case("eoi", **QMIX, eoi_mode="auxiliary_gradient", gamma=0.5, eoi_batch_size=3)
        explorer = case.explorer
        batch = case.batch[:, :3]
        batch["filled"][:, 2] = 0
        batch["terminated"][0, 0] = 1
        batch["avail_actions"].fill_(1)
        batch["avail_actions"][0, 0, 1, 0] = 0
        batch["avail_actions"][1, 1, 1] = 0
        batch["eoi_q_values"].fill_(1)
        live = torch.full_like(batch["eoi_q_values"][:, :-1], 3.0, requires_grad=True)
        delayed = torch.full_like(live, 4.0, requires_grad=True)
        with torch.no_grad():
            # p_i = 0.5. Online IVF = 10 + Q[0], delayed IVF = 2 + Q[0].
            for parameter in explorer.eoi_net.parameters():
                parameter.zero_()
            for network, bias in ((explorer.ivf, 10.0), (explorer.ivf_tar, 2.0)):
                for parameter in network.parameters():
                    parameter.zero_()
                network.fc1.weight[0, -case.args.n_actions] = 1
                network.fc1.bias[0] = bias
                network.fc2.weight[0, 0] = 1
                network.fc3.weight[0, 0] = 1
        optimizer = explorer.trainer.eoi_trainer.optimizer_ivf
        with mock.patch.object(optimizer, "step") as update:
            value, error = explorer.auxiliary_gradient(batch, live, delayed, [0.5, 1.0])
        update.assert_called_once()
        # Episode 0 terminates. Episode 1 is truncated, but its second agent
        # has no legal successor. Thus only agent 0 in episode 1 bootstraps.
        expected = (0.5 * (10.5**2 + 9.5**2) + 7.5**2 + 10.5**2) / 4
        self.assertAlmostEqual(error.item(), expected)
        self.assertFalse(error.requires_grad)
        self.assertAlmostEqual(value.item(), (0.5 * (13 + 10) + 13 + 13) / 2)
        value.backward()
        expected_grad = torch.zeros_like(live)
        expected_grad[0, 0, 0, 0] = 0.25
        expected_grad[1, 0, :, 0] = 0.5
        torch.testing.assert_close(live.grad, expected_grad)
        self.assertIsNone(delayed.grad)
        for network in (explorer.eoi_net, explorer.ivf, explorer.ivf_tar):
            self.assertTrue(all(p.grad is None for p in network.parameters()))
            self.assertTrue(all(p.requires_grad for p in network.parameters()))

    def test_auxiliary_gradient_bypasses_the_mixer_and_priorities(self) -> None:
        """Compare two identical learner updates with different auxiliary coefficients.

        Returns:
            None. Agent gradients change while team targets, mixer gradients,
            replay priorities and the independently fitted IVF agree.
        """
        case = make_case(
            "eoi",
            **QMIX,
            eoi_mode="auxiliary_gradient",
            prioritized_buffer=True,
            grad_norm_clip=1e6,
            target_update_interval_or_tau=0.25,
        )
        collect_actions(case)
        case.explorer.train(case.batch)
        baseline = copy.deepcopy(case)
        baseline.args.eoi_auxiliary_gradient_coef = 0.0
        before = [p.detach().clone() for p in case.explorer.ivf.parameters()]
        priorities = case.learner.train(case.batch, 10, 0, per_weights=[0.25, 1.0])
        reference = baseline.learner.train(baseline.batch, 10, 0, per_weights=[0.25, 1.0])
        torch.testing.assert_close(priorities, reference)
        stats = case.learner.logger.stats
        other = baseline.learner.logger.stats
        self.assertEqual(stats["target_mean"], other["target_mean"])
        self.assertAlmostEqual(
            stats["loss"],
            other["loss"] - 0.05 * stats["eoi_auxiliary_value"],
            places=5,
        )
        self.assertTrue(
            any(
                not torch.equal(p.grad, q.grad)
                for p, q in zip(case.mac.parameters(), baseline.mac.parameters())
            )
        )
        for p, q in zip(case.learner.mixer.parameters(), baseline.learner.mixer.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        assert_nested_equal(
            self,
            case.explorer.ivf.state_dict(),
            baseline.explorer.ivf.state_dict(),
        )
        self.assertTrue(
            any(not torch.equal(p, q) for p, q in zip(before, case.explorer.ivf.parameters()))
        )
        for old, live, target in zip(
            before,
            case.explorer.ivf.parameters(),
            case.explorer.ivf_tar.parameters(),
        ):
            torch.testing.assert_close(target, 0.75 * old + 0.25 * live)

    def test_auxiliary_checkpoint_restores_delayed_ivf_and_optimizer(self) -> None:
        """Resume across a hard target update using the same replay batch.

        Returns:
            None. The second update matches uninterrupted training, including
            the independent intrinsic optimizer and delayed scalar network.
        """
        options = dict(QMIX, eoi_mode="auxiliary_gradient", target_update_interval_or_tau=2)
        case = make_case("eoi", **options)
        collect_actions(case)
        case.explorer.train(case.batch)
        train_case(case)
        self.assertTrue(
            any(
                not torch.equal(p, q)
                for p, q in zip(case.explorer.ivf.parameters(), case.explorer.ivf_tar.parameters())
            )
        )
        restored = make_case("eoi", **options)
        with tempfile.TemporaryDirectory() as directory:
            case.learner.save_models(directory)
            case.explorer.save_models(directory)
            restored.learner.load_models(directory)
            restored.explorer.load_models(directory)
        restored.batch = case.batch
        for current in (case, restored):
            current.explorer.train(current.batch)
            train_case(current, t_env=20)
            assert_nested_equal(
                self,
                current.explorer.ivf.state_dict(),
                current.explorer.ivf_tar.state_dict(),
            )
        assert_nested_equal(self, case.mac.agent.state_dict(), restored.mac.agent.state_dict())
        assert_nested_equal(
            self,
            case.explorer.ivf.state_dict(),
            restored.explorer.ivf.state_dict(),
        )
        assert_nested_equal(
            self,
            case.explorer.trainer.eoi_trainer.optimizer_ivf.state_dict(),
            restored.explorer.trainer.eoi_trainer.optimizer_ivf.state_dict(),
        )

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
