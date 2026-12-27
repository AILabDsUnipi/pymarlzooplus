"""Intrinsic-reward, predictor, skill-policy, and explorer checkpoint contracts."""

import copy
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.distributions import Normal, kl_divergence

from tests.helpers.component_helpers import (
    EXPLORERS,
    assert_nested_equal,
    make_case,
    seed_everything,
)


class TestExplorationComponents(unittest.TestCase):
    def setUp(self):
        seed_everything()

    def test_all_explorer_registrations_have_cases(self):
        self.assertEqual(set(EXPLORERS), {"eoi", "maven", "ices"})

    def test_eoi_identity_probabilities_and_masked_action_overrides(self) -> None:
        """Check legal overrides during training and unchanged actions in evaluation.

        Returns:
            None: Verifies the identity distribution and original observation arrays.
        """
        case = make_case(
            "eoi",
            eoi_mode="exploration",
            eoi_exploration_episode_prob=1,
            eoi_action_override_prob=1,
        )
        explorer = case.explorer
        probabilities = explorer.eoi_net(torch.randn(5, 3))
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(5))
        self.assertTrue(torch.all(probabilities >= 0))
        data = {
            "obs": case.batch["obs"][:, 0].numpy().copy(),
            "avail_actions": np.tile(np.array([[0, 1, 0], [1, 0, 0]]), (2, 1, 1)),
        }
        original_observations = data["obs"].copy()
        actions = torch.tensor([[1, 0], [1, 0]])
        for t in (0, 1):
            selected = explorer.select_actions(actions.clone(), t, False, data)
            torch.testing.assert_close(selected, actions)
        torch.testing.assert_close(explorer.select_actions(actions.clone(), 0, True, data), actions)
        np.testing.assert_array_equal(data["obs"], original_observations)

    def test_eoi_identity_log_prob_gradients(self) -> None:
        """Check each classifier loss against its FP64 gradient for a known label.

        Returns:
            None. A gap of 23 puts the true label below the released stabilizer.
            At 120 its FP32 probability vanishes, but the logits update still
            increases its score. Both checks include the entropy derivative.
        """
        for mode in ("original", "logits"):
            for gap in (1.0, 23.0, 120.0):
                with self.subTest(mode=mode, gap=gap):
                    case = make_case("eoi", eoi_log_prob_mode=mode)
                    trainer = case.explorer.trainer.eoi_trainer
                    head = case.explorer.eoi_net.fc3
                    with torch.no_grad():
                        head.weight.zero_()
                        head.bias.copy_(torch.tensor([0.0, -gap]))
                    before = head.bias.detach().clone()
                    scores = before.double().requires_grad_()
                    p = scores.softmax(0)
                    log_p = (p + 1e-8).log() if mode == "original" else scores.log_softmax(0)
                    # The true identity is 1. Both terms average over the two classes.
                    loss = -log_p[1] / 2 - case.args.eoi_entropy_coef * (p * log_p).mean()
                    expected = torch.autograd.grad(loss, scores)[0].float()
                    features = torch.zeros(1, trainer.n_feature, requires_grad=True)
                    trainer.train_identity(features, torch.tensor([[0.0, 1.0]]))

                    self.assertIsNone(features.grad)
                    torch.testing.assert_close(head.bias.grad, expected, rtol=1e-5, atol=1e-7)
                    self.assertTrue(torch.isfinite(head.bias).all())
                    if mode == "original" and gap == 120:
                        self.assertTrue(torch.equal(head.bias, before))
                    else:
                        self.assertGreater(head.bias[1].item(), before[1].item())

    def test_eoi_successor_availability_and_terminal_bootstrap(self) -> None:
        """Only legal successors on continuing or truncated rows affect the IVF gradient."""
        for terminal in (True, False):
            case = make_case("eoi", eoi_mode="exploration", eoi_batch_size=16)
            trainer = case.explorer.trainer.eoi_trainer
            trainer.gamma = 1.0
            trainer.alpha_intrinsic_r = 0.0
            case.batch = case.batch[:, :2]
            case.batch["actions"].zero_()
            case.batch["terminated"][:, 0] = int(terminal)
            case.batch["avail_actions"][:, 1] = 0
            if not terminal:
                case.batch["avail_actions"][:, 1, :, 0] = 1
            with torch.no_grad():
                for model in (trainer.ivf, trainer.ivf_tar):
                    for parameter in model.parameters():
                        parameter.zero_()
                trainer.ivf_tar.fc3.bias.copy_(torch.tensor([1.0, 0.0, 100.0]))
            case.explorer.train(case.batch)
            expected = 0.0 if terminal else -2.0 / 3.0
            self.assertAlmostEqual(float(trainer.ivf.fc3.bias.grad.sum()), expected, places=6)

    def test_eoi_keeps_original_worker_flags_when_batches_shrink(self) -> None:
        """Test either survivor against opposite exploration choices in compact row zero."""
        case = make_case("eoi", eoi_mode="exploration", eoi_action_override_prob=1)
        explorer = case.explorer
        explorer.ivf_flag = [False, True]
        data = {
            "obs": case.batch["obs"][:1, 0].numpy(),
            "avail_actions": np.tile(np.array([0, 1, 0]), (1, 2, 1)),
        }
        for worker in (0, 1):
            data["worker_ids"] = [worker]
            actions = torch.zeros(1, 2, dtype=torch.long)
            selected = explorer.select_actions(actions, 3, False, data)
            self.assertEqual(int(selected.sum()), worker)

    def test_eoi_trains_all_valid_transitions_including_terminal_and_remainder(self) -> None:
        """Check the exploration minibatches from unequal episode lengths.

        Returns:
            None: Every valid agent transition appears once in storage order.
        """
        case = make_case("eoi", eoi_mode="exploration", eoi_batch_size=5)
        case.batch["terminated"][0].zero_()
        case.batch["terminated"][0, 1] = 1
        case.batch["filled"][0, 3:] = 0
        trainer = case.explorer.trainer.eoi_trainer
        expected = np.concatenate(
            (
                case.batch["obs"][0, :2].reshape(-1, 3).numpy(),
                case.batch["obs"][1, :4].reshape(-1, 3).numpy(),
            )
        )
        with mock.patch.object(trainer, "train", wraps=trainer.train) as update:
            case.explorer.train(case.batch)
        self.assertEqual([len(c.args[0]) for c in update.call_args_list], [5, 5, 2])
        actual = np.concatenate([call.args[0][:, :3] for call in update.call_args_list])
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(all(p.grad is None for p in case.explorer.ivf_tar.parameters()))

    def test_eoi_checkpoint_restores_networks_and_both_optimizers(self) -> None:
        """Switch classifier scoring when restoring an exploration checkpoint.

        Returns:
            None. The live and target networks, optimizer moments and detached
            identity rewards agree immediately after the switch.
        """
        case = make_case("eoi", eoi_mode="exploration")
        case.explorer.train(case.batch)
        restored = make_case("eoi", eoi_mode="exploration", eoi_log_prob_mode="logits").explorer
        with tempfile.TemporaryDirectory() as directory:
            case.explorer.save_models(directory)
            restored.load_models(directory)
            with self.assertRaisesRegex(ValueError, "eoi_mode"):
                make_case("eoi", eoi_mode="reward_shaping").explorer.load_models(directory)
        for name in ("eoi_net", "ivf", "ivf_tar"):
            assert_nested_equal(
                self, vars(restored)[name].state_dict(), vars(case.explorer)[name].state_dict()
            )
        for name in ("optimizer_eoi", "optimizer_ivf"):
            before = vars(case.explorer.trainer.eoi_trainer)[name].state_dict()
            self.assertTrue(before["state"])
            assert_nested_equal(self, vars(restored.trainer.eoi_trainer)[name].state_dict(), before)
        rewards = restored.get_intrinsic_rewards(case.batch)
        self.assertFalse(rewards.requires_grad)
        torch.testing.assert_close(rewards, case.explorer.get_intrinsic_rewards(case.batch))

    def test_eoi_and_maven_resume_their_own_rates_and_adam_moments(self) -> None:
        """Check separate EOI classifier, IVF and MAVEN bandit rates on real updates.

        Returns:
            None. Both EOI rates differ from the main learner rate. The MAVEN
            selector inherits the new main rate and retains its bandit moments.
        """
        eoi = make_case("eoi", eoi_mode="exploration")
        eoi.explorer.train(eoi.batch)
        resumed = make_case(
            "eoi",
            eoi_mode="exploration",
            lr=0.001,
            eoi_lr=0.0002,
            ivf_lr=0.0003,
        )
        with tempfile.TemporaryDirectory() as directory:
            eoi.explorer.save_models(directory)
            with self.assertLogs("pymarlzooplus", level="WARNING"):
                resumed.explorer.load_models(directory)
        before = eoi.explorer.trainer.eoi_trainer
        after = resumed.explorer.trainer.eoi_trainer
        for original, loaded, expected in (
            (before.optimizer_eoi, after.optimizer_eoi, 0.0002),
            (before.optimizer_ivf, after.optimizer_ivf, 0.0003),
        ):
            self.assertTrue(original.state)
            self.assertEqual(loaded.param_groups[0]["lr"], expected)
            assert_nested_equal(self, loaded.state_dict()["state"], original.state_dict()["state"])

        maven = make_case("maven", bandit_batch_size=2, bandit_update_epochs=1)
        states = maven.batch["state"][:, 0]
        maven.explorer.train(states, maven.explorer.sample(states), [1.0, -1.0], 10)
        bandit = make_case("maven", lr=0.000073).explorer
        with tempfile.TemporaryDirectory() as directory:
            maven.explorer.save_models(directory)
            with self.assertLogs("pymarlzooplus", level="WARNING"):
                bandit.load_models(directory)
        self.assertEqual(bandit.optimizer.param_groups[0]["lr"], 0.000073)
        self.assertTrue(bandit.optimizer.state)
        assert_nested_equal(
            self,
            bandit.optimizer.state_dict()["state"],
            maven.explorer.optimizer.state_dict()["state"],
        )

    def test_maven_samples_on_the_rollout_device(self) -> None:
        """Check skill placement at episode start and after collection.

        Returns:
            None: Verifies the rollout and the bandit's CPU copy of each skill.
        """
        from pymarlzooplus.utils.learning.exploration_utils import MavenHooks

        case = make_case("maven", bandit_update_epochs=1, bandit_batch_size=2)
        if torch.cuda.is_available():
            case.explorer.cuda()
            case.batch.to("cuda")
        hooks = MavenHooks(case.explorer)
        # On CPU, a redundant .cpu() would leave both values and device unchanged.
        with torch.no_grad(), mock.patch.object(
            torch.Tensor, "cpu", side_effect=AssertionError("Unexpected rollout transfer")
        ):
            skills = hooks.episode_start(case.batch)
        self.assertEqual(skills.device, next(case.explorer.policy.parameters()).device)
        torch.testing.assert_close(skills, case.batch["noise"][:, 0])

        hooks.after_collection(case.batch, [1.0, -1.0], 10)
        history = torch.stack([skill for _, skill, _ in case.explorer.buffer])
        torch.testing.assert_close(history, skills.cpu())

    def test_maven_retains_only_independent_initial_features(self) -> None:
        """Fill the deque twice and release the rollout storage and its gradients."""
        case = make_case("maven", bandit_buffer_size=2, bandit_update_epochs=1)
        states = case.batch["state"][:, 0].requires_grad_()
        skills = case.explorer.sample(states)
        for step in (10, 20):
            case.explorer.train(states, skills, [1.0, -1.0], step)
        self.assertEqual(len(case.explorer.buffer), 2)
        expected = states.detach().clone()
        with torch.no_grad():
            states.zero_()
        for index, (state, skill, reward) in enumerate(case.explorer.buffer):
            torch.testing.assert_close(state, expected[index])
            for value in (state, skill, reward):
                self.assertEqual(value.device.type, "cpu")
                self.assertFalse(value.requires_grad)
                self.assertEqual(
                    value.untyped_storage().nbytes(), value.numel() * value.element_size()
                )

    def test_maven_replayed_skill_gradients(self) -> None:
        """Compare a rewarded skill's bandit update with an FP64 log-softmax reference.

        Returns:
            None. Both modes agree at ordinary probabilities. Only the logits
            mode retains the gradient below FP32 epsilon and after underflow.
        """
        for mode in ("original", "logits"):
            for gap in (1.0, 20.0, 120.0):
                with self.subTest(mode=mode, gap=gap):
                    case = make_case(
                        "maven",
                        num_latent_skills=2,
                        bandit_batch_size=1,
                        bandit_update_epochs=1,
                        bandit_log_prob_mode=mode,
                    )
                    explorer = case.explorer
                    # The recorded skill is now less likely than its alternative.
                    # A single record removes randomness from replay sampling.
                    states = case.batch["state"][:1, 0]
                    skill = torch.tensor([[0.0, 1.0]])
                    head = explorer.policy.affine2
                    with torch.no_grad():
                        head.weight.zero_()
                        head.bias.copy_(torch.tensor([0.0, -gap]))
                    before = head.bias.detach().clone()
                    scores = before.double().requires_grad_()
                    loss = (case.args.bandit_entropy_coef - 1.0) * scores.log_softmax(0)[1]
                    expected = torch.autograd.grad(loss, scores)[0].float()
                    explorer.train(states, skill, [1.0], 10)

                    if mode == "original" and gap >= 20:
                        self.assertTrue(torch.equal(head.bias.grad, torch.zeros_like(before)))
                        self.assertTrue(torch.equal(head.bias, before))
                    else:
                        torch.testing.assert_close(head.bias.grad, expected)
                        self.assertGreater(head.bias[1].item(), before[1].item())
                    self.assertTrue(torch.isfinite(head.bias).all())

    def test_maven_skill_policy_sampling_learning_and_checkpoint(self) -> None:
        """Switch replay scoring modes while restoring a trained skill policy.

        Returns:
            None. Weights, optimizer moments and seeded rollout draws survive
            the switch from the released calculation to logits.
        """
        case = make_case("maven", bandit_batch_size=2, bandit_update_epochs=1)
        explorer = case.explorer
        states = case.batch["state"][:, 0]
        probabilities = explorer.policy(states)
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(2))
        skills = explorer.sample(states)
        self.assertEqual(skills.shape, (2, case.args.num_latent_skills))
        self.assertTrue(torch.all((skills == 0) | (skills == 1)))
        torch.testing.assert_close(skills.sum(-1), torch.ones(2))
        before = [p.detach().clone() for p in explorer.policy.parameters()]
        explorer.train(states, skills, [1.0, -1.0], 10)
        self.assertTrue(
            any(not torch.equal(p, q) for p, q in zip(before, explorer.policy.parameters()))
        )
        restored = make_case(
            "maven",
            bandit_batch_size=2,
            bandit_update_epochs=1,
            bandit_log_prob_mode="logits",
        ).explorer
        with tempfile.TemporaryDirectory() as directory:
            explorer.save_models(directory)
            restored.load_models(directory)
        assert_nested_equal(self, restored.policy.state_dict(), explorer.policy.state_dict())
        assert_nested_equal(self, restored.optimizer.state_dict(), explorer.optimizer.state_dict())
        torch.testing.assert_close(restored.policy(states), explorer.policy(states))
        rng = torch.get_rng_state()
        expected = explorer.sample(states)
        torch.set_rng_state(rng)
        self.assertTrue(torch.equal(restored.sample(states), expected))

    def test_ices_original_and_standard_intrinsic_rewards(self) -> None:
        """Check the default, the sign of the reward and averaging before the exponential."""
        # Both latent scales shrink by 15% for agent 0. For agent 1, the first
        # mean shifts by one and the second scale doubles.
        p_mean = torch.zeros(1, 2)
        p_scale = torch.tensor([[1.0, 2.0]])
        q_mean = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        q_scale = torch.tensor([[0.85, 1.7], [1.0, 4.0]])
        # The authors' SMAC and GRF helpers give a negative score for agent 0.
        original = torch.tensor([-0.0424237311, 0.5625])
        standard = kl_divergence(Normal(p_mean, p_scale), Normal(q_mean, q_scale)).mean(-1)
        for mode, scores in ((None, original), ("original", original), ("standard", standard)):
            with self.subTest(mode=mode):
                overrides = {} if mode is None else {"intrinsic_kl_mode": mode}
                case = make_case("ices", **overrides)
                self.assertEqual(case.args.intrinsic_kl_mode, mode or "original")
                steps = case.batch.batch_size * (case.batch.max_seq_length - 1)
                full = (p_mean.expand(steps, -1), p_scale.expand(steps, -1), None, None)
                local = (q_mean.repeat(steps, 1), q_scale.repeat(steps, 1), None, None)
                model = case.explorer.world_model
                with mock.patch.object(model, "model_global", return_value=full), mock.patch.object(
                    model, "model_local", return_value=local
                ):
                    rewards = case.explorer.get_intrinsic_rewards(case.batch)
                expected = 1.0 - torch.exp(-scores)
                torch.testing.assert_close(rewards, expected.expand_as(rewards))
                self.assertFalse(rewards.requires_grad)

    def test_ices_divergence_matches_gaussian_kl_for_unequal_scales(self) -> None:
        """Check nonnegative scores against the Gaussian KL for shifted and scaled priors."""
        explorer = make_case("ices", intrinsic_kl_mode="standard").explorer
        zeros = torch.zeros(1, 2)
        p_scale = torch.tensor([[1.0, 2.0]])
        q_scale = torch.tensor([[2.0, 1.0]])
        torch.testing.assert_close(
            explorer._kl_div(zeros, p_scale, zeros, q_scale), torch.tensor([0.5625])
        )
        p_mean = torch.tensor([[0.0, 1.0], [-1.0, 0.5]])
        q_mean = torch.tensor([[0.3, -1.0], [1.5, 2.0]])
        p_scale = torch.tensor([[1.0, 0.7], [2.0, 1.0]])
        q_scale = torch.tensor([[0.85, 1.3], [0.5, 0.9]])
        near = explorer._kl_div(zeros, torch.ones_like(zeros), zeros, torch.full_like(zeros, 0.85))
        self.assertGreater(near.item(), 0.0)
        expected = kl_divergence(Normal(p_mean, p_scale), Normal(q_mean, q_scale)).mean(-1)
        torch.testing.assert_close(explorer._kl_div(p_mean, p_scale, q_mean, q_scale), expected)
        torch.testing.assert_close(
            explorer._kl_div(p_mean, p_scale, p_mean, p_scale), torch.zeros(2)
        )

    def test_cds_predictors_mask_gradients_and_restore_auxiliary_optimizer_state(self):
        case = make_case("cds")
        explorer = case.learner.explorer
        for with_id in (False, True):
            predictor = (
                explorer.eval_predict_with_id if with_id else explorer.eval_predict_without_id
            )
            width = (
                case.args.hidden_dim
                + 3
                + case.args.n_actions
                + (case.args.n_agents if with_id else 0)
            )
            inputs = torch.randn(2, 4, width)
            targets = torch.randn(2, 4, 3)
            ids = torch.nn.functional.one_hot(torch.arange(4) % 2, 2).float().expand(2, -1, -1)
            extra = (ids,) if with_id else ()
            prediction = predictor(inputs, *extra)
            expected = -(prediction - targets).square().sum(-1, keepdim=True)
            torch.testing.assert_close(predictor.get_log_pi(inputs, targets, *extra), expected)
            before = copy.deepcopy(predictor.state_dict())
            predictor.update(inputs, targets, *extra, torch.zeros(2, 4, 1))
            assert_nested_equal(self, predictor.state_dict(), before)
            predictor.update(inputs, targets, *extra, torch.ones(2, 4, 1))
            self.assertTrue(
                any(not torch.equal(v, before[k]) for k, v in predictor.state_dict().items())
            )
        explorer.update_targets()
        restored = make_case("cds").learner.explorer
        with tempfile.TemporaryDirectory() as directory:
            explorer.save_models(directory)
            restored.load_models(directory)
        for suffix in ("with_id", "without_id"):
            live = vars(explorer)["eval_predict_" + suffix]
            loaded = vars(restored)["eval_predict_" + suffix]
            assert_nested_equal(self, loaded.state_dict(), live.state_dict())
            assert_nested_equal(self, loaded.optimizer.state_dict(), live.optimizer.state_dict())
            assert_nested_equal(
                self, vars(restored)["target_predict_" + suffix].state_dict(), live.state_dict()
            )


if __name__ == "__main__":
    unittest.main()
