from __future__ import annotations

import copy
import unittest
from itertools import product
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
import torch

from tests.helpers.component_helpers import (
    AlgorithmCase,
    buffers,
    load_modules,
    make_case,
    seed_everything,
    train_case,
)
from tests.runners.test_runners import runner_case

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


(normalization,) = load_modules("components.data_processing.normalization")


class TestNormalizationMasks(unittest.TestCase):
    """Verify streaming moments and real learning with unequal-length collected episodes."""

    def _behavior_preset(self, name: str) -> str:
        """Choose a supported behavior controller without replacing the learner under test.

        Args:
            name: Learner preset being checked. MADDPG's controller lacks the parallel
                runner's ``bs`` selection argument, so its off-policy learner consumes
                real IQL behavior episodes with the same observation/action schema.

        Returns:
            str: Collection preset. MADDPG's own actors, critics and optimizers are still
            constructed and trained; its separate parallel-selector issue is not exercised.
        """
        return "iql" if name in ("maddpg", "maddpg_ns") else name

    def _case(self, name: str, rewards: bool, returns: bool) -> AlgorithmCase:
        """Construct real models with the requested normalization profile initialized.

        Args:
            name: Shipped algorithm preset. CDS retains its intrinsic reward predictors
                but isolates normalization from the regularizers covered by test_auxiliary_masks.
            rewards: Whether to initialize and use running reward statistics.
            returns: Whether to initialize and use running return statistics.

        Returns:
            AlgorithmCase: Deterministic models, optimizers and appropriately shaped moments.
        """
        seed_everything()
        case = make_case(
            name,
            standardise_rewards=rewards,
            standardise_returns=returns,
            prioritized_buffer=name != "magic",
        )
        if name == "cds":
            case.args.cds_local_q_l1_coef = 0.0
            case.learner.mixer.attention_weight.attend_reg_coef = 0.0
        return case

    def _update(
        self, case: AlgorithmCase, batch: EpisodeBatch
    ) -> Tuple[Dict[str, float], Optional[np.ndarray], List[Tensor]]:
        """Run actual learner updates and verify finite gradients and input ownership.

        Args:
            case: Real learner, with normalization configured before construction.
            batch: Collected CPU episodes including bootstrap observations and padding.

        Returns:
            Tuple: Required loss logs, detached PER priorities where supported, and cloned
            optimized parameters. All optimizer groups must perform a finite update.
        """
        learner = case.learner
        is_maddpg = case.args.name in ("maddpg", "maddpg_ns")
        groups = (learner.agent_params, learner.critic_params) if is_maddpg else (learner.params,)
        before = [[p.detach().clone() for p in group] for group in groups]
        rewards_before = batch["reward"].clone()
        filled_before = batch["filled"].clone()
        learner.log_stats_t = -case.args.learner_log_interval - 1
        torch.manual_seed(73)
        if case.args.name == "magic":
            priorities = learner.train(batch, 10, 0)
            keys = ("loss", "action_loss", "value_loss", "magic_target_return_mean")
        else:
            priorities = learner.train(batch, 10, 0, per_weights=np.full(batch.batch_size, 0.5))
            keys = (
                ("critic_loss", "pg_loss", "td_error_abs", "target_mean")
                if is_maddpg
                else ("loss", "td_error_abs", "target_mean")
            )
            self.assertEqual(priorities.shape, (batch.batch_size,))
            self.assertTrue(np.isfinite(priorities).all())
            self.assertTrue(all(p.grad is None for p in learner.target_mac.parameters()))
        for old, group in zip(before, groups):
            self.assertTrue(any(not torch.equal(left, right) for left, right in zip(old, group)))
            self.assertTrue(all(torch.isfinite(parameter).all() for parameter in group))
            gradients = [p.grad for p in group if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        torch.testing.assert_close(batch["reward"], rewards_before, equal_nan=True)
        torch.testing.assert_close(batch["filled"], filled_before, rtol=0, atol=0)
        stats = {key: float(learner.logger.stats[key]) for key in keys}
        self.assertTrue(all(np.isfinite(value) for value in stats.values()))
        return stats, priorities, [p.detach().clone() for group in groups for p in group]

    def test_audited_unit_rewards_have_the_same_mean_and_loss(self) -> None:
        """Reproduce the two-reward terminal episode whose mean was halved by padding.

        Returns:
            None: Both real IQL updates count two unit rewards and produce identical loss.
        """
        seed_everything()
        with runner_case("iql", parallel=True) as (_, runner):
            with torch.no_grad():
                batch, _ = runner.run()
            padded = self._case("iql", True, False)
            trimmed = copy.deepcopy(padded)
            first = self._update(padded, batch[0:1, :])
            second = self._update(trimmed, batch[0:1, :3])
            self.assertAlmostEqual(padded.learner.rew_ms.count, 2.0001)
            self.assertAlmostEqual(float(padded.learner.rew_ms.mean), 2 / 2.0001, places=6)
            self.assertAlmostEqual(first[0]["loss"], second[0]["loss"], places=6)
            np.testing.assert_allclose(first[1], second[1], rtol=1e-6)

    def test_profiles_preserve_moments_updates_and_priorities_across_padding(self) -> None:
        """Compare two successive updates across all affected presets and enabled profiles.

        Returns:
            None: Reward-only, return-only and combined normalization preserve valid means,
            variances, counts, losses, parameters and priorities for terminal/truncated rows.
            QPLEX/CDS expose reward normalization only. Real zero rewards remain samples.
        """
        names = (
            "iql",
            "iql_ns",
            "vdn",
            "vdn_ns",
            "qmix",
            "qmix_ns",
            "updet",
            "qplex",
            "cds",
            "maddpg",
            "maddpg_ns",
            "magic",
        )
        for name in names:
            profiles = (
                ((True, False),)
                if name in ("qplex", "cds")
                else ((True, False), (False, True), (True, True))
            )
            for terminal in (False, True):
                for reward_mode, return_mode in profiles:
                    with self.subTest(
                        name=name, terminal=terminal, rewards=reward_mode, returns=return_mode
                    ):
                        seed_everything()
                        with runner_case(
                            self._behavior_preset(name), parallel=True, time_limit=not terminal
                        ) as pair:
                            _, runner = pair
                            with torch.no_grad():
                                batch, _ = runner.run()
                            batch["reward"][0, 0] = 0.0
                            batch["reward"][0, 1] = 2.0
                            padded = self._case(name, reward_mode, return_mode)
                            trimmed = copy.deepcopy(padded)
                            expected_rewards = normalization.RunningMeanStd(shape=(1,))
                            for update in range(2):
                                first = self._update(padded, batch[0:1, :])
                                second = self._update(trimmed, batch[0:1, :3])
                                for key in first[0]:
                                    self.assertAlmostEqual(first[0][key], second[0][key], places=5)
                                for left, right in zip(first[2], second[2]):
                                    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
                                if name != "magic":
                                    np.testing.assert_allclose(first[1], second[1], rtol=1e-5)
                                if reward_mode:
                                    samples = torch.tensor([[0.0], [2.0]])
                                    if name in ("maddpg", "maddpg_ns"):
                                        # MADDPG pools scalar rewards over valid agent samples.
                                        samples = samples.repeat_interleave(padded.args.n_agents, 0)
                                    expected_rewards.update(samples)
                                    for moments in (padded.learner.rew_ms, trimmed.learner.rew_ms):
                                        torch.testing.assert_close(
                                            moments.mean, expected_rewards.mean
                                        )
                                        torch.testing.assert_close(
                                            moments.var, expected_rewards.var
                                        )
                                        self.assertEqual(moments.count, expected_rewards.count)
                                if return_mode:
                                    left, right = padded.learner.ret_ms, trimmed.learner.ret_ms
                                    torch.testing.assert_close(left.mean, right.mean)
                                    torch.testing.assert_close(left.var, right.var)
                                    self.assertEqual(left.count, right.count)
                                    self.assertEqual(left.count, 2 * (update + 1) + 1e-4)
                                    width = (
                                        1
                                        if name in ("vdn", "vdn_ns", "qmix", "qmix_ns", "updet")
                                        else padded.args.n_agents
                                    )
                                    self.assertEqual(left.mean.shape, (width,))

    def test_mixed_rollouts_ignore_nonfinite_reward_padding(self) -> None:
        """Exclude final observations and padding before normalization and return accumulation.

        Returns:
            None: Every learner family trains on six finite real rewards despite NaN/Inf
            in invalid slots; counts retain the original pooled-agent reward convention.
        """
        for name in ("iql", "qplex", "cds", "maddpg", "magic"):
            for rewards, returns in (
                ((True, False),)
                if name in ("qplex", "cds")
                else ((True, False), (False, True), (True, True))
            ):
                with self.subTest(name=name, rewards=rewards, returns=returns):
                    seed_everything()
                    with runner_case(
                        self._behavior_preset(name), parallel=True, time_limit=True
                    ) as (_, runner):
                        with torch.no_grad():
                            batch, _ = runner.run()
                        batch["reward"][0, :2, 0] = torch.tensor([0.0, 2.0])
                        batch["reward"][1, :4, 0] = torch.tensor([-2.0, 0.0, 2.0, 4.0])
                        batch["terminated"][1, 3] = 1
                        batch["reward"][0, 2:] = float("nan")
                        batch["reward"][1, 4:] = float("inf")
                        case = self._case(name, rewards, returns)
                        self._update(case, batch)
                        if rewards:
                            expected = normalization.RunningMeanStd(shape=(1,))
                            samples = torch.tensor([[0.0], [2.0], [-2.0], [0.0], [2.0], [4.0]])
                            if name == "maddpg":
                                samples = samples.repeat_interleave(case.args.n_agents, 0)
                            expected.update(samples)
                            torch.testing.assert_close(case.learner.rew_ms.mean, expected.mean)
                            torch.testing.assert_close(case.learner.rew_ms.var, expected.var)
                            self.assertEqual(case.learner.rew_ms.count, expected.count)
                        if returns:
                            self.assertEqual(case.learner.ret_ms.count, 6.0001)

    def test_magic_normalization_stages_match_discounted_targets_and_losses(self) -> None:
        """Compare all eight profiles against a three-transition calculation.

        Returns:
            None. The running transforms see three steps each. The optional
            actor transform sees six residuals and preserves the critic loss.
        """
        for rewards, returns, advantages in product((False, True), repeat=3):
            with self.subTest(rewards=rewards, returns=returns, advantages=advantages):
                seed_everything(41)
                case = make_case(
                    "magic",
                    gamma=0.5,
                    communication_graph_mode="complete",
                    standardise_rewards=rewards,
                    standardise_returns=returns,
                    standardise_advantages=advantages,
                )
                batch = case.batch
                batch["filled"][0, 2:] = 0
                batch["filled"][1, 3:] = 0
                batch["terminated"].zero_()
                batch["terminated"][0, 0] = 1
                batch["terminated"][1, 1] = 1
                mask = buffers.transition_mask(batch)
                valid = mask.squeeze(-1).bool()
                samples = torch.tensor([2.0, -2.0, 4.0])
                batch["reward"].fill_(float("nan"))
                batch["reward"][:, :-1, 0][valid] = samples

                with torch.no_grad():
                    policy, values = case.learner._policy_and_values(batch, mask)
                    actions = batch["actions"][:, :-1][valid]
                    taken = policy[valid].gather(-1, actions).squeeze(-1)
                    baseline = values[valid]
                # The two running transforms use a pseudo-count of 1e-4
                # with mean zero and variance one. Derive their first update
                # from raw second moments independently of the learner.
                if rewards:
                    mean = samples.sum() / 3.0001
                    var = (samples.square().sum() + 0.0001) / 3.0001 - mean.square()
                    samples = (samples - mean) / var.sqrt()
                targets = samples.clone()
                targets[1] += 0.5 * samples[2]
                if returns:
                    mean = targets.sum() / 3.0001
                    var = (targets.square().sum() + 0.0001) / 3.0001 - mean.square()
                    targets = (targets - mean) / var.sqrt()
                residuals = targets[:, None] - baseline
                actor = residuals
                if advantages:
                    actor = (residuals - residuals.mean()) / (residuals.std() + 1e-8)
                expected_policy = -(actor * (taken + 1e-10).log()).sum() / 3
                expected_value = residuals.square().sum() / 3

                stats, _, _ = self._update(case, batch)
                self.assertAlmostEqual(stats["action_loss"], expected_policy.item(), places=5)
                self.assertAlmostEqual(stats["value_loss"], expected_value.item(), places=5)
                self.assertAlmostEqual(stats["magic_target_return_mean"], targets.mean().item(), 5)
                if rewards:
                    self.assertEqual(case.learner.rew_ms.count, 3.0001)
                if returns:
                    self.assertEqual(case.learner.ret_ms.count, 3.0001)

    def test_magic_advantage_scaling_handles_small_constant_batches(self) -> None:
        """Check one valid agent sample and a pair of identical residuals.

        Returns:
            None. One residual stays raw. A constant pair centers to zero.
            The critic trains on both original targets in either case.
        """
        for agents, expected in ((1, 2.0), (2, 0.0)):
            with self.subTest(agents=agents):
                case = make_case(
                    "magic",
                    communication_graph_mode="complete",
                    n_agents=agents,
                    batch_size=1,
                    standardise_advantages=True,
                )
                case.batch["filled"][:, 2:] = 0
                case.batch["reward"][:, 0] = 2.0
                with torch.no_grad():
                    case.learner.critic.fc1.weight.zero_()
                    case.learner.critic.fc1.bias.zero_()
                train_case(case)
                stats = case.learner.logger.stats
                self.assertEqual(stats["advantage_mean"], expected)
                self.assertEqual(stats["value_loss"], 4.0 * agents)
                self.assertTrue(np.isfinite(stats["loss"]))

    def test_maddpg_return_features_remain_separate_agents(self) -> None:
        """Check distinct per-agent targets through the real MADDPG critic update.

        Returns:
            None: Statistics merge [1, 5] and terminal [2, 2] as two feature vectors,
            preserving per-agent moments rather than flattening or broadcasting agents.
        """
        seed_everything()
        with runner_case(self._behavior_preset("maddpg"), parallel=True) as (_, runner):
            with torch.no_grad():
                batch, _ = runner.run()
            batch = batch[0:1, :3]
            batch["reward"][0, :2, 0] = torch.tensor([0.0, 2.0])
            case = self._case("maddpg", False, True)
            case.args.gamma = 0.5
            predictions = torch.tensor([[[[2.0], [10.0]], [[2.0], [10.0]]]])
            with mock.patch.object(case.learner.target_critic, "forward", return_value=predictions):
                self._update(case, batch)
            expected = normalization.RunningMeanStd(shape=(2,))
            expected.update(torch.tensor([[1.0, 5.0], [2.0, 2.0]]))
            torch.testing.assert_close(case.learner.ret_ms.mean, expected.mean)
            torch.testing.assert_close(case.learner.ret_ms.var, expected.var)
            self.assertEqual(case.learner.ret_ms.count, expected.count)

    def test_constant_features_keep_exact_moments_and_finite_gradients(self) -> None:
        """Check zero variance, a tiny positive variance and a padded row together.

        Returns:
            None. Unit scale centers just the constant coordinate. Restoration
            preserves its actual variance and subsequent nonconstant samples
            resume ordinary scaling.
        """
        values = torch.tensor(
            [[[3.0, -1e-10], [3.0, 1e-10], [float("nan"), float("inf")]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        moments = normalization.RunningMeanStd(epsilon=0, shape=(2,))
        actual = moments.update_and_normalize(values, torch.tensor([[[1], [1], [0]]]))
        expected = values.new_tensor([[[0.0, -1.0], [0.0, 1.0], [0.0, 0.0]]])
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        gradient = values.new_tensor([[[1.0, 1e10], [1.0, 1e10], [0.0, 0.0]]])
        torch.testing.assert_close(values.grad, gradient)

        restored = normalization.RunningMeanStd(shape=(2,))
        restored.load_state_dict(moments.state_dict())
        self.assertEqual(restored.var[0].item(), 0.0)
        expected_scale = values.new_tensor([1.0, 1e-10])
        torch.testing.assert_close(restored.scale, expected_scale, atol=0, rtol=1e-8)
        restored.update(values.new_tensor([[9.0, 0.0]]))
        torch.testing.assert_close(restored.var[0], values.new_tensor(8.0))
        torch.testing.assert_close(restored.scale[0], values.new_tensor(8.0).sqrt())

    def test_maddpg_restores_constant_features_before_bootstrapping(self) -> None:
        """Decode critic predictions after loading zero-variance return statistics.

        Returns:
            None. The first target retains the scaled critic predictions. The
            terminal target uses only its reward, and the optimizer stays finite.
        """
        case = self._case("maddpg", False, True)
        case.args.gamma = 0.5
        batch = case.batch[0:1, :3]
        batch["terminated"][0, :2, 0] = torch.tensor([0, 1])
        batch["reward"][0, :2, 0] = torch.tensor([0.0, 2.0])
        moments = normalization.RunningMeanStd(epsilon=0, shape=(2,))
        moments.update(torch.tensor([[2.0, 4.0]]))
        case.learner.ret_ms.load_state_dict(moments.state_dict())
        predictions = torch.tensor([[[[2.0], [10.0]], [[2.0], [10.0]]]])
        with mock.patch.object(case.learner.target_critic, "forward", return_value=predictions):
            self._update(case, batch)
        # With unit scales the next prediction decodes to [4, 14]. The
        # first coordinate then remains constant across the whole history.
        moments.update(torch.tensor([[2.0, 7.0], [2.0, 2.0]]))
        torch.testing.assert_close(case.learner.ret_ms.mean, moments.mean)
        torch.testing.assert_close(case.learner.ret_ms.var, moments.var)

    def test_empty_updates_leave_running_statistics_unchanged(self) -> None:
        """Keep empty minibatches from replacing valid moments with NaNs.

        Returns:
            None: Both public moment-update entry points preserve fresh and populated state.
        """
        for populated in (False, True):
            moments = normalization.RunningMeanStd(epsilon=0, shape=(2,))
            if populated:
                moments.update(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
            before = (moments.mean.clone(), moments.var.clone(), moments.count)
            moments.update(torch.empty(2, 0, 2))
            moments.update_from_moments(torch.full((2,), float("nan")), torch.zeros(2), 0)
            torch.testing.assert_close(moments.mean, before[0], rtol=0, atol=0)
            torch.testing.assert_close(moments.var, before[1], rtol=0, atol=0)
            self.assertEqual(moments.count, before[2])

    def test_masked_transform_preserves_features_and_gradient_ownership(self) -> None:
        """Normalize valid feature vectors while excluding nonfinite padding and its gradients.

        Returns:
            None: Exact feature moments, transformed values and input gradients; moments
            are detached, valid zero values count, and the original float64 input is intact.
        """
        values = torch.tensor(
            [[[0.0, 10.0], [2.0, 14.0], [float("nan"), float("inf")]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        before = values.detach().clone()
        mask = torch.tensor([[[1], [1], [0]]])
        moments = normalization.RunningMeanStd(epsilon=0, shape=(2,))
        actual = moments.update_and_normalize(values, mask)
        expected = torch.tensor([[[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]]).double()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(moments.mean, torch.tensor([1.0, 12.0]).double())
        torch.testing.assert_close(moments.var, torch.tensor([1.0, 4.0]).double())
        self.assertEqual(moments.count, 2)
        self.assertEqual(actual.device, values.device)
        self.assertFalse(moments.mean.requires_grad)
        self.assertFalse(moments.var.requires_grad)
        actual.sum().backward()
        expected_grad = torch.tensor([[[1.0, 0.5], [1.0, 0.5], [0.0, 0.0]]]).double()
        torch.testing.assert_close(values.grad, expected_grad)
        torch.testing.assert_close(values.detach(), before, equal_nan=True)

    def test_masked_transform_with_no_valid_rows_preserves_state(self) -> None:
        """Return zeros without contaminating moments or gradients for an empty selection.

        Returns:
            None: Fresh and populated moments survive an all-invalid nonfinite minibatch.
        """
        for populated in (False, True):
            moments = normalization.RunningMeanStd(shape=(2,))
            if populated:
                moments.update(torch.tensor([[0.0, 2.0], [4.0, 6.0]]))
            before = (moments.mean.clone(), moments.var.clone(), moments.count)
            values = torch.full((2, 3, 2), float("nan"), requires_grad=True)
            actual = moments.update_and_normalize(values, torch.zeros(2, 3, 1))
            torch.testing.assert_close(actual, torch.zeros_like(values), rtol=0, atol=0)
            actual.sum().backward()
            torch.testing.assert_close(values.grad, torch.zeros_like(values), rtol=0, atol=0)
            torch.testing.assert_close(moments.mean, before[0], rtol=0, atol=0)
            torch.testing.assert_close(moments.var, before[1], rtol=0, atol=0)
            self.assertEqual(moments.count, before[2])
