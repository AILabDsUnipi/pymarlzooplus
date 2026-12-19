from __future__ import annotations

import copy
import unittest
from typing import Dict
from unittest import mock

import torch

from pymarlzooplus.utils.learning.rl_utils import nstep_returns
from tests.helpers.component_helpers import AlgorithmCase, make_case, seed_everything


class TestNstepReturns(unittest.TestCase):
    """Check explicit return values, episode boundaries, and gradient ownership."""

    def test_terminal_and_truncated_returns_with_both_bootstrap_settings(self) -> None:
        """Keep terminal rewards and bootstrap only allowed nonterminal cutoffs.

        Returns:
            None: Compares discounted targets with hand-calculated references.
        """
        rewards = torch.tensor([[[1.0], [2.0]]])
        values = torch.tensor([[[3.0], [4.0], [10.0]]])
        mask = torch.ones_like(rewards)
        for terminal in (False, True):
            terminated = torch.tensor([[[0.0], [float(terminal)]]])
            for enabled in (False, True):
                with self.subTest(terminal=terminal, bootstrap=enabled):
                    expected = [4.5, 7.0] if enabled and not terminal else [2.0, 2.0]
                    actual = nstep_returns(
                        rewards, mask, values, 5, 0.5, enabled, terminated=terminated
                    )
                    torch.testing.assert_close(actual.flatten(), torch.tensor(expected))

    def test_unequal_lengths_ignore_padding_and_other_episodes(self) -> None:
        """Match isolated episodes and a mixed batch even with nonfinite padded inputs.

        Returns:
            None: Valid targets are invariant and padded targets are exactly zero.
        """
        rewards = torch.tensor(
            [
                [[1.0], [2.0], [float("nan")], [float("nan")]],
                [[1.0], [2.0], [3.0], [4.0]],
            ]
        )
        values = torch.tensor(
            [
                [[3.0], [4.0], [10.0], [float("nan")], [float("nan")]],
                [[3.0], [4.0], [5.0], [6.0], [10.0]],
            ]
        )
        mask = torch.tensor([[[1], [1], [0], [0]], [[1], [1], [1], [1]]])
        for terminal in (False, True):
            terminated = torch.zeros_like(mask)
            terminated[0, 1] = int(terminal)
            terminated[1, 3] = 1
            for horizon in (0, 1, 2, 5):
                for enabled in (False, True):
                    with self.subTest(terminal=terminal, horizon=horizon, bootstrap=enabled):
                        actual = nstep_returns(
                            rewards, mask, values, horizon, 0.9, enabled, terminated=terminated
                        )
                        for row, length in ((0, 2), (1, 4)):
                            expected = nstep_returns(
                                rewards[row:row + 1, :length],
                                mask[row:row + 1, :length],
                                values[row:row + 1, :length + 1],
                                horizon,
                                0.9,
                                enabled,
                                terminated=terminated[row:row + 1, :length],
                            )
                            torch.testing.assert_close(actual[row, :length], expected[0])
                        torch.testing.assert_close(actual[0, 2:], torch.zeros(2, 1))
                        self.assertTrue(torch.isfinite(actual).all())

    def test_internal_horizon_bootstraps_even_when_final_bootstrap_is_disabled(self) -> None:
        """Preserve ordinary n-step bootstrapping before the collection boundary.

        Returns:
            None: Distinguishes the n-step horizon from an episode cutoff.
        """
        rewards = torch.tensor([[[1.0], [2.0], [3.0]]])
        values = torch.tensor([[[10.0], [20.0], [30.0], [40.0]]])
        mask = torch.ones_like(rewards)
        for horizon, expected in ((0, [10.0, 20.0, 30.0]), (1, [11.0, 17.0, 3.0])):
            actual = nstep_returns(
                rewards, mask, values, horizon, 0.5, False, terminated=torch.zeros_like(mask)
            )
            torch.testing.assert_close(actual.flatten(), torch.tensor(expected))

    def test_terminal_stops_a_window_even_if_later_slots_are_filled(self) -> None:
        """Prevent a return from crossing a true terminal into later stored data.

        Returns:
            None: Later reward/value outliers cannot alter earlier terminal targets.
        """
        rewards = torch.tensor([[[1.0], [2.0], [1000.0]]])
        mask = torch.ones_like(rewards)
        values = torch.full((1, 4, 1), 1000.0)
        terminated = torch.tensor([[[0], [1], [0]]])
        actual = nstep_returns(rewards, mask, values, 5, 1.0, True, terminated=terminated)
        torch.testing.assert_close(actual[0, :2, 0], torch.tensor([3.0, 2.0]))

    def test_broadcasting_dtype_device_and_gradients(self) -> None:
        """Keep agent broadcasting and gradients only through valid rewards and bootstraps.

        Returns:
            None: Checks double precision, input ownership, and exact gradient support.
        """
        rewards = torch.tensor([[[1.0], [2.0], [999.0]]], dtype=torch.float64)
        rewards.requires_grad_()
        values = torch.tensor(
            [[[3.0, 4.0], [5.0, 6.0], [10.0, 20.0], [999.0, 999.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        mask = torch.tensor([[[1], [1], [0]]])
        terminated = torch.zeros_like(mask)
        before = [item.detach().clone() for item in (rewards, values, mask, terminated)]
        actual = nstep_returns(rewards, mask, values, 5, 0.5, True, terminated=terminated)
        expected = torch.tensor([[[4.5, 7.0], [7.0, 12.0], [0.0, 0.0]]], dtype=torch.float64)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.device, values.device)
        actual.sum().backward()
        torch.testing.assert_close(rewards.grad, torch.tensor([[[2.0], [3.0], [0.0]]]).double())
        expected_gradient = torch.zeros_like(values)
        expected_gradient[:, 2] = 0.75
        torch.testing.assert_close(values.grad, expected_gradient)
        for original, tensor in zip(before, (rewards, values, mask, terminated)):
            torch.testing.assert_close(original, tensor.detach())

    def test_empty_transitions_and_negative_horizon(self) -> None:
        """Handle empty storage while rejecting a negative reward horizon.

        Returns:
            None: Empty targets retain value layout; invalid horizons fail explicitly.
        """
        rewards = torch.zeros(2, 0, 1)
        values = torch.zeros(2, 1, 3)
        actual = nstep_returns(
            rewards, rewards, values, 5, 0.9, True, terminated=rewards
        )
        self.assertEqual(actual.shape, (2, 0, 3))
        with self.assertRaises(ValueError):
            nstep_returns(rewards, rewards, values, -1, 0.9, True, terminated=rewards)


class TestNstepLearners(unittest.TestCase):
    """Exercise production learner calls with real online critics and optimizers."""

    def _case(
        self,
        name: str,
        terminal: bool,
        padded: bool,
        normalized: bool = False,
    ) -> AlgorithmCase:
        """Build two identical-length episodes with a known reward sequence.

        Args:
            name: Registered algorithm configuration to exercise.
            terminal: Whether the second transition is a true termination.
            padded: Retain extra storage after the final observation.
            normalized: Enable reward and return running statistics.

        Returns:
            AlgorithmCase: Real learner and controller plus an EpisodeBatch whose
            final observation is filled, exactly as production runners record it.
        """
        seed_everything()
        # Isolate the task rewards for the common analytical n-step target.
        options = {"eoi_intrinsic_reward_coef": 0.0} if name == "eoi" else {}
        if name in ("ippo", "ippo_ns", "mappo", "mappo_ns"):
            # Exercise the EPyMARL profile explicitly now that PPO defaults to GAE.
            options.update(
                advantage_estimator="nstep",
                advantage_update="per_epoch",
                standardise_advantages=False,
            )
        case = make_case(
            name,
            gamma=1.0,
            q_nstep=5,
            standardise_rewards=normalized,
            standardise_returns=normalized,
            **options,
        )
        if not padded:
            case.batch = case.batch[:, :3]
        case.batch["reward"].fill_(1000.0)
        case.batch["reward"][:, 0] = 1.0
        case.batch["reward"][:, 1] = 2.0
        case.batch["terminated"].zero_()
        case.batch["terminated"][:, 1] = int(terminal)
        case.batch["filled"].zero_()
        case.batch["filled"][:, :3] = 1
        return case

    def _train(self, case: AlgorithmCase) -> Dict[str, float]:
        """Train with controlled target predictions and verify actual finite updates.

        Args:
            case: Real algorithm fixture with two reward-bearing transitions.

        Returns:
            Dict[str, float]: Logged learner statistics after an optimizer step,
            with COMA's agent-summed target diagnostic converted to a per-agent mean.
            Only target predictions are controlled; online models and losses run normally.
        """
        width = case.args.n_actions if case.args.learner == "coma_learner" else 1
        predictions = torch.full(
            (case.batch.batch_size, case.batch.max_seq_length, case.args.n_agents, width), 10.0
        )
        before = [parameter.detach().clone() for parameter in case.learner.critic.parameters()]
        with mock.patch.object(case.learner.target_critic, "forward", return_value=predictions):
            case.learner.train(case.batch, t_env=10, episode_num=0)
        after = list(case.learner.critic.parameters())
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, after)))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in after))
        self.assertTrue(all(p.grad is None for p in case.learner.target_critic.parameters()))
        # Learners now report the mean over the same valid transition-agent pairs.
        return dict(case.learner.logger.stats)

    def test_true_terminal_targets_in_all_affected_configurations(self) -> None:
        """Require correct numeric targets through all eleven shipped configurations.

        Returns:
            None: A true-terminal reward sequence has mean target 2.5, never 12.5.
        """
        for name in (
            "ia2c",
            "ia2c_ns",
            "maa2c",
            "maa2c_ns",
            "eoi",
            "ippo",
            "ippo_ns",
            "mappo",
            "mappo_ns",
            "coma",
            "coma_ns",
        ):
            with self.subTest(algorithm=name):
                stats = self._train(self._case(name, terminal=True, padded=False))
                self.assertAlmostEqual(stats["target_mean"], 2.5)

    def test_bootstrap_observations_are_not_extra_transitions(self) -> None:
        """Retain truncation bootstrap without learning from its observation-only slot.

        Returns:
            None: Targets and critic updates are invariant to trailing batch padding.
        """
        for name in ("ia2c", "ippo", "coma"):
            for terminal in (False, True):
                with self.subTest(algorithm=name, terminal=terminal):
                    states = []
                    for padded in (False, True):
                        case = self._case(name, terminal, padded)
                        stats = self._train(case)
                        self.assertAlmostEqual(stats["target_mean"], 2.5 if terminal else 12.5)
                        states.append(copy.deepcopy(case.learner.critic.state_dict()))
                    for key in states[0]:
                        torch.testing.assert_close(states[0][key], states[1][key])

    def test_normalization_excludes_padding_and_bootstrap_only_slots(self) -> None:
        """Keep running reward/return moments and learning invariant to padding.

        Returns:
            None: Compares real online critic parameters and both normalizer states.
        """
        for name in ("ia2c", "ippo", "coma"):
            for terminal in (False, True):
                with self.subTest(algorithm=name, terminal=terminal):
                    cases = []
                    for padded in (False, True):
                        case = self._case(name, terminal, padded, normalized=True)
                        self._train(case)
                        cases.append(case)
                    first, second = (case.learner for case in cases)
                    for left, right in zip(first.critic.parameters(), second.critic.parameters()):
                        torch.testing.assert_close(left, right)
                    moment_pairs = (
                        (first.rew_ms, second.rew_ms),
                        (first.ret_ms, second.ret_ms),
                    )
                    for left, right in moment_pairs:
                        torch.testing.assert_close(left.mean, right.mean)
                        torch.testing.assert_close(left.var, right.var)
                        self.assertEqual(left.count, right.count)
