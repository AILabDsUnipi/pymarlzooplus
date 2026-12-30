from __future__ import annotations

import copy
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
import torch

from tests.helpers.component_helpers import AlgorithmCase, make_case, seed_everything
from tests.runners.test_runners import runner_case

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


def forward_lambda_reference(
    rewards: List[float],
    values: List[float],
    terminal: bool,
    gamma: float,
    trace: float,
) -> List[float]:
    """Independently mix finite-horizon returns instead of using a backward recurrence.

    Args:
        rewards: One episode's real rewards, including any Q-lambda correction.
        values: State values with one extra endpoint observation.
        terminal: Whether the last transition ends the task rather than collection.
        gamma: Reward discount, including the zero and one boundaries.
        trace: Lambda mixture weight, including pure one-step and full-return cases.

    Returns:
        List[float]: One lambda target per real transition. The final horizon receives
        all remaining mixture weight and bootstraps only for a truncated endpoint.
    """
    result = []
    for start in range(len(rewards)):
        remaining = len(rewards) - start
        total = 0.0
        for horizon in range(1, remaining + 1):
            weight = trace ** (horizon - 1)
            if horizon < remaining:
                weight *= 1.0 - trace
            if weight == 0.0:
                continue
            target = sum(gamma**step * rewards[start + step] for step in range(horizon))
            if gamma != 0.0 and (horizon < remaining or not terminal):
                target += gamma**horizon * values[start + horizon]
            total += weight * target
        result.append(total)
    return result


class TestICESReturns(unittest.TestCase):
    """Check both public ICES builders with exact targets and independent forward mixtures."""

    def setUp(self) -> None:
        """Create a real ICES learner with isolated Pyro state and deterministic parameters.

        Returns:
            None: The owned fixture supplies the production public return methods.
        """
        seed_everything()
        self.case: AlgorithmCase = make_case("ices")

    def _returns(
        self,
        rewards: Tensor,
        ended: Tensor,
        mask: Tensor,
        values: Tensor,
        gamma: float,
        trace: float,
        q_values: Optional[Tensor] = None,
    ) -> Tensor:
        """Call the original learner interfaces without replacing the return calculation.

        Args:
            rewards: Floating rewards with batch, transition and broadcastable value axes.
            ended: True-terminal flags; truncations retain zero flags.
            mask: Real-transition validity, excluding observation-only and padded slots.
            values: Expected values with an extra observation on the time axis.
            gamma: Reward discount.
            trace: TD/Q-lambda mixture weight.
            q_values: Optional selected-action values; supplying them selects Q-lambda.

        Returns:
            Tensor: Production targets, preserving the expected-value dtype and device.
        """
        if q_values is not None:
            return self.case.learner.build_q_lambda_targets(
                rewards, ended, mask, values, q_values, gamma, trace
            )
        return self.case.learner.build_td_lambda_targets(
            rewards, ended, mask, values, self.case.args.n_agents, gamma, trace
        )

    def test_audited_targets_are_unchanged_by_padding(self) -> None:
        """Keep the audited two-step targets at [11.8, 11] with either return builder.

        Returns:
            None: Additional storage contributes exactly zero targets in both builders.
        """
        for steps in (2, 4, 9):
            for q_lambda in (False, True):
                with self.subTest(steps=steps, q_lambda=q_lambda):
                    rewards = torch.zeros(1, steps, 1)
                    rewards[:, :2] = 1.0
                    mask = rewards.clone()
                    values = torch.full((1, steps + 1, 1), 10.0)
                    actual = self._returns(
                        rewards,
                        torch.zeros_like(mask),
                        mask,
                        values,
                        1.0,
                        0.8,
                        values if q_lambda else None,
                    )
                    expected = torch.zeros_like(rewards)
                    expected[0, :2, 0] = torch.tensor([11.8, 11.0])
                    torch.testing.assert_close(actual, expected)

    def test_mixed_lengths_endings_and_lambda_boundaries_match_forward_mixture(self) -> None:
        """Verify unequal lengths, agent broadcasting and nonzero Q-lambda corrections.

        Returns:
            None: Float64 targets match an independent forward-view calculation for
            gamma 0/0.5/1 and lambda 0/0.6/0.8/1, with nonfinite padding and an empty row.
        """
        lengths = (1, 2, 4, 0)
        for q_lambda in (False, True):
            for terminal in (False, True):
                rewards = torch.full((4, 4, 1), float("nan"), dtype=torch.float64)
                values = torch.full((4, 5, 2), float("nan"), dtype=torch.float64)
                selected = torch.full_like(values, float("inf"))
                mask = torch.zeros_like(rewards, dtype=torch.bool)
                ended = torch.zeros_like(rewards)
                endings = (terminal, not terminal, terminal, False)
                for row, length in enumerate(lengths):
                    for step in range(length):
                        rewards[row, step] = step + row + 1
                        values[row, step] = torch.tensor([3 + step, 6 + step])
                        selected[row, step] = values[row, step] - torch.tensor([0.25, 0.75])
                    mask[row, :length] = True
                    if length:
                        ended[row, length - 1] = endings[row]
                        if not endings[row]:
                            values[row, length] = torch.tensor([10.0, 20.0])
                for gamma in (0.0, 0.5, 1.0):
                    for trace in (0.0, 0.6, 0.8, 1.0):
                        with self.subTest(
                            q_lambda=q_lambda, terminal=terminal, gamma=gamma, trace=trace
                        ):
                            actual = self._returns(
                                rewards,
                                ended,
                                mask,
                                values,
                                gamma,
                                trace,
                                selected if q_lambda else None,
                            )
                            expected = torch.zeros_like(values[:, :-1])
                            for row, length in enumerate(lengths):
                                for agent in range(2):
                                    corrected = rewards[row, :length, 0].tolist()
                                    if q_lambda:
                                        correction = (
                                            values[row, :length, agent]
                                            - selected[row, :length, agent]
                                        ).tolist()
                                        corrected = [a + b for a, b in zip(corrected, correction)]
                                    reference = forward_lambda_reference(
                                        corrected,
                                        values[row, : length + 1, agent].tolist(),
                                        endings[row],
                                        gamma,
                                        trace,
                                    )
                                    expected[row, :length, agent] = torch.tensor(reference)
                            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
                            self.assertTrue(torch.isfinite(actual).all())
                            self.assertEqual(actual.dtype, values.dtype)
                            self.assertEqual(actual.device, values.device)

    def test_q_lambda_preserves_small_rewards_at_large_q_values(self) -> None:
        """Check FP32 cancellation for greedy and non-greedy terminal actions.

        Returns:
            None. Zero correction preserves the reward bit for bit. A
            two-unit correction retains the same fractional reward.
        """
        rewards = torch.tensor([[[0.25]]], dtype=torch.float32)
        ended = torch.ones_like(rewards)
        expected = torch.tensor([[[2**24, 2**24 + 2], [0, 0]]], dtype=torch.float32)
        selected = torch.tensor([[[2**24, 2**24], [0, 0]]], dtype=torch.float32)
        targets = self._returns(rewards, ended, ended, expected, 0.99, 0.6, selected)
        torch.testing.assert_close(targets, torch.tensor([[[0.25, 2.25]]]), rtol=0, atol=0)

    def test_true_terminal_cuts_a_trace_even_with_later_filled_slots(self) -> None:
        """Prevent a true terminal from importing rewards from a later stored segment.

        Returns:
            None: Both builders retain terminal reward 2 and the preceding target 2.2.
        """
        rewards = torch.tensor([[[1.0], [2.0], [1000.0]]])
        values = torch.tensor([[[3.0], [4.0], [1000.0], [1000.0]]])
        ended = torch.tensor([[[0], [1], [0]]])
        for q_lambda in (False, True):
            actual = self._returns(
                rewards,
                ended,
                torch.ones_like(ended),
                values,
                0.5,
                0.8,
                values if q_lambda else None,
            )
            torch.testing.assert_close(actual[0, :2, 0], torch.tensor([2.2, 2.0]))

    def test_gradients_and_input_ownership(self) -> None:
        """Keep gradients on real rewards, value mixtures and Q corrections only.

        Returns:
            None: Checks exact double-precision gradients for two value channels and
            both endpoint types; nonfinite padding and terminal successors stay unused.
        """
        for q_lambda in (False, True):
            for terminal in (False, True):
                with self.subTest(q_lambda=q_lambda, terminal=terminal):
                    rewards = torch.tensor([[[1.0], [2.0], [float("nan")]]]).double()
                    values = torch.tensor([[[3, 4], [5, 6], [10, 20], [999, 999]]]).double()
                    values[:, 3] = float("nan")
                    if terminal:
                        values[:, 2] = float("nan")
                    selected = values.clone()
                    selected[:, :2] -= 0.5
                    for tensor in (rewards, values, selected):
                        tensor.requires_grad_()
                    mask = torch.tensor([[[1], [1], [0]]])
                    ended = torch.tensor([[[0], [int(terminal)], [0]]])
                    inputs = (rewards, values, selected, mask, ended)
                    before = [tensor.detach().clone() for tensor in inputs]
                    actual = self._returns(
                        rewards,
                        ended,
                        mask,
                        values,
                        0.5,
                        0.6,
                        selected if q_lambda else None,
                    )
                    self.assertTrue(torch.isfinite(actual).all())
                    actual.sum().backward()
                    torch.testing.assert_close(
                        rewards.grad, torch.tensor([[[2.0], [2.6], [0.0]]]).double()
                    )
                    expected_values = torch.zeros_like(values)
                    expected_values[:, 1] = 0.2
                    if not terminal:
                        expected_values[:, 2] = 0.65
                    if q_lambda:
                        expected_values[:, 0] = 1.0
                        expected_values[:, 1] += 1.3
                        expected_selected = torch.zeros_like(selected)
                        expected_selected[:, 0] = -1.0
                        expected_selected[:, 1] = -1.3
                        torch.testing.assert_close(selected.grad, expected_selected)
                    torch.testing.assert_close(values.grad, expected_values)
                    for original, tensor in zip(before, inputs):
                        torch.testing.assert_close(original, tensor.detach(), equal_nan=True)

    def test_unused_values_and_empty_storage(self) -> None:
        """Ignore unused nonfinite values at gamma zero and lambda one, including empty input.

        Returns:
            None: Numeric boundary targets and zero-width output with preserved value axes.
        """
        rewards = torch.tensor([[[1.0], [2.0]]])
        mask = torch.ones_like(rewards)
        ended = torch.zeros_like(mask)
        values = torch.full((1, 3, 2), float("nan"))
        actual = self._returns(rewards, ended, mask, values, 0.0, 0.6)
        torch.testing.assert_close(actual, rewards.expand(-1, -1, 2))
        values[:, -1] = torch.tensor([10.0, 20.0])
        actual = self._returns(rewards, ended, mask, values, 0.5, 1.0)
        torch.testing.assert_close(actual, torch.tensor([[[4.5, 7.0], [7.0, 12.0]]]))
        empty = torch.zeros(2, 0, 1)
        values = torch.zeros(2, 1, 3)
        for q_lambda in (False, True):
            actual = self._returns(
                empty, empty, empty, values, 0.99, 0.6, values if q_lambda else None
            )
            self.assertEqual(actual.shape, (2, 0, 3))


class TestICESReturnUpdates(unittest.TestCase):
    """Check ICES optimizer updates, endpoint-aware returns and logged training metrics."""

    def test_gradient_norms_reach_sacred_and_the_plotter(self) -> None:
        """Check that all three optimizer norms survive both Sacred storage formats.

        Returns:
            None. The plotter must recover the numeric norms at the original environment step.
        """
        from pymarlzooplus.utils.logger_utils import Logger
        from pymarlzooplus.utils.plotting.plot_utils import get_mean_and_std_data, read_json
        from pymarlzooplus.utils.runtime.sacred_utils import prepare_sacred_import

        prepare_sacred_import()
        from sacred.metrics_logger import MetricsLogger, linearize_metrics
        from sacred.observers import FileStorageObserver

        seed_everything()
        case = make_case("ices")
        logger = Logger(logging.Logger("ices"))
        metrics = MetricsLogger()
        logger.setup_sacred(SimpleNamespace(info={}, log_scalar=metrics.log_scalar_metric))
        case.learner.logger = logger
        case.learner.train(case.batch, 10, 0)

        with tempfile.TemporaryDirectory() as directory:
            observer = FileStorageObserver(directory, copy_sources=False)
            observer.dir = directory
            info_path = str(Path(directory) / "info.json")
            # Read the metrics.json fallback before info.json takes precedence.
            observer.log_metrics(linearize_metrics(metrics.get_last_metrics()), logger.sacred_info)
            metrics_data = read_json(info_path)
            observer.save_json(logger.sacred_info, "info.json")
            info_data = read_json(info_path)

        for key in ("grad_norm", "int_grad_norm", "int_c_grad_norm"):
            for source, data in (("info.json", info_data), ("metrics.json", metrics_data)):
                with self.subTest(key=key, source=source):
                    self.assertIs(type(data[key][0]), float)
                    steps, values, _ = get_mean_and_std_data(data, key)
                    self.assertEqual(steps, [10])
                    self.assertTrue(np.isfinite(values).all())
                    np.testing.assert_array_equal(values, [logger.stats[key][0][1]])

    def _update(
        self, case: AlgorithmCase, batch: EpisodeBatch
    ) -> Tuple[Dict[str, float], np.ndarray, List[Tensor]]:
        """Run all three ICES optimizers and inspect finite updates and detached targets.

        Args:
            case: Real learner/controller/explorer fixture configured for PER.
            batch: Collected CPU episodes, possibly with trailing storage padding.

        Returns:
            Tuple: Logs, priorities in row order, and all updated parameters. Real
            intrinsic actor/critic updates are retained alongside extrinsic learning.
        """
        learner = case.learner
        groups = (learner.params, learner.int_params, list(learner.int_critic.parameters()))
        before = [[p.detach().clone() for p in group] for group in groups]
        torch.manual_seed(73)
        priorities = learner.train(batch, 10, 0, per_weights=np.full(batch.batch_size, 0.5))
        for old, group in zip(before, groups):
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(old, group)))
            self.assertTrue(all(torch.isfinite(p).all() for p in group))
            gradients = [p.grad for p in group if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        for network in (learner.target_mac, learner.target_mixer):
            self.assertTrue(all(p.grad is None for p in network.parameters()))
        self.assertEqual(priorities.shape, (batch.batch_size,))
        self.assertTrue(np.isfinite(priorities).all())
        return (
            {key: float(value) for key, value in learner.logger.stats.items()},
            priorities,
            [p.detach().clone() for group in groups for p in group],
        )

    def test_real_updates_and_priorities_are_padding_independent(self) -> None:
        """Train identical collected episodes at lambda 0/0.6/1 with both builders and endings.

        Returns:
            None: Valid targets, PER priorities and all three optimizer updates agree
            when the shorter episode retains padding or is sliced to its own endpoint.
        """
        for q_lambda in (False, True):
            for terminal in (False, True):
                for trace in (0.0, 0.6, 1.0):
                    with self.subTest(q_lambda=q_lambda, terminal=terminal, trace=trace):
                        seed_everything()
                        with runner_case("ices", parallel=True, time_limit=not terminal) as pair:
                            case, runner = pair
                            case.args.q_lambda = q_lambda
                            case.args.td_lambda = trace
                            case.args.prioritized_buffer = True
                            padded_case, trimmed_case = copy.deepcopy(case), copy.deepcopy(case)
                            with torch.no_grad():
                                batch, _ = runner.run()
                            padded = self._update(padded_case, batch[0:1, :])
                            trimmed = self._update(trimmed_case, batch[0:1, :3])
                            for key in (
                                "loss",
                                "target_mean",
                                "int_loss",
                                "loss_int_c",
                                "td_error_abs",
                                "intrinsic_reward_mean",
                                "intrinsic_reward_std",
                            ):
                                self.assertAlmostEqual(padded[0][key], trimmed[0][key], places=6)
                            np.testing.assert_allclose(padded[1], trimmed[1], rtol=1e-5)
                            for left, right in zip(padded[2], trimmed[2]):
                                torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)

    def test_mixed_parallel_batch_has_exact_loss_and_priorities(self) -> None:
        """Verify real learner consumption of known returns for unequal mixed-ending rows.

        Returns:
            None: Zero online joint Q and target value 10 produce exact half-squared
            TD loss and the existing length-normalized ICES priorities in row order.
        """
        for q_lambda in (False, True):
            seed_everything()
            with runner_case("ices", parallel=True, time_limit=True) as (case, runner):
                case.args.q_lambda = q_lambda
                case.args.td_lambda = 0.8
                case.args.gamma = 1.0
                case.args.prioritized_buffer = True
                case.learner.step_penalty = 0.0
                with torch.no_grad():
                    batch, _ = runner.run()
                    for parameter in case.learner.params:
                        parameter.zero_()
                batch["terminated"][1, 3] = 1
                predictions = torch.full((2, batch.max_seq_length, 1), 10.0)
                with mock.patch.object(
                    case.learner.target_mixer, "forward", return_value=predictions
                ):
                    stats, priorities, _ = self._update(case, batch)
                first = forward_lambda_reference([1.0] * 2, [10.0] * 3, False, 1.0, 0.8)
                second = forward_lambda_reference([1.0] * 4, [10.0] * 5, True, 1.0, 0.8)
                expected_loss = 0.25 * sum(value**2 for value in first + second) / 6
                self.assertAlmostEqual(stats["loss"], expected_loss, places=5)
                self.assertAlmostEqual(stats["td_error_abs"], sum(first + second) / 6, places=5)
                np.testing.assert_allclose(
                    priorities, [sum(first) / np.sqrt(2), sum(second) / 2], rtol=1e-6
                )
