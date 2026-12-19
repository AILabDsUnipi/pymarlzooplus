from __future__ import annotations

import itertools
import unittest
from unittest import mock

import torch

from pymarlzooplus.components.buffers.regular_buffer import transition_mask
from pymarlzooplus.utils.runtime.config_utils import validate_algorithm_config
from tests.helpers.component_helpers import collect_actions, make_case, seed_everything, train_case


PRESETS = ("ippo", "ippo_ns", "mappo", "mappo_ns")


class TestPPOAdvantages(unittest.TestCase):
    """Check advantage values, actor weights and value fits across real PPO epochs."""

    def test_gae_separates_terminals_cutoffs_and_padding(self) -> None:
        """Compare two agents' traces with independently calculated two-step values.

        Returns:
            None. A true terminal ignores the last value. Only a nonterminal cutoff
            can bootstrap. Neither statistics nor earlier steps see the NaN padding.
        """
        seed_everything()
        case = make_case("mappo", gamma=0.9, standardise_rewards=False)
        batch = case.batch[:, :4]
        batch["filled"][:, -1] = 0
        batch["terminated"].zero_()
        batch["terminated"][0, 1] = 1
        mask = transition_mask(batch).expand(-1, -1, 2)
        rewards = torch.tensor([4.0, 5.0, float("nan")]).view(1, 3, 1).expand(2, -1, -1)
        values = torch.tensor(
            [[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [float("nan"), float("nan")]]
        ).repeat(2, 1, 1).requires_grad_()
        for bootstrap, normalize in itertools.product((False, True), repeat=2):
            with self.subTest(bootstrap=bootstrap, normalize=normalize):
                case.args.add_value_last_step = bootstrap
                case.args.standardise_advantages = normalize
                # delta_0 = 4 + 0.9 * V_1 - V_0. Only episode 1 is truncated.
                last = torch.tensor([[3.0, 4.0], [3.0, 4.0]])
                if bootstrap:
                    last[1] += 0.9 * torch.tensor([3.0, 4.0])
                first = torch.tensor([4.8, 2.9]) + 0.9 * 0.95 * last
                raw = torch.stack((first, last), dim=1)
                expected = raw.clone()
                if normalize:
                    expected = (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-5)
                estimates = case.learner._estimate(
                    values, case.learner.target_critic, batch, rewards, mask
                )
                torch.testing.assert_close(estimates.returns[:, :2], raw + values[:, :2])
                torch.testing.assert_close(estimates.advantages[:, :2], expected)
                for tensor in estimates:
                    self.assertFalse(tensor.requires_grad)
                    self.assertEqual(torch.count_nonzero(tensor[:, 2]).item(), 0)

    def test_all_advantage_options_in_real_updates(self) -> None:
        """Exercise all three switches independently in each PPO architecture.

        Returns:
            None. Both optimizers advance on each pass. Only n-step returns use the
            delayed critic. A fixed snapshot lasts exactly one collection.
        """
        for name, estimator, frequency, normalize in itertools.product(
            PRESETS, ("gae", "nstep"), ("per_rollout", "per_epoch"), (False, True)
        ):
            with self.subTest(
                name=name, estimator=estimator, frequency=frequency, normalize=normalize
            ):
                seed_everything()
                case = make_case(
                    name,
                    ppo_epochs=2,
                    advantage_estimator=estimator,
                    advantage_update=frequency,
                    standardise_advantages=normalize,
                    standardise_rewards=False,
                )
                validate_algorithm_config(case.args)
                collect_actions(case)
                learner = case.learner
                before = [parameter.detach().clone() for parameter in learner.agent_params]
                critic_before = [parameter.detach().clone() for parameter in learner.critic_params]
                delayed = learner.target_critic
                with mock.patch.object(learner, "_estimate", wraps=learner._estimate) as estimate:
                    with mock.patch.object(delayed, "forward", wraps=delayed.forward) as target:
                        train_case(case)
                expected_calls = 1 if frequency == "per_rollout" else 2
                self.assertEqual(estimate.call_count, expected_calls)
                self.assertEqual(target.call_count, expected_calls if estimator == "nstep" else 0)
                if frequency == "per_epoch":
                    first, second = estimate.call_args_list
                    self.assertFalse(torch.equal(first.args[0], second.args[0]))
                if normalize:
                    self.assertAlmostEqual(learner.logger.stats["advantage_mean"], 0.0, places=5)
                for saved, parameters, optimizer in (
                    (before, learner.agent_params, learner.agent_optimiser),
                    (critic_before, learner.critic_params, learner.critic_optimiser),
                ):
                    self.assertTrue(any(not torch.equal(p, q) for p, q in zip(saved, parameters)))
                    self.assertTrue(optimizer.state)
                    for state in optimizer.state.values():
                        self.assertEqual(int(state["step"]), 2)
                    for parameter in parameters:
                        self.assertTrue(torch.isfinite(parameter).all())
                        if parameter.grad is not None:
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertTrue(all(p.grad is None for p in delayed.parameters()))

    def test_fixed_targets_update_return_statistics_once_per_collection(self) -> None:
        """Count only real transitions while training each rollout three times.

        Returns:
            None. The second collection uses new estimates and advances moments
            even though the same learner and optimizers remain in use.
        """
        for estimator in ("gae", "nstep"):
            with self.subTest(estimator=estimator):
                seed_everything()
                case = make_case(
                    "ippo_ns",
                    advantage_estimator=estimator,
                    ppo_epochs=3,
                    standardise_returns=True,
                )
                case.batch["filled"][0, 3:] = 0
                valid_count = transition_mask(case.batch).sum().item()
                moments = case.learner.ret_ms
                count = moments.count
                for _ in range(2):
                    collect_actions(case)
                    train_case(case)
                    count += valid_count
                    self.assertAlmostEqual(moments.count, count)
                    self.assertTrue(torch.isfinite(moments.mean).all())
                    self.assertTrue(torch.isfinite(moments.var).all())
