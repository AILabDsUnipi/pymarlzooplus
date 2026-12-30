from __future__ import annotations

import itertools
import unittest
from unittest import mock

import torch

from pymarlzooplus.components.buffers.regular_buffer import transition_mask
from pymarlzooplus.utils.learning.learner_utils import optimize_value_critic
from pymarlzooplus.utils.runtime.config_utils import validate_algorithm_config
from tests.helpers.component_helpers import (
    assert_nested_equal,
    collect_actions,
    make_case,
    optimizer_snapshot,
    seed_everything,
    train_case,
)


PRESETS = ("ippo", "ippo_ns", "mappo", "mappo_ns")


class TestPPOAdvantages(unittest.TestCase):
    """Check advantage values, actor weights and value fits across real PPO epochs."""

    def test_observation_only_ppo_batch_preserves_a_trained_learner(self) -> None:
        """Check empty updates after optimizer momentum and running moments exist.

        Returns:
            None. Neither padded nor single-observation batches can advance
            training, refresh the target network or change the next log step.
        """
        for name in PRESETS:
            with self.subTest(name=name):
                seed_everything()
                case = make_case(name, standardise_rewards=True, standardise_returns=True)
                collect_actions(case)
                train_case(case)
                learner = case.learner
                before = optimizer_snapshot(case)
                counts = (learner.rew_ms.count, learner.ret_ms.count)
                steps = (learner.critic_training_steps, learner.log_stats_t)
                case.batch["filled"][:, 1:] = 0
                with mock.patch.object(learner.old_mac, "load_state") as refresh:
                    train_case(case, t_env=100000)
                    learner.train(case.batch[:, :1], t_env=100001, episode_num=1)
                refresh.assert_not_called()
                assert_nested_equal(self, optimizer_snapshot(case), before)
                self.assertEqual(counts, (learner.rew_ms.count, learner.ret_ms.count))
                self.assertEqual(steps, (learner.critic_training_steps, learner.log_stats_t))

    def test_ppo_scores_only_executed_actions_in_unequal_episodes(self) -> None:
        """Compare a normal rollout with illegal index placeholders in its padding.

        Returns:
            None. Old and live policy lookups ignore the final observation and
            every padded step without changing the saved actions or the update.
        """
        for name in PRESETS:
            with self.subTest(name=name):
                results = []
                for poison in (False, True):
                    seed_everything()
                    case = make_case(name, ppo_epochs=2)
                    collect_actions(case)
                    case.batch["filled"][0, 2:] = 0
                    if poison:
                        case.batch["actions"][0, 1:] = case.args.n_actions
                    recorded = case.batch["actions"].clone()
                    train_case(case)
                    self.assertTrue(torch.equal(recorded, case.batch["actions"]))
                    results.append(optimizer_snapshot(case))
                assert_nested_equal(self, results[0], results[1])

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

    def test_value_loss_and_gradients(self) -> None:
        """Check each clipping branch with ordinary MSE and a small Huber threshold.

        Returns:
            None. A large improvement stops contributing a gradient when clipped,
            a large error retains its corrective gradient, and a small change stays
            inside the window. Padding and both reference tensors receive no gradient.
        """
        # Two agents move in opposite directions from 2.0 toward a target of 3.0.
        # Taking max after reduction would choose the wrong branch for one of them.
        for clip, delta, losses, gradients in (
            (False, None, [0.16, 2.56, 0.81], [-0.8, -3.2, -1.8]),
            (True, None, [0.64, 2.56, 0.81], [0.0, -3.2, -1.8]),
            (False, 0.5, [0.08, 0.675, 0.325], [-0.4, -0.5, -0.5]),
            (True, 0.5, [0.275, 0.675, 0.325], [0.0, -0.5, -0.5]),
        ):
            with self.subTest(clip=clip, delta=delta):
                values = torch.nn.Parameter(torch.tensor([[[2.6, 1.4], [2.1, 99.0]]]))
                before = values.detach().clone()
                mask = torch.tensor([[[1.0, 1.0], [1.0, 0.0]]])
                old = torch.full_like(mask, 2.0)
                targets = torch.full_like(mask, 3.0)
                old[mask == 0] = targets[mask == 0] = float("nan")
                old.requires_grad_()
                targets.requires_grad_()
                errors, stats = optimize_value_critic(
                    values,
                    targets,
                    mask,
                    optimizer=torch.optim.SGD([values], lr=0.1),
                    parameters=[values],
                    grad_norm_clip=10.0,
                    value_clip=(old, 0.2) if clip else None,
                    huber_delta=delta,
                )
                expected = torch.tensor(gradients + [0.0]).reshape_as(values) / 3
                for samples in stats.values():
                    self.assertEqual(len(samples), 1)
                    self.assertEqual(samples[0].device, values.device)
                    self.assertFalse(samples[0].requires_grad)
                self.assertAlmostEqual(stats["critic_loss"][0].item(), sum(losses) / 3, places=6)
                torch.testing.assert_close(errors, (3.0 - before) * mask)
                torch.testing.assert_close(values.grad, expected)
                torch.testing.assert_close(values, before - 0.1 * expected)
                self.assertIsNone(old.grad)
                self.assertIsNone(targets.grad)

    def test_value_reference_lasts_one_rollout(self) -> None:
        """Check the clipping window across epochs, then start a second rollout.

        Returns:
            None. Both advantage schedules use the original live predictions for
            each rollout. The last epoch reports the configured loss and raw predictions.
        """
        for name, frequency, clip in itertools.product(
            PRESETS, ("per_rollout", "per_epoch"), (False, True)
        ):
            with self.subTest(name=name, frequency=frequency, clip=clip):
                seed_everything()
                case = make_case(
                    name,
                    ppo_epochs=3,
                    ppo_clip_epsilon=0.02,
                    use_clipped_value_loss=clip,
                    advantage_update=frequency,
                    standardise_rewards=False,
                    standardise_returns=False,
                    gamma=0.0,
                    lr=0.1,
                    learner_log_interval=1,
                )
                # Only the output biases can move from zero. The first Adam step
                # crosses the clipping boundary and gamma=0 keeps all targets at one.
                case.batch["reward"].fill_(1.0)
                with torch.no_grad():
                    for parameter in case.learner.critic.parameters():
                        parameter.zero_()
                for t_env in (10, 11):
                    collect_actions(case)
                    with torch.no_grad():
                        old = case.learner.critic(case.batch)[:, :-1].mean().item()
                    train_case(case, t_env=t_env)
                    stats = case.learner.logger.stats
                    boundary = old + case.args.ppo_clip_epsilon
                    self.assertGreater(stats["q_taken_mean"], boundary)
                    self.assertLess(stats["q_taken_mean"], 1.0)
                    # MAPPO's Huber loss is half the squared error in this range.
                    scale = 0.5 if name in ("mappo", "mappo_ns") else 1.0
                    prediction = boundary if clip else stats["q_taken_mean"]
                    expected = scale * (1.0 - prediction) ** 2
                    self.assertAlmostEqual(stats["critic_loss"], expected, places=5)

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
