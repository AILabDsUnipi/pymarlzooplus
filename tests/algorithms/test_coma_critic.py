from __future__ import annotations

import copy
import tempfile
import unittest
from itertools import product
from unittest.mock import patch

import torch

from tests.helpers.component_helpers import (
    assert_nested_equal,
    collect_actions,
    make_case,
    optimizer_snapshot,
    seed_everything,
    train_case,
)


class TestComaCritic(unittest.TestCase):
    """Compare real shared and non-shared critic fits with direct optimization."""

    def test_masked_updates_and_actor_values(self) -> None:
        """Replay the optimizer trajectory and independently derive policy gradients.

        Returns:
            None. Two episodes of lengths two and three require three sequential
            steps or one batch step. A copy due at step two distinguishes the
            paper's mid-sweep weights from PyMARL's end-of-batch weights.
        """
        modes = ("sequential", "pymarl_sequential", "batch")
        for name, mode in product(("coma", "coma_ns"), modes):
            with self.subTest(name=name, mode=mode):
                seed_everything(32)
                case = make_case(
                    name,
                    critic_update_mode=mode,
                    return_estimator="nstep" if mode == "batch" else "td_lambda",
                    target_update_unit="learner_updates" if mode == "batch" else "critic_updates",
                    target_update_interval_or_tau=2,
                    gamma=0.0,
                    standardise_rewards=False,
                    entropy_coef=0.0,
                    grad_norm_clip=1000,
                )
                collect_actions(case)
                learner, batch = case.learner, case.batch
                batch["filled"][0, 3:] = 0
                batch["filled"][1, 4:] = 0
                batch["terminated"].zero_()
                batch["terminated"][0, 1] = 1
                batch["reward"][:, :-1, 0] = torch.tensor(
                    [[-1.0, 2.0, 900.0, 900.0], [3.0, -4.0, 5.0, 900.0]]
                )
                valid = torch.tensor([[True, True, False, False], [True, True, True, False]])
                actions = batch["actions"][:, :-1]
                # With gamma zero, each target is its immediate reward. Evaluate
                # full trajectories and index only real data for the reference.
                critic, optimizer = copy.deepcopy((learner.critic, learner.critic_optimiser))
                target = copy.deepcopy(critic.state_dict())
                slices = [slice(None)] if mode == "batch" else [slice(t, t + 1) for t in (2, 1, 0)]
                actor_q = torch.zeros_like(batch["avail_actions"][:, :-1], dtype=torch.float32)
                for step, ts in enumerate(slices, 1):
                    q = critic(batch)[:, :-1][:, ts]
                    actor_q[:, ts] = q.detach()
                    selected = q.gather(-1, actions[:, ts]).squeeze(-1)
                    error = selected - batch["reward"][:, :-1][:, ts]
                    optimizer.zero_grad()
                    error[valid[:, ts]].square().mean().backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), case.args.grad_norm_clip)
                    optimizer.step()
                    if mode == "sequential" and step == 2:
                        target = copy.deepcopy(critic.state_dict())
                if mode == "sequential":
                    actor_q = critic(batch)[:, :-1].detach()
                elif mode == "pymarl_sequential":
                    target = critic.state_dict()

                case.mac.init_hidden(batch.batch_size)
                pi = torch.stack([case.mac.forward(batch, t) for t in range(4)], dim=1)
                baseline = (pi * actor_q).sum(-1)
                advantage = actor_q.gather(-1, actions).squeeze(-1) - baseline
                log_pi = pi.gather(-1, actions).squeeze(-1).log()
                loss = -(log_pi * advantage.detach())[valid].mean()
                gradients = torch.autograd.grad(loss, learner.agent_params)

                actor = learner.agent_optimiser
                fit = learner.critic_optimiser
                delayed = learner.target_critic
                with patch.object(actor, "step", wraps=actor.step) as policy_step, patch.object(
                    fit, "step", wraps=fit.step
                ) as critic_step, patch.object(
                    delayed, "forward", wraps=delayed.forward
                ) as predict:
                    train_case(case)
                predict.assert_called_once_with(batch)
                policy_step.assert_called_once_with()
                self.assertEqual(critic_step.call_count, len(slices))
                self.assertEqual(learner.critic_training_steps, len(slices))
                self.assertEqual(learner.learner_updates, 1)
                last = {"batch": 0, "sequential": 2, "pymarl_sequential": 3}
                self.assertEqual(learner.target_schedule.last_update, last[mode])
                torch.testing.assert_close(learner.critic.state_dict(), critic.state_dict())
                torch.testing.assert_close(delayed.state_dict(), target)
                self.assertTrue(all(p.grad is None for p in delayed.parameters()))
                self.assertAlmostEqual(learner.logger.stats["coma_loss"], loss.item(), places=6)
                for param, expected in zip(learner.agent_params, gradients):
                    torch.testing.assert_close(param.grad, expected, rtol=1e-5, atol=1e-7)

    def test_resume_between_target_copies(self) -> None:
        """Resume across a hard-copy threshold and compare with uninterrupted learning.

        Returns:
            None. Four-step sweeps reach the sixth critic step during the second
            batch. The paper copies then, PyMARL at eight, and batch mode at two.
        """
        modes = ("sequential", "pymarl_sequential", "batch")
        for name, mode in product(("coma", "coma_ns"), modes):
            with self.subTest(name=name, mode=mode), tempfile.TemporaryDirectory() as root:
                seed_everything()
                options = dict(
                    critic_update_mode=mode,
                    target_update_unit="learner_updates" if mode == "batch" else "critic_updates",
                    target_update_interval_or_tau=2 if mode == "batch" else 6,
                    standardise_returns=True,
                )
                case = make_case(name, **options)
                collect_actions(case)
                train_case(case)
                case.learner.save_models(root)
                restored = make_case(name, **options)
                restored.learner.load_models(root)
                restored.batch = case.batch
                train_case(case, t_env=20)
                train_case(restored, t_env=20)
                learner = restored.learner
                self.assertEqual(learner.learner_updates, 2)
                self.assertEqual(learner.critic_training_steps, 2 if mode == "batch" else 8)
                last = {"batch": 2, "sequential": 6, "pymarl_sequential": 8}
                self.assertEqual(learner.target_schedule.last_update, last[mode])
                assert_nested_equal(self, optimizer_snapshot(restored), optimizer_snapshot(case))
                assert_nested_equal(
                    self,
                    learner.target_critic.state_dict(),
                    case.learner.target_critic.state_dict(),
                )
                if mode != "batch":
                    options["target_update_unit"] = "episodes"
                    other = make_case(name, **options)
                    with self.assertRaisesRegex(ValueError, "target_update_unit=critic_updates"):
                        other.learner.load_models(root)

    def test_coma_keeps_only_required_successor_actions(self) -> None:
        """Check action lookups in short terminal and truncated episodes.

        Returns:
            None. Every critic schedule and both estimators ignore unused
            indices. Only an enabled cutoff contributes its recorded action
            value to the target, and the original replay data stays intact.
        """
        for name, mode, bootstrap in product(
            ("coma", "coma_ns"),
            ("sequential", "pymarl_sequential", "batch"),
            (False, True),
        ):
            with self.subTest(name=name, mode=mode, bootstrap=bootstrap):
                seed_everything()
                case = make_case(
                    name,
                    critic_update_mode=mode,
                    target_update_unit="learner_updates" if mode == "batch" else "critic_updates",
                    return_estimator="nstep" if mode == "batch" else "td_lambda",
                    q_nstep=1,
                    add_value_last_step=bootstrap,
                    standardise_rewards=False,
                    standardise_returns=False,
                    gamma=0.5,
                )
                collect_actions(case)
                batch = case.batch
                batch["filled"][:, 2:] = 0
                batch["terminated"].zero_()
                batch["terminated"][0, 0] = 1
                batch["reward"][:, 0] = 1.0
                batch["actions"][:, 1:] = -1
                if bootstrap:
                    batch["actions"][1, 1] = 1
                recorded = batch["actions"].clone()
                targets = torch.zeros_like(batch["avail_actions"], dtype=torch.float)
                targets[:, 1, :, 1] = 6.0
                with patch.object(case.learner.target_critic, "forward", return_value=targets):
                    train_case(case)
                # Terminal target = 1. The cutoff adds 0.5 * 6 when enabled.
                stats = case.learner.logger.stats
                self.assertEqual(stats["target_mean"], 2.5 if bootstrap else 1.0)
                self.assertTrue(torch.equal(recorded, batch["actions"]))
                self.assertTrue(torch.isfinite(torch.tensor(stats["coma_loss"])))

    def test_empty_batch_does_not_advance_training(self) -> None:
        """Pass only final observations to the default learner.

        Returns:
            None. Both optimizers, normalization histories and clocks stay unchanged.
        """
        for name in ("coma", "coma_ns"):
            with self.subTest(name=name):
                case = make_case(name, standardise_returns=True)
                collect_actions(case)
                learner = case.learner
                case.batch["filled"][:, 1:] = 0
                before = optimizer_snapshot(case)
                counts = (learner.rew_ms.count, learner.ret_ms.count)
                train_case(case)
                assert_nested_equal(self, optimizer_snapshot(case), before)
                self.assertEqual(counts, (learner.rew_ms.count, learner.ret_ms.count))
                self.assertEqual((learner.critic_training_steps, learner.learner_updates), (0, 0))


if __name__ == "__main__":
    unittest.main()
