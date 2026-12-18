from __future__ import annotations

import tempfile
import unittest
from typing import Tuple
from unittest.mock import patch

import torch

from tests.helpers.component_helpers import (
    assert_nested_equal,
    collect_actions,
    make_case,
    seed_everything,
    train_case,
)


class TestPolicyConsistency(unittest.TestCase):
    """Check policy information, stochastic rollout decisions and resumed updates."""

    def setUp(self) -> None:
        """Fix all sampling streams before building each pair of models."""
        seed_everything(61)

    def test_updet_uses_only_private_history(self) -> None:
        """Perturb a teammate over a full recurrent sequence, keeping own inputs fixed."""
        case = make_case("updet")
        mac, batch = case.mac, case.batch
        mac.agent.eval()

        def unroll() -> torch.Tensor:
            """Return (batch, time, agent, action) scores from fresh memory."""
            mac.init_hidden(batch.batch_size)
            return torch.stack([mac.forward(batch, t) for t in range(batch.max_seq_length)], dim=1)

        with torch.no_grad():
            original = unroll()
            batch["obs"][0, :, 1] += 5
            changed = unroll()
        torch.testing.assert_close(original[:, :, 0], changed[:, :, 0], rtol=0, atol=0)
        self.assertFalse(torch.equal(original[0, :, 1], changed[0, :, 1]))

    def test_magic_replays_graph_noise_and_learns_pairwise_scores(self) -> None:
        """Check exact behavior probabilities and gradients through both schedulers."""
        case = make_case("magic")
        mac, batch = case.mac, case.batch
        mac.init_hidden(batch.batch_size)
        with torch.no_grad(), patch.object(
            mac.action_selector, "select_action", wraps=mac.action_selector.select_action
        ) as choose:
            mac.select_actions(batch, 0, 0)
            behavior = choose.call_args.args[0].clone()

        mac.init_hidden(batch.batch_size)
        torch.manual_seed(19)
        rng = torch.get_rng_state()
        rescored, _ = mac.forward(batch, 0, return_critic_inputs=True)
        torch.testing.assert_close(behavior, rescored, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

        schedulers = (mac.agent.sub_scheduler_mlp1, mac.agent.sub_scheduler_mlp2)
        before = [module[0].weight.detach().clone() for module in schedulers]
        for step in (10, 20, 30):
            collect_actions(case)
            train_case(case, t_env=step)
        for previous, module in zip(before, schedulers):
            self.assertFalse(torch.equal(previous, module[0].weight))
            scores = module(torch.randn(32, module[0].in_features))
            self.assertGreater(scores.softmax(-1)[:, 1].std().item(), 0.0)

    def test_emc_resume_matches_next_update_and_next_decay(self) -> None:
        """Match reward scaling, decay timing and policy updates across a save boundary."""
        live = make_case("emc")
        collect_actions(live)
        for t in (100000, 200000, 300000):
            train_case(live, t_env=t)
        restored = make_case("emc")
        with tempfile.TemporaryDirectory() as path:
            live.learner.save_models(path)
            restored.learner.load_models(path)
        restored.batch = live.batch
        for t, last, scale in ((300001, 300000, 0.000729), (400000, 400000, 0.0006561)):
            for case in (live, restored):
                seed_everything(123)
                train_case(case, t_env=t)
                curiosity = case.learner.vdn_learner
                self.assertEqual(curiosity.decay_stats_t, last)
                self.assertAlmostEqual(curiosity.args.curiosity_scale, scale, places=10)
            assert_nested_equal(self, live.mac.agent.state_dict(), restored.mac.agent.state_dict())

    def test_maven_resume_preserves_history_order_and_sampling(self) -> None:
        """Check empty, partial and wrapped histories and the first selector optimizer step."""
        for inserts in (0, 1, 3):
            with self.subTest(inserts=inserts), tempfile.TemporaryDirectory() as path:
                opts = dict(save_replay_buffer=True, bandit_buffer_size=3, bandit_update_epochs=1)
                case = make_case("maven", **opts)
                first = case.explorer
                state = case.batch["state"][:, 0]
                skill = first.sample(state)
                for i in range(inserts):
                    first.train(state + i, skill, [i + 1.0, i + 2.0], i)
                first.save_models(path)
                history = list(first.buffer)
                first.train(state, skill, [3.0, 4.0], 10)
                seed_everything(17)
                second = make_case("maven", **opts).explorer
                second.load_models(path)
                assert_nested_equal(self, history, list(second.buffer))
                second.train(state, skill, [3.0, 4.0], 10)
                assert_nested_equal(self, first.policy.state_dict(), second.policy.state_dict())
                assert_nested_equal(
                    self, first.optimizer.state_dict(), second.optimizer.state_dict()
                )

    def test_qtran_logs_masked_targets_and_values(self) -> None:
        """Use known mixer outputs to separate true TD targets from residuals and padding."""
        case = make_case("qtran")
        batch = case.batch
        batch["filled"][:, 2:] = 0
        batch["terminated"][:, 0] = 1
        batch["reward"][:, 0] = 7
        collect_actions(case)
        recorded = []

        def observe(
            module: torch.nn.Module,
            inputs: Tuple[object, ...],
            output: Tuple[torch.Tensor, torch.Tensor],
        ) -> None:
            """Retain the mixer outputs for an independent masked mean.

            Args:
                module: Online mixer used for both executed and greedy actions.
                inputs: Positional inputs provided by the learner.
                output: Flattened joint Q and state-value predictions.

            Returns:
                None: Appends detached predictions without changing the forward path.
            """
            recorded.append(tuple(x.detach() for x in output))

        handle = case.learner.mixer.register_forward_hook(observe)
        self.addCleanup(handle.remove)
        train_case(case)
        stats = case.learner.logger.stats
        self.assertAlmostEqual(stats["td_targets"], 7.0)
        for key, tensor in zip(("td_chosen_qs", "v_mean"), recorded[0]):
            expected = tensor.reshape(batch.batch_size, -1)[:, 0].mean().item()
            self.assertAlmostEqual(stats[key], expected, places=6)
