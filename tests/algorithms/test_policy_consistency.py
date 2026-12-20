from __future__ import annotations

import tempfile
import unittest
from typing import Tuple
from unittest.mock import patch

import torch

from pymarlzooplus.components.buffers.regular_buffer import transition_mask
from pymarlzooplus.components.buffers.replay_checkpoint import (
    load_replay_buffer,
    save_replay_buffer,
)
from tests.helpers.component_helpers import (
    assert_nested_equal,
    buffers,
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

    def test_soft_policy_controllers_evaluate_greedily_by_default(self) -> None:
        """Exercise the shipped shared, non-shared and per-agent action paths.

        Returns:
            None. Default evaluation preserves the random stream. With greedy
            selection disabled, evaluation replays the seeded training actions.
        """
        shared = ("coma", "ia2c", "maa2c", "ippo", "mappo")
        non_shared = tuple(name + "_ns" for name in shared)
        for name in shared + non_shared + ("eoi", "happo"):
            with self.subTest(algorithm=name):
                case = make_case(name)
                self.assertIs(case.args.test_greedy, True)
                case.batch["avail_actions"][..., -1] = 0
                before = torch.get_rng_state()
                actions = collect_actions(case, test_mode=True)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertTrue((actions != case.args.n_actions - 1).all())

                sampling = make_case(name, test_greedy=False)
                sampling.batch["avail_actions"][..., -1] = 0
                before = torch.get_rng_state()
                training = collect_actions(sampling)
                after = torch.get_rng_state()
                self.assertFalse(torch.equal(before, after))
                torch.set_rng_state(before)
                evaluation = collect_actions(sampling, test_mode=True)
                self.assertTrue(torch.equal(evaluation, training))
                self.assertTrue(torch.equal(torch.get_rng_state(), after))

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
        """Check reconstruction from saved noise without retaining rollout graphs.

        Returns:
            None: Rescoring repeats the policy probabilities without drawing noise.
            Both schedulers learn input-dependent scores from actual updates.
        """
        case = make_case("magic", graph_reuse_mode="replay_noise")
        self.assertNotIn("magic_output_index", case.batch.scheme)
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

    def test_magic_modes_match_actions_gradients_and_updates(self) -> None:
        """Compare retained and reconstructed graphs under identical random draws.

        Returns:
            None: Only replay_noise reruns the policy and critic at training time.
            Both paths update the two schedulers and agree on the joint optimizer step.
        """
        original = make_case("magic")
        self.assertEqual(original.args.graph_reuse_mode, "original")
        seed_everything(61)
        replay = make_case("magic", graph_reuse_mode="replay_noise")
        for step in (10, 20):
            torch.manual_seed(step)
            expected = collect_actions(original)
            torch.manual_seed(step)
            self.assertTrue(torch.equal(collect_actions(replay), expected))
            self.assertTrue(torch.equal(original.batch["magic_noise"], replay.batch["magic_noise"]))

            for case, calls in ((original, 0), (replay, replay.batch.max_seq_length - 1)):
                policy_call = patch.object(case.mac, "forward", wraps=case.mac.forward)
                value_call = patch.object(
                    case.learner.critic, "forward", wraps=case.learner.critic.forward
                )
                with policy_call as actor, value_call as critic:
                    train_case(case, t_env=step)
                self.assertEqual(actor.call_count, calls)
                self.assertEqual(critic.call_count, calls)
                self.assertFalse(case.mac._rollout_outputs)

            for live, rebuilt in zip(original.learner.params, replay.learner.params):
                torch.testing.assert_close(live.grad, rebuilt.grad)
                torch.testing.assert_close(live, rebuilt)
            agent = original.mac.agent
            for scheduler in (agent.sub_scheduler_mlp1, agent.sub_scheduler_mlp2):
                gradient = scheduler[0].weight.grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertTrue(torch.count_nonzero(gradient))

    def test_magic_retained_outputs_follow_sampled_episodes(self) -> None:
        """Check multiple collections, intervening evaluation and reordered replay rows.

        Returns:
            None: Every valid sampled action distribution and value matches an independent
            unroll of its own saved noise. Replay storage has no gradient history.
        """
        case = make_case("magic")
        mac, batch = case.mac, case.batch
        scheme = {name: field for name, field in batch.scheme.items() if name != "filled"}
        ring = buffers.ReplayBuffer(scheme, batch.groups, 4, batch.max_seq_length)
        self.addCleanup(ring.close)
        for _ in range(2):
            collect_actions(case)
            ring.insert_episode_batch(batch)
            count = len(mac._rollout_outputs)
            collect_actions(case, test_mode=True)
            self.assertEqual(len(mac._rollout_outputs), count)
        sample = ring[[3, 0, 2], :4]
        self.assertFalse(any(t.requires_grad for t in sample.data.transition_data.values()))
        sample["filled"][0, 2:] = 0
        sample["magic_output_index"][0, 1:] = 0
        mask = transition_mask(sample)
        retained = mac.take_rollout_outputs(sample, mask)
        self.assertIsNotNone(retained)
        with torch.no_grad():
            reference = case.learner._policy_and_values(sample, mask)
        for actual, expected in zip(retained, reference):
            valid = mask[..., 0].bool()
            torch.testing.assert_close(actual[valid], expected[valid])
            self.assertTrue(actual.requires_grad)

    def test_magic_restored_batch_rebuilds_expired_graphs(self) -> None:
        """Restore partial replay and mix it with a new collection.

        Returns:
            None: The saved Gumbel draws recover the whole sampled batch when
            the old live graph is unavailable, even with new outputs pending.
        """
        case = make_case("magic", save_replay_buffer=True)
        batch = case.batch
        scheme = {name: field for name, field in batch.scheme.items() if name != "filled"}
        ring = buffers.ReplayBuffer(scheme, batch.groups, 4, batch.max_seq_length)
        self.addCleanup(ring.close)
        collect_actions(case)
        ring.insert_episode_batch(batch)
        with tempfile.TemporaryDirectory() as path:
            case.learner.save_models(path)
            save_replay_buffer(path, ring, case.args)
            ring.clear()
            case.learner.load_models(path)
            self.assertFalse(case.mac._rollout_outputs)
            load_replay_buffer(path, ring, case.args)
            self.assertFalse(ring["magic_output_index"][:2].any())
        collect_actions(case)
        ring.insert_episode_batch(batch)
        sample = ring[[2, 0], :]
        with patch.object(case.mac, "forward", wraps=case.mac.forward) as actor:
            case.learner.train(sample, t_env=10, episode_num=0)
        self.assertEqual(actor.call_count, sample.max_seq_length - 1)
        self.assertFalse(case.mac._rollout_outputs)
        self.assertTrue(all(torch.isfinite(p).all() for p in case.learner.params))

    def test_magic_rejects_unknown_mode_without_launcher(self) -> None:
        """Check the controller's validation for direct registry construction.

        Returns:
            None: A typo fails with a diagnostic naming the configuration key.
        """
        with self.assertRaisesRegex(AssertionError, "graph_reuse_mode"):
            make_case("magic", graph_reuse_mode="unknown")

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
