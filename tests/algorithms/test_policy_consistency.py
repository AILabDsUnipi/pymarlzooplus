from __future__ import annotations

import tempfile
import unittest
from itertools import product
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
    optimizer_snapshot,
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
            selection disabled, evaluation samples the unmodified legal policy.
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
                # COMA explores only during training. Check its evaluation against
                # independently sampled actor probabilities, including action history.
                if name in ("coma", "coma_ns"):
                    sampling.mac.init_hidden(sampling.batch.batch_size)
                    expected = []
                    with torch.no_grad():
                        for t in range(sampling.batch.max_seq_length):
                            policy = sampling.mac.forward(sampling.batch, t, test_mode=True)
                            action = torch.distributions.Categorical(policy).sample()
                            expected.append(action)
                            sampling.batch["actions_onehot"][:, t].copy_(
                                torch.nn.functional.one_hot(action, sampling.args.n_actions)
                            )
                    reference = torch.stack(expected, dim=1)
                else:
                    reference = collect_actions(sampling)
                after = torch.get_rng_state()
                self.assertFalse(torch.equal(before, after))
                torch.set_rng_state(before)
                evaluation = collect_actions(sampling, test_mode=True)
                self.assertTrue(torch.equal(evaluation, reference))
                self.assertTrue(torch.equal(torch.get_rng_state(), after))

    def test_zero_coma_epsilon_samples_the_unmixed_actor(self) -> None:
        """Check that zero endpoints disable mixing while keeping training stochastic.

        Returns:
            None. Training samples and RNG state match sampled evaluation exactly.
            Both actor and critic parameters stay finite through a real update.
        """
        for name in ("coma", "coma_ns"):
            with self.subTest(algorithm=name):
                case = make_case(name, epsilon_start=0, epsilon_finish=0, test_greedy=False)
                case.batch["avail_actions"][..., -1] = 0
                before = torch.get_rng_state()
                actions = collect_actions(case)
                after = torch.get_rng_state()
                self.assertFalse(torch.equal(before, after))
                self.assertFalse(case.batch["coma_epsilon"].any())
                self.assertTrue((actions != case.args.n_actions - 1).all())
                torch.set_rng_state(before)
                torch.testing.assert_close(actions, collect_actions(case, test_mode=True))
                self.assertTrue(torch.equal(torch.get_rng_state(), after))
                train_case(case)
                for state in optimizer_snapshot(case).values():
                    self.assertTrue(all(torch.isfinite(p).all() for p in state["parameters"]))

    def test_coma_records_each_episode_and_only_mixes_legal_actions(self) -> None:
        """Check reference and custom schedules, masks, gradients and evaluation.

        Returns:
            None. The first collection uses the start value. Each parallel row
            keeps its own episode ordinal. The PyMARL clock uses environment steps.
        """
        schedules = (
            (0.5, 0.02, 750, "episodes"),
            (0.5, 0.01, 100000, "env_steps"),
            (0.83, 0.11, 5, "episodes"),
            (0.75, 0.25, 12, "env_steps"),
            (0.4, 0.4, 1, "episodes"),
        )
        variants = product(("coma", "coma_ns"), schedules, (True, False))
        for name, schedule, mask_first in variants:
            start, finish, duration, unit = schedule
            with self.subTest(algorithm=name, schedule=schedule, mask_first=mask_first):
                case = make_case(
                    name,
                    epsilon_start=start,
                    epsilon_finish=finish,
                    epsilon_anneal_time=duration,
                    epsilon_anneal_unit=unit,
                    mask_before_softmax=mask_first,
                )
                mac, batch = case.mac, case.batch
                batch["avail_actions"][0, :, 0, 0] = 0
                batch["avail_actions"][1, :, 1, 1:] = 0
                for episode, step in (
                    (0, 0),
                    (2, 6),
                    (4, 12),
                    (375, 50000),
                    (749, 100000),
                    (900, 110000),
                ):
                    mac.coma_exploration.episodes = episode
                    mac.init_hidden(batch.batch_size)
                    with patch.object(
                        mac.action_selector,
                        "select_action",
                        wraps=mac.action_selector.select_action,
                    ) as choose:
                        mac.select_actions(batch, 0, step)
                        sampled = choose.call_args.args[0]
                        mac.select_actions(batch, 1, step + 1, bs=[1])
                    counts = (episode, episode + 1) if unit == "episodes" else (step, step)
                    values = [
                        finish + (start - finish) * max(0, 1 - count / duration)
                        for count in counts
                    ]
                    epsilon = torch.tensor(values).view(2, 1, 1)
                    torch.testing.assert_close(batch["coma_epsilon"], epsilon[:, 0])
                    self.assertAlmostEqual(mac.action_selector.epsilon, values[0])
                    mac.init_hidden(batch.batch_size)
                    raw = mac.forward(batch, 0, test_mode=True)
                    legal = batch["avail_actions"][:, 0].float()
                    uniform = legal / legal.sum(-1, keepdim=True)
                    expected = (1 - epsilon) * raw + epsilon * uniform
                    torch.testing.assert_close(sampled, expected)
                    mac.init_hidden(batch.batch_size)
                    rescored = mac.forward(batch, 0)
                    torch.testing.assert_close(rescored, expected)
                    self.assertTrue(rescored.requires_grad)
                    self.assertFalse(batch["coma_epsilon"].requires_grad)
                    mac.init_hidden(batch.batch_size)
                    with patch.object(
                        mac.action_selector,
                        "select_action",
                        wraps=mac.action_selector.select_action,
                    ) as choose:
                        mac.select_actions(batch, 0, step, test_mode=True)
                    torch.testing.assert_close(choose.call_args.args[0], raw)
                    self.assertEqual(mac.coma_exploration.episodes, episode + 2)
                    torch.testing.assert_close(batch["coma_epsilon"], epsilon[:, 0])

    def test_coma_update_uses_the_collected_mixture_and_its_gradient(self) -> None:
        """Independently derive the baseline, loss and policy gradients after reordering.

        Returns:
            None. Both critics train on real data. Actor scores use the recorded
            mixture for each row even after the exploration clock has advanced.
        """
        for name in ("coma", "coma_ns"):
            with self.subTest(algorithm=name):
                # The batch actor uses the pre-update critic evaluated below.
                case = make_case(
                    name, entropy_coef=0.1, grad_norm_clip=1000, critic_update_mode="batch"
                )
                mac, batch = case.mac, case.batch
                batch["avail_actions"][0, :, 0, 0] = 0
                mac.coma_exploration.episodes = 749
                collect_actions(case)
                # Reuse a first-episode sample and a late one in reverse order.
                case.batch = batch[0:1, :]
                mac.coma_exploration.episodes = 0
                collect_actions(case)
                sample = batch[[1, 0], :]
                mac.coma_exploration.episodes = 900
                mac.init_hidden(2)
                timesteps = range(sample.max_seq_length - 1)
                raw = torch.stack([mac.forward(sample, t, test_mode=True) for t in timesteps], 1)
                legal = sample["avail_actions"][:, :-1].float()
                weight = torch.tensor([0.02, 0.5]).view(2, 1, 1, 1)
                pi = (1 - weight) * raw + weight * legal / legal.sum(-1, keepdim=True)
                actions = sample["actions"][:, :-1]
                with torch.no_grad():
                    q = case.learner.critic(sample)[:, :-1]
                    advantage = q.gather(-1, actions).squeeze(-1) - (pi * q).sum(-1)
                log_prob = pi.gather(-1, actions).squeeze(-1).log()
                entropy = -(pi * (pi + 1e-10).log()).sum(-1)
                loss = -(advantage * log_prob + 0.1 * entropy).mean()
                expected = torch.autograd.grad(loss, case.learner.agent_params)
                case.learner.train(sample, t_env=123456, episode_num=900)
                stats = case.learner.logger.stats
                self.assertAlmostEqual(stats["coma_loss"], loss.item(), places=6)
                self.assertAlmostEqual(stats["advantage_mean"], advantage.mean().item(), places=6)
                for parameter, gradient in zip(case.learner.agent_params, expected):
                    torch.testing.assert_close(parameter.grad, gradient, rtol=1e-5, atol=1e-7)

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

    def test_emc_curiosity_scale_stops_at_the_first_crossing(self) -> None:
        """Exercise a decreasing and an increasing schedule through real EMC updates.

        Returns:
            None. The first cycle multiplies normally. The second reaches the
            configured bound immediately and later updates keep it there.
        """
        for rate, first, stop in ((0.9, 0.0009, 0.00085), (1.2, 0.0012, 0.0013)):
            with self.subTest(rate=rate):
                case = make_case(
                    "emc",
                    curiosity_scale=0.001,
                    curiosity_decay_rate=rate,
                    curiosity_decay_cycle=10,
                    curiosity_decay_stop=stop,
                    learner_log_interval=1,
                )
                collect_actions(case)
                curiosity = case.learner.vdn_learner
                # Several replay updates can share one collection's environment step.
                for step in (10, 10, 19):
                    train_case(case, t_env=step)
                    self.assertAlmostEqual(curiosity.args.curiosity_scale, first, places=12)
                    self.assertEqual(curiosity.decay_stats_t, 10)
                for step in (20, 21, 30):
                    train_case(case, t_env=step)
                    self.assertEqual(curiosity.args.curiosity_scale, stop)
                    self.assertEqual(curiosity.logger.stats["curiosity_scale"], stop)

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
