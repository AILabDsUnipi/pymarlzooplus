from __future__ import annotations

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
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

    def test_a2c_excludes_unused_action_indices_before_policy_scoring(self) -> None:
        """Check actor lookups with short rollouts and EOI exploration overrides.

        Returns:
            None. Padding cannot affect either optimizer. EOI retains the
            override mask for the actor and trains the critic on real steps.
        """
        variants = (
            ("ia2c", {}),
            ("ia2c_ns", {}),
            ("maa2c", {}),
            ("maa2c_ns", {}),
            ("eoi", {"eoi_mode": "reward_shaping"}),
            ("eoi", {"eoi_mode": "exploration"}),
        )
        for name, options in variants:
            with self.subTest(name=name, options=options):
                updates = []
                for poison in (False, True):
                    seed_everything(61)
                    case = make_case(name, **options)
                    collect_actions(case)
                    batch = case.batch
                    batch["filled"][0, 2:] = 0
                    if "eoi_override" in batch.scheme:
                        batch["eoi_override"][1, 0, 0] = True
                    if poison:
                        batch["actions"][0, 1:] = -1
                    recorded = batch["actions"].clone()
                    train_case(case)
                    self.assertTrue(torch.equal(recorded, batch["actions"]))
                    self.assertTrue(case.learner.critic_optimiser.state)
                    self.assertTrue(case.learner.agent_optimiser.state)
                    updates.append(optimizer_snapshot(case))
                assert_nested_equal(self, updates[0], updates[1])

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

    def test_magic_empty_inbox_preserves_the_scheduler_gradient(self) -> None:
        """Check the released two-mask rule for a receiver without senders.

        Returns:
            None. A closed row contributes no message but still trains its
            two edge scores. A single open edge passes its sender unchanged.
        """
        from pymarlzooplus.modules.agents.magic_agent import magicGraphAttention

        for average in (True, False):
            layer = magicGraphAttention(
                in_features=1,
                out_features=1,
                num_heads=2,
                average=average,
            )
            with torch.no_grad():
                layer.W.fill_(1)
                layer.a_i.zero_()
                layer.a_j.zero_()
                layer.bias.zero_()
            features = torch.tensor([[2.0], [6.0]], requires_grad=True)
            edges = torch.tensor([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
            messages = layer(features, edges)
            expected = torch.tensor([[0.0], [2.0]]).expand_as(messages)
            torch.testing.assert_close(messages, expected)

            # The first receiver's pre-mask weights are 1/2 for each head.
            messages[0].mean().backward()
            torch.testing.assert_close(edges.grad[0], torch.tensor([1.0, 3.0]))
            torch.testing.assert_close(features.grad, torch.zeros_like(features))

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

    def test_magic_detaches_only_between_recurrent_segments(self) -> None:
        """Trace the observations that can affect each head across step ten.

        Returns:
            None. Detachment preserves all forward results. Both the action and
            value at a boundary still learn from the entire segment ending there.
            No gradient through either the hidden or the cell state crosses it.
        """
        reference = None
        for reuse, gap in product(("original", "replay_noise"), (0, 1, 2, 10)):
            with self.subTest(reuse=reuse, gap=gap):
                seed_everything(61)
                case = make_case("magic", graph_reuse_mode=reuse, detach_gap=gap, episode_limit=12)
                obs = case.batch["obs"].requires_grad_()
                actions = collect_actions(case)
                mask = transition_mask(case.batch)
                policy, values = case.learner._policy_and_values(case.batch, mask)
                if reference is None:
                    reference = (actions, policy.detach(), values.detach())
                torch.testing.assert_close((actions, policy, values), reference)

                for t in (9, 10, 11):
                    start = (t // gap) * gap if gap else 0
                    for head in (policy[:, t, :, 0], values[:, t]):
                        gradient = torch.autograd.grad(head.sum(), obs, retain_graph=True)[0]
                        active = gradient.abs().sum(dim=(0, 2, 3)).nonzero().flatten()
                        self.assertEqual(active.tolist(), list(range(start, t + 1)))

    def test_magic_message_layers_follow_the_configured_path(self) -> None:
        """Check scheduler inputs, message processing and gradients for all four pairs.

        Returns:
            None. Forced open edges make the two-round reference independent
            of random scheduler scores. Disabled layers own no parameters.
        """
        for encode, decode in product((False, True), repeat=2):
            with self.subTest(encode=encode, decode=decode):
                case = make_case("magic", message_encoder=encode, message_decoder=decode)
                agent = case.mac.agent
                n = case.args.n_agents
                hidden = torch.randn(n, case.args.hidden_dim, requires_grad=True)
                draws = torch.zeros(2, n, n, 2)
                draws[..., 1] = 100
                for layer, active in (
                    (agent.message_encoder, encode),
                    (agent.message_decoder, decode),
                ):
                    if active:
                        self.assertIsInstance(layer, torch.nn.Linear)
                    else:
                        self.assertFalse(list(layer.parameters()))

                with patch.object(
                    agent.gat_encoder,
                    "forward",
                    wraps=agent.gat_encoder.forward,
                ) as scheduler:
                    actual = agent._communicate(hidden, draws)
                with torch.no_grad():
                    initial = agent.message_encoder(hidden) if encode else hidden
                    torch.testing.assert_close(scheduler.call_args.args[0], initial)
                    edges = torch.ones(n, n)
                    first = torch.nn.functional.elu(agent.sub_processor1(initial, edges))
                    final = agent.sub_processor2(first, edges)
                    expected = agent.message_decoder(final) if decode else final
                    torch.testing.assert_close(actual, expected)

                actual.square().sum().backward()
                for tensor in (
                    hidden,
                    *agent.message_encoder.parameters(),
                    *agent.message_decoder.parameters(),
                ):
                    self.assertTrue(torch.isfinite(tensor.grad).all())
                    self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)

    def test_magic_graph_encoder_averages_heads_before_pairing_agents(self) -> None:
        """Check the default scheduler input with a distinct signal in each head.

        Returns:
            None. Every sender has a unit first coordinate. Head k projects
            it to k in all 32 channels, so the eight-head mean must be 4.5
            per agent. The two schedulers each consume two such vectors.
        """
        case = make_case("magic")
        agent = case.mac.agent
        encoder = agent.gat_encoder
        self.assertEqual((encoder.out_features, encoder.num_heads), (32, 8))
        with torch.no_grad():
            encoder.W.zero_()
            encoder.W[0].copy_(torch.arange(1, 9).repeat_interleave(32))
            encoder.bias.zero_()
        n = case.args.n_agents
        features = torch.ones(n, case.args.hidden_dim)
        encoded = encoder(features, torch.ones(n, n))
        torch.testing.assert_close(encoded, torch.full((n, 32), 4.5))
        for scheduler in (agent.sub_scheduler_mlp1, agent.sub_scheduler_mlp2):
            self.assertEqual(scheduler[0].in_features, 64)
        encoded.sum().backward()
        # Each head contributes one eighth of each receiver's feature.
        torch.testing.assert_close(encoder.W.grad[0], torch.full((256,), n / 8))

    def test_magic_processors_receive_the_configured_graphs(self) -> None:
        """Check the actual adjacencies consumed by both attention processors.

        Returns:
            None. Independent schedulers can disagree, shared rounds receive
            the same differentiable tensor, and complete graphs require no
            graph draws or scheduler parameters.
        """
        for mode, count in (("independent", 2), ("shared", 1), ("complete", 0)):
            with self.subTest(mode=mode):
                case = make_case("magic", communication_graph_mode=mode)
                mac, batch = case.mac, case.batch
                agent = mac.agent
                self.assertEqual(agent.gat_encoder is not None, count > 0)
                self.assertEqual(agent.sub_scheduler_mlp1 is not None, count > 0)
                self.assertEqual(agent.sub_scheduler_mlp2 is not None, count == 2)
                n = case.args.n_agents
                if count:
                    draws = batch["magic_noise"][:, 0]
                    self.assertEqual(draws.shape[1:], (count, n, n, 2))
                    # Force self-loops in round one and the opposite links in
                    # round two wherever the second scheduler exists.
                    draws.zero_()
                    draws[:, 0, :, :, 1] = 100 * (2 * torch.eye(n) - 1)
                    if count == 2:
                        draws[:, 1] = -draws[:, 0]
                else:
                    self.assertNotIn("magic_noise", batch.scheme)
                    rng = torch.get_rng_state()
                    collect_actions(case, test_mode=True)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))

                mac.init_hidden(batch.batch_size)
                first, second = agent.sub_processor1, agent.sub_processor2
                with patch.object(first, "forward", wraps=first.forward) as one, patch.object(
                    second, "forward", wraps=second.forward
                ) as two:
                    mac.forward(batch, t=0)
                adj1 = one.call_args.args[1]
                adj2 = two.call_args.args[1]
                torch.testing.assert_close(adj1, torch.eye(n) if count else torch.ones(n, n))
                if mode == "independent":
                    torch.testing.assert_close(adj2, 1 - torch.eye(n))
                else:
                    self.assertIs(adj1, adj2)
                self.assertEqual(adj1.requires_grad, count > 0)
                self.assertEqual(adj2.requires_grad, count > 0)

    def test_magic_second_scheduler_responds_only_to_its_configured_input(self) -> None:
        """Switch the first graph while fixing the second scheduler's noise.

        Returns:
            None. Only the first-round variant changes its second graph and
            backpropagates that decision through the first processor and links.
        """
        for source in ("initial_encoding", "first_round_messages"):
            with self.subTest(source=source):
                agent = make_case(
                    "magic",
                    second_scheduler_input=source,
                    hidden_dim=2,
                    message_encoder=False,
                    gat_hidden_dim=1,
                    gat_num_heads=2,
                    graph_encoder_output_dim=4,
                ).mac.agent
                first, second = agent.sub_processor1, agent.sub_processor2
                scheduler = agent.sub_scheduler_mlp2
                initial = source == "initial_encoding"
                self.assertEqual(scheduler[0].in_features, 8 if initial else 4)
                with torch.no_grad():
                    # The initial graph encoding is a fixed positive vector.
                    # The first processor copies the selected sender's two
                    # coordinates through separate heads and applies ELU.
                    agent.gat_encoder.W.zero_()
                    agent.gat_encoder.bias.fill_(0.25)
                    first.W.copy_(torch.eye(2))
                    first.a_i.zero_()
                    first.a_j.zero_()
                    first.bias.zero_()
                    for layer in (agent.sub_scheduler_mlp1, scheduler):
                        for parameter in layer.parameters():
                            parameter.zero_()
                    # The link logit equals the receiver's first coordinate.
                    # Offset the intermediate values to keep both ReLUs active.
                    scheduler[0].weight[0, 0] = 1
                    scheduler[0].bias[0] = 2
                    scheduler[2].weight[0, 0] = 1
                    scheduler[4].weight[1, 0] = 1
                    scheduler[4].bias[1] = -2

                hidden = torch.tensor([[2.0, 0.0], [-2.0, 0.0]])
                for edges in (torch.eye(2), 1 - torch.eye(2)):
                    noise = torch.zeros(2, 2, 2, 2)
                    noise[0, :, :, 1] = 2 * edges - 1
                    first_call = patch.object(first, "forward", wraps=first.forward)
                    second_call = patch.object(second, "forward", wraps=second.forward)
                    scoring = patch.object(scheduler, "forward", wraps=scheduler.forward)
                    with first_call as one, second_call as two, scoring as score:
                        agent._communicate(hidden, noise)
                    adj1, adj2 = one.call_args.args[1], two.call_args.args[1]
                    torch.testing.assert_close(adj1, edges)
                    messages = torch.nn.functional.elu(edges @ hidden)
                    torch.testing.assert_close(two.call_args.args[0], messages)
                    features = torch.full((2, 4), 0.25) if initial else messages
                    receiver = score.call_args.args[0][:, 0, : features.size(1)]
                    torch.testing.assert_close(receiver, features)
                    expected = (features[:, :1] > 0).float().expand_as(adj2)
                    torch.testing.assert_close(adj2, expected)

                    gradients = torch.autograd.grad(
                        adj2.sum(),
                        (adj1, first.W),
                        allow_unused=True,
                    )
                    for gradient in gradients:
                        if initial:
                            self.assertIsNone(gradient)
                        else:
                            self.assertTrue(torch.isfinite(gradient).all())
                            self.assertGreater(torch.count_nonzero(gradient).item(), 0)

    def test_magic_modes_match_actions_gradients_and_updates(self) -> None:
        """Compare retained and reconstructed graphs under identical random draws.

        Returns:
            None: Only replay_noise reruns the policy and critic at training time.
            Both paths update every active scheduler and agree on the joint optimizer step.
        """
        defaults = make_case("magic").args
        self.assertEqual(defaults.graph_reuse_mode, "original")
        self.assertEqual(defaults.communication_graph_mode, "independent")
        self.assertEqual(defaults.second_scheduler_input, "initial_encoding")
        self.assertIs(defaults.message_encoder, True)
        self.assertIs(defaults.message_decoder, True)
        self.assertEqual(defaults.detach_gap, 10)
        for mode, source in (
            ("independent", "initial_encoding"),
            ("independent", "first_round_messages"),
            ("shared", "initial_encoding"),
            ("complete", "initial_encoding"),
        ):
            with self.subTest(mode=mode, source=source):
                self._compare_magic_updates(mode, source)

    def _compare_magic_updates(self, mode: str, source: str) -> None:
        """Train identical policies with live and reconstructed recurrent segments.

        Args:
            mode: Communication pattern to hold fixed for both policies.
            source: Feature source for the second independent scheduler.

        Returns:
            None. Compare sampled actions, forward counts, gradients and parameters.
        """
        options = dict(communication_graph_mode=mode, second_scheduler_input=source, detach_gap=2)
        seed_everything(61)
        original = make_case("magic", **options)
        seed_everything(61)
        replay = make_case("magic", graph_reuse_mode="replay_noise", **options)
        for step in (10, 20):
            torch.manual_seed(step)
            expected = collect_actions(original)
            torch.manual_seed(step)
            self.assertTrue(torch.equal(collect_actions(replay), expected))
            if mode != "complete":
                self.assertTrue(
                    torch.equal(original.batch["magic_noise"], replay.batch["magic_noise"])
                )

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
                if scheduler is None:
                    continue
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

    def test_magic_excludes_non_decisions_before_gather_and_value_loss(self) -> None:
        """Corrupt only unused action indices and network outputs in a short episode.

        Returns:
            None. Live and reconstructed policies each give the same finite
            losses, parameter updates and optimizer state as clean padding.
        """
        for mode in ("original", "replay_noise"):
            with self.subTest(mode=mode):
                cases = []
                for poison in (False, True):
                    seed_everything(41)
                    case = make_case("magic", graph_reuse_mode=mode, entropy_coef=0.1)
                    collect_actions(case)
                    batch = case.batch
                    batch["filled"][0, 2:] = 0
                    mask = transition_mask(batch)
                    policy, values = case.learner._policy_and_values(batch, mask)
                    if poison:
                        # The observation at t=1 is the last one in episode
                        # zero. Its placeholder and every later slot are idle.
                        batch["actions"][0, 1:] = case.args.n_actions
                        policy = policy.masked_fill(mask.unsqueeze(-1) == 0, float("nan"))
                        values = values.masked_fill(mask == 0, float("nan"))
                    with patch.object(
                        case.learner,
                        "_policy_and_values",
                        return_value=(policy, values),
                    ):
                        train_case(case)
                    cases.append(case)

                clean, poisoned = (case.learner for case in cases)
                for key in ("loss", "action_loss", "value_loss", "entropy", "pi_max"):
                    self.assertEqual(clean.logger.stats[key], poisoned.logger.stats[key])
                for expected, actual in zip(clean.params, poisoned.params):
                    self.assertTrue(torch.isfinite(actual).all())
                    torch.testing.assert_close(actual, expected)
                assert_nested_equal(
                    self,
                    poisoned.optimiser.state_dict(),
                    clean.optimiser.state_dict(),
                )

    def test_magic_restored_batch_rebuilds_expired_graphs(self) -> None:
        """Restore partial replay and mix it with a new collection.

        Returns:
            None. Reconstruction works with zero, one or two sets of draws
            even when the controller also holds newly collected outputs.
        """
        for mode in ("independent", "shared", "complete"):
            with self.subTest(mode=mode):
                self._check_magic_restored_batch(mode)

    def _check_magic_restored_batch(self, mode: str) -> None:
        """Verify that the replay archive preserves the sampled communication links.

        Args:
            mode: Communication pattern to restore after a partial collection.

        Returns:
            None. Rebuilt outputs match the original ones on valid transitions
            and a subsequent mixed batch trains with finite parameters.
        """
        case = make_case("magic", communication_graph_mode=mode, save_replay_buffer=True)
        batch = case.batch
        scheme = {name: field for name, field in batch.scheme.items() if name != "filled"}
        ring = buffers.ReplayBuffer(scheme, batch.groups, 4, batch.max_seq_length)
        self.addCleanup(ring.close)
        collect_actions(case)
        ring.insert_episode_batch(batch)
        # Keep the live outputs until load_models clears them. The fixture
        # also collects an action at the final bootstrap observation.
        retained = torch.stack(case.mac._rollout_outputs[:-1], dim=1).detach()
        expected = (retained[..., :-1], retained[..., -1])
        with tempfile.TemporaryDirectory() as path:
            case.learner.save_models(path)
            save_replay_buffer(path, ring, case.args)
            ring.clear()
            self.assertTrue(case.mac._rollout_outputs)
            case.learner.load_models(path)
            self.assertFalse(case.mac._rollout_outputs)
            load_replay_buffer(path, ring, case.args)
            self.assertFalse(ring["magic_output_index"][:2].any())
        restored = ring[:2, :]
        with torch.no_grad():
            actual = case.learner._policy_and_values(restored, transition_mask(restored))
        torch.testing.assert_close(actual, expected)
        collect_actions(case)
        ring.insert_episode_batch(batch)
        sample = ring[[2, 0], :]
        with patch.object(case.mac, "forward", wraps=case.mac.forward) as actor:
            case.learner.train(sample, t_env=10, episode_num=0)
        self.assertEqual(actor.call_count, sample.max_seq_length - 1)
        self.assertFalse(case.mac._rollout_outputs)
        self.assertTrue(all(torch.isfinite(p).all() for p in case.learner.params))

    def test_magic_checkpoint_requires_matching_communication_graphs(self) -> None:
        """Distinguish architecture changes from training controls on resume.

        Returns:
            None. A different scheduler count or encoder layout fails before
            loading weights, even when the projection matrix still fits.
            Changing the gradient interval or rollout recovery preserves the
            saved agent weights and optimizer moments.
        """
        modes = ("independent", "shared", "complete")
        for mode in modes:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as path:
                case = make_case("magic", communication_graph_mode=mode)
                collect_actions(case)
                train_case(case)
                case.learner.save_models(path)
                if mode != "complete":
                    for width, heads in ((32, 4), (64, 4)):
                        changed = make_case(
                            "magic",
                            communication_graph_mode=mode,
                            graph_encoder_output_dim=width,
                            graph_encoder_num_heads=heads,
                        )
                        with self.assertRaisesRegex(ValueError, "graph_encoder_"):
                            changed.learner.load_models(path)
                for other in modes:
                    resumed = make_case(
                        "magic",
                        communication_graph_mode=other,
                        graph_reuse_mode="replay_noise",
                        detach_gap=0,
                    )
                    if other != mode:
                        with self.assertRaisesRegex(ValueError, "communication_graph_mode"):
                            resumed.learner.load_models(path)
                        continue
                    resumed.learner.load_models(path)
                    assert_nested_equal(
                        self,
                        resumed.mac.agent.state_dict(),
                        case.mac.agent.state_dict(),
                    )
                    assert_nested_equal(
                        self,
                        resumed.learner.optimiser.state_dict(),
                        case.learner.optimiser.state_dict(),
                    )

    def test_magic_checkpoint_distinguishes_scheduler_inputs_at_equal_widths(self) -> None:
        """Enforce input semantics only when a second scheduler exists.

        Returns:
            None. Equal-sized but incompatible independent schedulers are
            rejected before loading. A changed inactive setting is harmless.
        """
        for mode in ("independent", "shared", "complete"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as path:
                options = dict(
                    communication_graph_mode=mode,
                    graph_encoder_output_dim=8,
                    gat_num_heads=2,
                    gat_hidden_dim=4,
                )
                source = make_case(
                    "magic",
                    second_scheduler_input="first_round_messages",
                    **options,
                )
                source.learner.save_models(path)
                metadata = Path(path) / "checkpoint_metadata.json"
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                other = make_case("magic", **options)
                if mode != "independent":
                    self.assertNotIn("second_scheduler_input", saved)
                    other.learner.load_models(path)
                    continue
                self.assertEqual(saved["second_scheduler_input"], "first_round_messages")
                with self.assertRaisesRegex(ValueError, "second_scheduler_input"):
                    other.learner.load_models(path)
                matching = make_case(
                    "magic",
                    second_scheduler_input="first_round_messages",
                    **options,
                )
                matching.learner.load_models(path)
                assert_nested_equal(
                    self,
                    matching.mac.agent.state_dict(),
                    source.mac.agent.state_dict(),
                )
                del saved["second_scheduler_input"]
                metadata.write_text(json.dumps(saved), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "second_scheduler_input"):
                    other.learner.load_models(path)

    def test_magic_message_layers_are_required_checkpoint_settings(self) -> None:
        """Train a decoder-only policy and enforce the projection layout on restore.

        Returns:
            None. Replay can recover the same weights and optimizer moments.
            An encoder-only policy of equal size and old metadata both fail
            before any checkpoint parameters are applied.
        """
        settings = dict(communication_graph_mode="complete", message_encoder=False)
        with tempfile.TemporaryDirectory() as path:
            case = make_case("magic", **settings)
            weight = case.mac.agent.message_decoder.weight
            initial = weight.detach().clone()
            collect_actions(case)
            train_case(case)
            self.assertTrue(torch.isfinite(weight).all())
            self.assertFalse(torch.equal(initial, weight))
            case.learner.save_models(path)

            resumed = make_case("magic", graph_reuse_mode="replay_noise", **settings)
            resumed.learner.load_models(path)
            assert_nested_equal(self, resumed.mac.agent.state_dict(), case.mac.agent.state_dict())
            assert_nested_equal(
                self,
                resumed.learner.optimiser.state_dict(),
                case.learner.optimiser.state_dict(),
            )

            for encode, decode, key in (
                (True, True, "message_encoder"),
                (False, False, "message_decoder"),
                (True, False, "message_encoder"),
            ):
                other = make_case(
                    "magic",
                    communication_graph_mode="complete",
                    message_encoder=encode,
                    message_decoder=decode,
                    evaluate=True,
                )
                with self.assertRaisesRegex(ValueError, key):
                    other.learner.load_models(path)

            metadata = Path(path) / "checkpoint_metadata.json"
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            for key in ("message_encoder", "message_decoder"):
                incomplete = saved.copy()
                del incomplete[key]
                metadata.write_text(json.dumps(incomplete), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, key):
                    resumed.learner.load_models(path)

    def test_magic_rejects_unknown_mode_without_launcher(self) -> None:
        """Check the controller's validation for direct registry construction.

        Returns:
            None. Invalid modes and gradient intervals identify the configuration key.
        """
        for key, value in (
            ("graph_reuse_mode", "unknown"),
            ("communication_graph_mode", "unknown"),
            ("second_scheduler_input", "unknown"),
            ("message_encoder", "False"),
            ("message_decoder", 1),
            ("detach_gap", -1),
            ("detach_gap", False),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(AssertionError, key):
                make_case("magic", **{key: value})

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

    def test_qtran_pairs_hidden_states_with_their_own_actions(self) -> None:
        """Compare every mixer history with its controller at the matching time.

        Returns:
            None. Executed and greedy actions use current histories. Bootstrap
            actions use the next histories from the delayed controller.
        """
        for mac, agent in (("basic_mac", "rnn"), ("non_shared_mac", "rnn_ns")):
            with self.subTest(mac=mac):
                case = make_case("qtran", mac=mac, agent=agent, obs_agent_id=False)
                collect_actions(case)
                batch, learner = case.batch, case.learner
                histories = []
                with torch.no_grad():
                    # Make the two controllers distinguishable on identical inputs.
                    for parameter in learner.target_mac.parameters():
                        parameter.add_(0.1)
                    for controller in (case.mac, learner.target_mac):
                        controller.init_hidden(batch.batch_size)
                        history = torch.empty(
                            batch.batch_size,
                            batch.max_seq_length,
                            case.args.n_agents,
                            case.args.hidden_dim,
                        )
                        for t in range(batch.max_seq_length):
                            controller.forward(batch, t=t)
                            history[:, t].copy_(controller.hidden_states.reshape_as(history[:, t]))
                        histories.append(history)

                with patch.object(
                    learner.mixer, "forward", wraps=learner.mixer.forward
                ) as live, patch.object(
                    learner.target_mixer, "forward", wraps=learner.target_mixer.forward
                ) as delayed:
                    train_case(case)
                self.assertEqual(live.call_count, 2)
                for call in live.call_args_list:
                    torch.testing.assert_close(call.args[1], histories[0][:, :-1])
                    self.assertTrue(call.args[1].requires_grad)
                delayed.assert_called_once()
                target = delayed.call_args.kwargs["hidden_states"]
                torch.testing.assert_close(target, histories[1][:, 1:])
                self.assertFalse(target.requires_grad)

    def test_qtran_logs_masked_targets_and_values(self) -> None:
        """Check scalar values and event counts on a padded batch.

        Returns:
            None. Every series receives one value for the single learner update.
        """
        case = make_case("qtran")
        batch = case.batch
        batch["filled"][:, 2:] = 0
        batch["terminated"][:, 0] = 1
        batch["reward"][:, 0] = 7
        collect_actions(case)
        with torch.no_grad():
            case.mac.init_hidden(batch.batch_size)
            first = case.mac.forward(batch, t=0)
            expected_individual = first.gather(-1, batch["actions"][:, 0]).mean().item()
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
        logger = case.learner.logger
        with patch.object(logger, "log_stat", wraps=logger.log_stat) as log:
            train_case(case)
        stats = logger.stats
        # The fixture dictionary alone would hide repeated writes to one key.
        self.assertCountEqual([event.args[0] for event in log.call_args_list], list(stats))
        self.assertAlmostEqual(stats["agent_indiv_qs"], expected_individual, places=6)
        self.assertAlmostEqual(stats["td_targets"], 7.0)
        for key, tensor in zip(("td_chosen_qs", "v_mean"), recorded[0]):
            expected = tensor.reshape(batch.batch_size, -1)[:, 0].mean().item()
            self.assertAlmostEqual(stats[key], expected, places=6)
