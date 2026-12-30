from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple
from unittest import mock

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from tests.helpers.component_helpers import (
    AlgorithmCase,
    collect_actions,
    make_case,
    seed_everything,
)
from tests.helpers.warning_checks import expect_warning
from tests.images.test_image_observations import image_rollout


@contextmanager
def traced_graphs(critic: nn.Module) -> Iterator[List[Tensor]]:
    """Observe graphs returned by the real critic without replacing its computation.

    Args:
        critic (nn.Module): CommFormer critic owned by the current CPU fixture.

    Yields:
        List[Tensor]: Detached (agents, agents) graphs, in forward-call order.
            The hook is removed on normal exit and assertion failures.
    """
    graphs: List[Tensor] = []

    def capture(
        module: nn.Module,
        inputs: Tuple[Any, ...],
        output: Tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> None:
        """Record the graph while leaving critic outputs and gradients unchanged.

        Args:
            module (nn.Module): Hook owner; the observed critic.
            inputs (Tuple[Any, ...]): Original episode batch and optional timestep.
            output (Tuple[Tensor, Tensor, Tensor, Tensor]): Values, encoded observations,
                graph, and relation embeddings produced by the real forward call.

        Returns:
            None: Append an independent graph copy without replacing the output.
        """
        graphs.append(output[2][0].detach().clone())

    handle = critic.register_forward_hook(capture)
    try:
        yield graphs
    finally:
        handle.remove()


class TestCommFormerGraphs(unittest.TestCase):
    """Check upstream graph choices separately from stochastic action selection.

    Fixtures use real CPU policies, critics, CNNs and optimizers with an in-memory
    logger. Rollout mode disables dropout to isolate graph and action randomness.
    """

    def make_graph_case(
        self,
        image: bool,
        decentralized: bool = True,
        freeze: bool = True,
        ppo_graph_mode: Optional[str] = None,
    ) -> AlgorithmCase:
        """Build real components with known, distinct top-one edges for two agents.

        Args:
            image (bool): Use raw RGB observations and real actor/critic CNNs.
            decentralized (bool): Select decentralized heads or autoregressive attention.
            freeze (bool): Enable deterministic training graphs after step 60.
            ppo_graph_mode: Override the shipped graph rule for scoring stored actions.
                Leave unset to exercise the YAML default.

        Returns:
            AlgorithmCase: An owned two-episode CPU fixture in rollout mode. Warmup
            covers the first two training batches. The environment budget is 100 steps.
            Edge scores are close enough for stochastic graph sampling to explore.
        """
        seed_everything(61)
        options = dict(
            batch_size_run=2,
            episode_limit=2,
            ppo_epochs=5,
            use_decentralized_actor=decentralized,
            communication_graph_warmup_rollouts=2,
            freeze_communication_graph=freeze,
            communication_graph_freeze_fraction=0.6,
            t_max=100,
            value_normalization="none",
        )
        if ppo_graph_mode is not None:
            options["ppo_graph_mode"] = ppo_graph_mode
        if image:
            case = AlgorithmCase(*image_rollout("commformer", **options))
        else:
            case = make_case("commformer", **options)
        with torch.no_grad():
            case.learner.critic.edges.copy_(torch.tensor([[1.1, 1.0], [1.0, 1.1]]))
        case.batch["avail_actions"][..., -1] = 0
        case.learner.prep_rollout()
        return case

    def test_attention_reuses_self_loops_without_checkpoint_entries(self) -> None:
        """Check self-loop ownership across repeated policy and value calls.

        Returns:
            None. Both networks carry their own integer identity buffers and
            can strictly reload weights without any saved self-loop tensor.
        """
        case = self.make_graph_case(image=False)
        expected = torch.eye(case.args.n_agents, dtype=torch.long).unsqueeze(-1)
        for network in (case.mac.agent, case.learner.critic):
            state = network.state_dict()
            loops = {
                name: value
                for name, value in network.named_buffers()
                if name.endswith(".self_loop")
            }
            self.assertTrue(loops)
            for name, value in loops.items():
                self.assertNotIn(name, state)
                torch.testing.assert_close(value, expected)
            network.load_state_dict(state, strict=True)
        with mock.patch.object(torch, "eye", wraps=torch.eye) as eye:
            collect_actions(case)
            case.learner.train(case.batch, 10, 0)
        eye.assert_not_called()

    def test_released_warmup_counts_trained_rollouts_across_resume(self) -> None:
        """Trace the released inclusive warmup through real PPO and a checkpoint.

        Returns:
            None. The first 11 batches use dense scores, including all minibatches
            of their edge epochs. Batch 12 samples top-k even after a restore.
            Environment steps, episode count and evaluation calls advance independently.
        """
        seed_everything(37)
        options = dict(batch_size_run=2, ppo_epochs=5, ppo_num_minibatches=2, t_max=10000)
        case = make_case("commformer", **options)
        self.assertEqual(case.learner.optimizer.param_groups[0]["lr"], 5e-4)
        self.assertEqual(case.learner.edge_optimizer.param_groups[0]["lr"], 1e-4)
        for index in range(12):
            with self.subTest(rollout_index=index):
                if index == 10:
                    with tempfile.TemporaryDirectory() as path:
                        case.learner.save_models(path)
                        case = make_case("commformer", **options)
                        case.learner.load_models(path)
                learner = case.learner
                learner.prep_rollout()
                collect_actions(case)
                with torch.no_grad(), traced_graphs(learner.critic) as exact:
                    case.mac.select_actions(case.batch, 0, 0, test_mode=True)
                    case.mac.get_values(case.batch, 0)
                    for graph in exact:
                        torch.testing.assert_close(graph.sum(-1), torch.ones(2))
                self.assertEqual(len(exact), 2)
                self.assertEqual(learner.completed_rollouts, index)
                edges = learner.critic.edges
                before = edges.detach().clone()
                with traced_graphs(learner.critic) as graphs:
                    learner.train(case.batch, t_env=100 + index * 73, episode_num=index * 2)
                self.assertEqual(learner.completed_rollouts, index + 1)
                self.assertEqual(len(graphs), 10)
                self.assertTrue(torch.isfinite(edges).all())
                self.assertFalse(torch.equal(before, edges))
                for graph in graphs:
                    if index <= 10:
                        self.assertTrue((graph > 0).all())
                    else:
                        self.assertTrue(((graph == 0) | (graph == 1)).all())
                        torch.testing.assert_close(graph.sum(-1), torch.ones(2))
                if index <= 10:
                    # Epoch five updates edges after each minibatch. All earlier
                    # forwards must see the same scores, including its first minibatch.
                    for graph in graphs[:9]:
                        torch.testing.assert_close(graph, before)

    def test_sparsity_controls_training_rollout_and_bootstrap(self) -> None:
        """Check floor rounding, the single-edge minimum and the full graph.

        Returns:
            None. Raw row budgets precede attention's additional self-loops.
            An explicit zero warmup samples a graph even on the first training batch.
        """
        seed_everything(17)
        for sparsity, k in ((0.01, 1), (0.4, 2), (0.79, 3), (1.0, 5)):
            with self.subTest(sparsity=sparsity):
                case = make_case(
                    "commformer",
                    n_agents=5,
                    communication_graph_sparsity=sparsity,
                    communication_graph_warmup_rollouts=0,
                )
                critic = case.learner.critic
                with torch.no_grad():
                    critic.edges.copy_(torch.arange(5.0).expand(5, 5))
                    expected = (critic.edges >= 5 - k).float()
                    rng = torch.get_rng_state()
                    with traced_graphs(critic) as graphs:
                        case.mac.select_actions(case.batch, 0, 0, test_mode=True)
                        case.mac.get_values(case.batch, 0)
                        self.assertEqual(len(graphs), 2)
                        for graph in graphs:
                            torch.testing.assert_close(graph, expected, rtol=0, atol=0)
                        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                        case.mac.evaluate_actions(case.batch, 0, steps=0, total_step=100)
                        self.assertFalse(torch.equal(rng, torch.get_rng_state()))
                        torch.testing.assert_close(graphs[-1].sum(-1), torch.full((5,), float(k)))
                with self.assertRaisesRegex(ValueError, "topk"):
                    critic.edge_return(topk=6)

    def test_decoder_uses_only_encoded_observations(self) -> None:
        """Hold the graph representation fixed while poisoning the local observation.

        Returns:
            None. The logits depend on shifted actions and encoded features only.
            Both residual projections have the reference gains and zero biases.
        """
        for decentralized in (True, False):
            case = self.make_graph_case(False, decentralized)
            agent = case.mac.agent
            batch = case.batch
            _, features, graph, embeddings = agent.critic(batch, 0, deterministic=True)
            args = (batch["actions"][:, 0], batch["avail_actions"][:, 0], graph, embeddings)
            obs = batch["obs"][:, 0]
            logs, entropy = agent(features, obs, *args)
            poisoned = torch.full_like(obs, float("nan"))
            actual = agent(features, poisoned, *args)
            torch.testing.assert_close(actual, (logs, entropy), rtol=0, atol=0)
            gradient = torch.autograd.grad(logs.sum(), features)[0]
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
            for block in agent.decoder.blocks:
                for layer, gain in ((block.mlp[0], 2.0**0.5), (block.mlp[2], 0.01)):
                    weight = layer.weight.detach() / gain
                    torch.testing.assert_close(weight @ weight.t(), torch.eye(weight.size(0)))
                    torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))

    def test_policy_gradient_reaches_the_single_image_encoder(self) -> None:
        """Isolate the policy loss from value regression for both graph modes.

        Returns:
            None. The policy and value paths reuse one CNN call and the policy
            alone can train its weights, even when two graph passes are required.
        """
        for mode in ("original", "rollout_consistent"):
            with self.subTest(mode=mode):
                case = self.make_graph_case(True, ppo_graph_mode=mode)
                collect_actions(case)
                case.learner.prep_training()
                cnn = case.learner.critic.cnn
                with mock.patch.object(cnn, "forward", wraps=cnn.forward) as encode:
                    _, logs, _ = case.mac.evaluate_actions(
                        case.batch, 0, steps=30, total_step=100, rollout_index=2
                    )
                encode.assert_called_once()
                gradients = torch.autograd.grad(-logs.mean(), tuple(cnn.parameters()))
                self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))
                self.assertTrue(any(torch.count_nonzero(grad) for grad in gradients))
                self.assertFalse(any(k.startswith("cnn.") for k in case.mac.agent.state_dict()))

    def test_binary_lookup_and_attention_have_distinct_gradients(self) -> None:
        """Keep relation-table learning separate from the graph mask gradient.

        Returns:
            None. The table lookup cannot differentiate through its indices.
            The actual attention computation still updates the score matrix.
        """
        case = self.make_graph_case(False)
        critic = case.learner.critic
        values, _, graph, embeddings = critic(
            case.batch, 0, steps=21, total_step=100, rollout_index=2
        )
        table = critic.edges_embed.weight
        expected = table[graph.long()].expand_as(embeddings)
        torch.testing.assert_close(embeddings, expected, rtol=0, atol=0)
        scores_grad, table_grad = torch.autograd.grad(
            embeddings.sum(), (critic.edges, table), allow_unused=True, retain_graph=True
        )
        self.assertIsNone(scores_grad)
        self.assertTrue((table_grad > 0).all())
        gradient = torch.autograd.grad(values.square().mean(), critic.edges)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_edge_clipping_and_gradient_statistics(self) -> None:
        """Supply known gradients to the two real optimizers in both PPO graph modes.

        Returns:
            None. Adam receives raw edge gradients by default. Opting in clips
            them independently of the model, subject to the global switch.
            Each logged norm uses its own minibatches and the pre-clipping scale.
        """
        def fixed_gradient(norms: Iterator[float], gradient: Tensor) -> Tensor:
            """Set a single coordinate so the group's norm is easy to verify.

            Args:
                norms: Magnitudes in minibatch order.
                gradient: Incoming gradient for the table or score matrix.

            Returns:
                A gradient of the same shape with the next requested norm.
            """
            result = torch.zeros_like(gradient)
            result[0, 0] = next(norms)
            return result

        for mode, enabled, clip_edges in product(
            ("original", "rollout_consistent"),
            (True, False),
            (False, True),
        ):
            with self.subTest(mode=mode, enabled=enabled, clip_edges=clip_edges):
                seed_everything(61)
                case = make_case(
                    "commformer",
                    ppo_graph_mode=mode,
                    ppo_epochs=5,
                    ppo_num_minibatches=2,
                    use_grad_norm_clip=enabled,
                    clip_edge_gradients=clip_edges,
                )
                learner = case.learner
                learner.prep_rollout()
                collect_actions(case)
                edges = learner.critic.edges
                table = learner.critic.edges_embed.weight
                # The first eight minibatches update the model. The two in
                # epoch five update the edges, with norms above and below 10.
                model_norms = iter([15.0] * 8 + [30.0, 30.0])
                edge_norms = iter([50.0] * 8 + [20.0, 4.0])

                # Keep the actual forward and optimizer paths. Only the table
                # contributes to the controlled model norm.
                handles = [
                    p.register_hook(torch.zeros_like)
                    for p in learner.actor_critic_params
                    if p is not table
                ]
                handles.append(table.register_hook(partial(fixed_gradient, model_norms)))
                handles.append(edges.register_hook(partial(fixed_gradient, edge_norms)))
                try:
                    learner.train(case.batch, t_env=21, episode_num=0)
                finally:
                    for handle in handles:
                        handle.remove()

                stats = learner.logger.stats
                self.assertAlmostEqual(stats["grad_norm"], 18.0)
                self.assertAlmostEqual(stats["model_grad_norm"], 15.0)
                self.assertAlmostEqual(stats["edge_grad_norm"], 12.0)
                # The Adam first moment records what each optimizer received,
                # even if rescaling leaves the first parameter change unchanged.
                model_moment = learner.optimizer.state[table]["exp_avg"][0, 0].item()
                edge_moment = learner.edge_optimizer.state[edges]["exp_avg"][0, 0].item()
                model_input = 10.0 if enabled else 15.0
                first_edge = 10.0 if enabled and clip_edges else 20.0
                self.assertAlmostEqual(model_moment, model_input * (1 - 0.9**8), places=5)
                self.assertAlmostEqual(edge_moment, 0.1 * (0.9 * first_edge + 4.0), places=5)

    def test_policy_gae_and_critic_targets_are_independent_in_real_ppo_epochs(self) -> None:
        """Check all objective pairs on one terminal and one truncated trajectory.

        Returns:
            None. Every model and graph step receives the expected standardized
            advantages and per-agent targets, with no contribution from padding.
        """
        # Rows are (time, episode, agent). Both episodes have rewards 1 and 5,
        # values (1, 3) then (2, 6), and first TD errors (1, 1). The second
        # episode bootstraps (4, 8). With gamma * lambda = 1/4 the traces are:
        traces = torch.tensor([[[1.75, 0.75], [2.25, 1.75]], [[3.0, -1.0], [5.0, 3.0]]])
        gae = torch.tensor([[[2.75, 3.75], [3.25, 4.75]], [[5.0, 5.0], [7.0, 9.0]]])
        # The delayed critic predicts 10 for both agents, independent of stored
        # behavior values. Only the true terminal drops the discounted 5.
        td = torch.tensor([[[6.0, 6.0], [6.0, 6.0]], [[5.0, 5.0], [10.0, 10.0]]])
        for policy, critic, allocation in product(
            ("per_agent", "joint"),
            ("gae", "td_target"),
            ("shared", "separate"),
        ):
            with self.subTest(policy=policy, critic=critic, allocation=allocation):
                seed_everything(26)
                case = make_case(
                    "commformer",
                    gamma=0.5,
                    gae_lambda=0.5,
                    value_normalization="none",
                    advantage_mode=policy,
                    critic_target_mode=critic,
                    bilevel_rollout_mode=allocation,
                )
                collect_actions(case)
                learner, batch = case.learner, case.batch
                batch["terminated"].zero_()
                batch["terminated"][0, 1] = 1
                batch["filled"][:, 3:] = 0
                batch["reward"].fill_(float("nan"))
                batch["reward"][:, :2, 0] = torch.tensor([1.0, 5.0])
                batch["values"].fill_(float("nan"))
                batch["values"][:, :2, :, 0] = torch.tensor([[1.0, 3.0], [2.0, 6.0]])
                batch["values"][1, 2, :, 0] = torch.tensor([4.0, 8.0])
                batch["obs"][0, 2:] = float("nan")
                batch["obs"][1, 3:] = float("nan")
                if critic == "td_target":
                    head = learner.target_critic.encoder.head[-1]
                    head.weight.zero_()
                    head.bias.fill_(10.0)
                else:
                    self.assertIsNone(learner.target_critic)
                    self.assertIsNone(learner.target_value_normalizer)

                with mock.patch.object(torch, "randperm", return_value=torch.arange(2)):
                    update = mock.patch.object(learner, "ppo_update", wraps=learner.ppo_update)
                    with update as calls:
                        learner.train(batch, t_env=4, episode_num=0)
                self.assertEqual(calls.call_count, 5)
                for epoch, call in enumerate(calls.call_args_list, start=1):
                    rows = call.args[0]
                    episodes = [0, 1] if allocation == "shared" else [int(epoch != 5)]
                    weights = traces[:, episodes]
                    if policy == "joint":
                        weights = weights.mean(dim=-1, keepdim=True).expand_as(weights)
                    weights = (weights - weights.mean()) / (weights.std(unbiased=False) + 1e-5)
                    targets = (gae if critic == "gae" else td)[:, episodes]
                    torch.testing.assert_close(
                        rows["advantages"][:, 0, :, 0],
                        weights.reshape(-1, 2),
                    )
                    torch.testing.assert_close(rows["returns"][:, 0, :, 0], targets.reshape(-1, 2))
                self.assertTrue(all(torch.isfinite(p).all() for p in learner.critic.parameters()))

    def test_delayed_image_critic_uses_exact_successors_and_one_soft_update(self) -> None:
        """Compare microbatched target inference with direct next-frame predictions.

        Returns:
            None. Neither sparse graph sampling nor PPO shuffles change the
            bootstrap. All delayed parameters interpolate exactly once per batch
            and stay outside both optimizers and the backward graph.
        """
        seed_everything(54)
        case = AlgorithmCase(
            *image_rollout(
                "commformer",
                critic_target_mode="td_target",
                advantage_mode="joint",
                bilevel_rollout_mode="separate",
                communication_graph_warmup_rollouts=0,
                value_normalization="none",
                cnn_microbatch_size=1,
                ppo_epochs=5,
                ppo_num_minibatches=2,
                target_update_interval_or_tau=0.25,
            )
        )
        learner, batch = case.learner, case.batch
        target = learner.target_critic
        self.assertFalse(target.training)
        self.assertTrue(all(not p.requires_grad for p in target.parameters()))
        before = {name: p.clone() for name, p in target.named_parameters()}
        for name, live in learner.critic.named_parameters():
            torch.testing.assert_close(before[name], live)
        batch["terminated"][1].zero_()
        collect_actions(case)
        replay = learner.compute_returns(batch)
        expected = batch["reward"][:, :-1].unsqueeze(2).expand_as(replay).clone()
        expected[:, 0] += learner.gamma * target(batch, t=1, deterministic=True)[0]
        expected[1, 1] += learner.gamma * target(batch, t=2, deterministic=True)[0][1]
        rng = torch.get_rng_state()
        indexed = target.cnn._encode_indexed
        with mock.patch.object(target.cnn, "_encode_indexed", wraps=indexed) as encode:
            actual = learner._critic_targets(batch, replay)
        self.assertEqual(encode.call_count, 6)
        for call in encode.call_args_list:
            self.assertIs(call.args[0], batch["obs"])
            self.assertEqual(len(call.args[1]), 1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        self.assertFalse(actual.requires_grad)

        learner.train(batch, t_env=4, episode_num=0)
        self.assertEqual(learner.completed_rollouts, 1)
        online = dict(learner.critic.named_parameters())
        self.assertFalse(torch.equal(before["edges"], online["edges"]))
        for name, delayed in target.named_parameters():
            self.assertIsNone(delayed.grad)
            self.assertNotIn(delayed, learner.optimizer.state)
            self.assertNotIn(delayed, learner.edge_optimizer.state)
            torch.testing.assert_close(delayed, 0.75 * before[name] + 0.25 * online[name])

    def test_target_interpolation_respects_value_units(self) -> None:
        """Change only the scalar heads and the units of the online predictions.

        Returns:
            None. A quarter update mixes predictions in reward units even when
            the two heads use different means and standard deviations.
        """
        for mode in ("valuenorm", "popart"):
            with self.subTest(normalization=mode):
                learner = make_case(
                    "commformer",
                    critic_target_mode="td_target",
                    target_update_interval_or_tau=0.25,
                    value_normalization=mode,
                ).learner
                old = learner.target_value_normalizer
                new = learner.value_normalizer
                delayed = learner.target_critic.encoder.head[-1]
                live = learner.critic.encoder.head[-1]
                with torch.no_grad():
                    # The target snapshot has mean 0 and std 0.1. The online
                    # snapshot has mean 5 and std 2. Compare decoded affine maps.
                    new(torch.tensor([[3.0], [7.0]]), train=True)
                    delayed.weight.fill_(2.0)
                    delayed.bias.fill_(1.0)
                    live.weight.fill_(0.25)
                    live.bias.fill_(-0.5)
                    features = torch.randn(4, live.in_features)
                    expected = 0.75 * old.denormalize(delayed(features))
                    expected += 0.25 * new.denormalize(live(features))
                    learner.completed_rollouts = 1
                    learner._update_target_critic()
                    torch.testing.assert_close(old.denormalize(delayed(features)), expected)
                    torch.testing.assert_close(old.state_dict(), new.state_dict())

    def test_target_checkpoint_keeps_delayed_scale_and_hard_copy_clock(self) -> None:
        """Resume halfway through a two-batch hard target interval.

        Returns:
            None. Empty batches leave lagged values untouched. The restored next
            update agrees with uninterrupted training and copies the critic,
            including graph scores and the normalization snapshot.
        """
        for mode in ("valuenorm", "popart"):
            with self.subTest(normalization=mode), tempfile.TemporaryDirectory() as path:
                seed_everything(81)
                options = dict(
                    target_update_interval_or_tau=2,
                    advantage_mode="joint",
                    critic_target_mode="td_target",
                    value_normalization=mode,
                    ppo_num_minibatches=2,
                    bilevel_rollout_mode="separate",
                )
                case = make_case("commformer", **options)
                learner = case.learner
                collect_actions(case)
                initial = {k: v.clone() for k, v in learner.target_critic.state_dict().items()}
                learner.train(case.batch, t_env=8, episode_num=0)
                torch.testing.assert_close(learner.target_critic.state_dict(), initial)
                self.assertEqual(learner.target_value_normalizer.debiasing_term.item(), 0)
                self.assertGreater(learner.value_normalizer.debiasing_term.item(), 0)
                # Save after a real copy and another online update. The saved
                # target scale now differs from both its initial and online values.
                for step in (2, 3):
                    collect_actions(case)
                    learner.train(case.batch, t_env=8 * step, episode_num=2 * (step - 1))
                old = learner.target_value_normalizer
                self.assertGreater(old.debiasing_term.item(), 0)
                self.assertLess(
                    old.debiasing_term.item(),
                    learner.value_normalizer.debiasing_term.item(),
                )
                learner.save_models(path)
                restored = make_case("commformer", **options)
                resumed = restored.learner
                resumed.load_models(path)
                restored.batch["filled"].zero_()
                resumed.train(restored.batch, t_env=24, episode_num=6)
                self.assertEqual(resumed.completed_rollouts, 3)
                torch.testing.assert_close(
                    resumed.target_critic.state_dict(),
                    learner.target_critic.state_dict(),
                )
                torch.testing.assert_close(
                    resumed.target_value_normalizer.state_dict(),
                    old.state_dict(),
                )
                collect_actions(case)
                for unit in (learner, resumed):
                    seed_everything(82)
                    unit.train(case.batch, t_env=32, episode_num=6)
                    self.assertEqual(unit.completed_rollouts, 4)
                    torch.testing.assert_close(
                        unit.target_critic.state_dict(),
                        unit.critic.state_dict(),
                    )
                    torch.testing.assert_close(
                        unit.target_value_normalizer.state_dict(),
                        unit.value_normalizer.state_dict(),
                    )
                torch.testing.assert_close(
                    learner.mac.agent.state_dict(),
                    resumed.mac.agent.state_dict(),
                )

    def test_training_rejects_missing_or_inconsistent_delayed_critic(self) -> None:
        """Ensure training cannot silently lose or invent target history.

        Returns:
            None. GAE checkpoints need no targets. TD resumes require matching
            state and clocks. Standalone evaluation only needs the online policy.
        """
        with tempfile.TemporaryDirectory() as path:
            gae = make_case("commformer").learner
            td = make_case("commformer", critic_target_mode="td_target").learner
            targets = Path(path) / "targets.th"
            gae.save_models(path)
            self.assertFalse(targets.exists())
            with self.assertRaisesRegex(ValueError, "critic_target_mode"):
                td.load_models(path)
            td.save_models(path)
            with self.assertRaisesRegex(ValueError, "critic_target_mode"):
                gae.load_models(path)
            state = torch.load(str(targets), map_location="cpu")
            state["counters"]["completed_rollouts"] += 1
            torch.save(state, str(targets))
            with self.assertRaisesRegex(ValueError, "completed_rollouts"):
                td.load_models(path)
            targets.unlink()
            with self.assertRaises(FileNotFoundError):
                td.load_models(path)
            evaluation = make_case("commformer", evaluate=True).learner
            evaluation.load_models(path)
            torch.testing.assert_close(evaluation.critic.state_dict(), td.critic.state_dict())

    def test_episode_split_stays_fixed_for_all_epochs_and_redraws_next_batch(self) -> None:
        """Trace real PPO minibatches back to complete episodes in two training calls.

        Returns:
            None. Four of 16 episodes train edges. Both edge epochs see the same
            episodes, the model sees the other 12 and a fresh draw changes membership.
        """
        seed_everything(43)
        case = make_case(
            "commformer",
            batch_size=16,
            ppo_epochs=10,
            bilevel_rollout_mode="separate",
        )
        learner = case.learner
        # State labels make the episode identity visible after time-major flattening.
        case.batch["state"][:, :, 0] = torch.arange(16).unsqueeze(1)
        case.batch["terminated"][0].zero_()
        case.batch["terminated"][0, 1] = 1
        case.batch["filled"][0, 3:] = 0
        order = torch.arange(16)
        for index, permutation in enumerate((order, order.flip(0))):
            collect_actions(case)
            with mock.patch.object(torch, "randperm", return_value=permutation) as draw:
                with mock.patch.object(learner, "ppo_update", wraps=learner.ppo_update) as update:
                    learner.train(case.batch, t_env=60 + index * 60, episode_num=index * 16)
            draw.assert_called_once()
            self.assertEqual(learner.completed_rollouts, index + 1)
            self.assertEqual(update.call_count, 10)
            for epoch, call in enumerate(update.call_args_list, start=1):
                group = permutation[:4] if epoch in (5, 10) else permutation[4:]
                actual = call.args[0]["state"][:, 0, 0].tolist()
                # Episode zero terminates early. Keep every other decision and
                # exclude each final bootstrap observation.
                expected = [i for i in group.tolist() for _ in range(2 if i == 0 else 4)]
                self.assertCountEqual(actual, expected)

    def test_separate_rollouts_isolate_advantages_and_value_statistics(self) -> None:
        """Give graph episodes very different returns from model episodes.

        Returns:
            None. Each population standardizes its own advantages. Neither padding
            nor graph returns affect ValueNorm or PopArt. Both groups retain their
            clipping references in the units of the shared value head.
        """
        for mode in ("none", "valuenorm", "popart"):
            with self.subTest(normalization=mode):
                seed_everything(18)
                case = make_case(
                    "commformer",
                    batch_size=5,
                    gamma=0.0,
                    value_normalization=mode,
                    bilevel_rollout_mode="separate",
                )
                learner, batch = case.learner, case.batch
                collect_actions(case)
                # With gamma zero, valid rewards are exactly the return targets.
                # The last episode contains only a bootstrap and cannot be assigned.
                batch["filled"][-1, 1:] = 0
                batch["reward"][:, :, 0] = torch.arange(5)
                batch["reward"][0] += 100
                batch["reward"][-1].fill_(1000)
                batch["values"].fill_(0.5)
                normalizer = learner.value_normalizer
                old_value = batch["values"][0, 0, 0].clone()
                if normalizer is not None:
                    old_value = normalizer.denormalize(old_value.reshape(1, 1))
                with mock.patch.object(torch, "randperm", return_value=torch.arange(4)) as draw:
                    update = mock.patch.object(learner, "ppo_update", wraps=learner.ppo_update)
                    with update as calls:
                        learner.train(batch, t_env=16, episode_num=0)
                draw.assert_called_once_with(4, device="cpu")
                self.assertEqual(calls.call_count, 5)
                for epoch, call in enumerate(calls.call_args_list, start=1):
                    rows = call.args[0]
                    advantages = rows["advantages"]
                    self.assertAlmostEqual(advantages.mean().item(), 0, delta=1e-5)
                    self.assertAlmostEqual(advantages.std(unbiased=False).item(), 1, delta=1e-4)
                    target = 101.5 if epoch == 5 else 1.5
                    self.assertAlmostEqual(rows["returns"].mean().item(), target, places=5)
                    anchors = rows["values"]
                    if mode == "popart":
                        anchors = normalizer.denormalize(anchors)
                        torch.testing.assert_close(anchors, old_value.expand_as(anchors))
                    else:
                        torch.testing.assert_close(anchors, torch.full_like(anchors, 0.5))
                self.assertTrue(batch["values"].eq(0.5).all())
                if normalizer is not None:
                    updates = 1 if mode == "popart" else 4
                    self.assertAlmostEqual(normalizer.running_mean_var()[0].item(), 1.5, places=5)
                    self.assertAlmostEqual(
                        normalizer.debiasing_term.item(),
                        1 - normalizer.beta**updates,
                        delta=1e-9,
                    )

    def test_shuffled_image_minibatches_keep_episode_groups_for_both_graph_modes(self) -> None:
        """Track episode identity through pixel gathering and PPO minibatch shuffles.

        Returns:
            None. Both graph scoring options keep two complete episodes for the
            edge step and two for all model steps. Only model steps fit ValueNorm.
        """
        for mode in ("original", "rollout_consistent"):
            with self.subTest(ppo_graph_mode=mode):
                seed_everything(77)
                case = AlgorithmCase(
                    *image_rollout(
                        "commformer",
                        batch_size=4,
                        batch_size_run=4,
                        ppo_epochs=5,
                        ppo_num_minibatches=2,
                        ppo_graph_mode=mode,
                        communication_graph_warmup_rollouts=0,
                        bilevel_rollout_mode="separate",
                        graph_training_fraction=0.5,
                        value_normalization="valuenorm",
                    )
                )
                # Mark one pixel in each frame so that random shuffling cannot
                # hide missing decisions or assignment to the wrong optimizer.
                for field in ("state", "obs"):
                    case.batch[field][:, :, 0, 0, 0, 0] = torch.arange(4).view(4, 1)
                collect_actions(case)
                learner = case.learner
                before = learner.critic.edges.detach().clone()
                with mock.patch.object(learner, "ppo_update", wraps=learner.ppo_update) as update:
                    learner.train(case.batch, t_env=8, episode_num=0)
                self.assertEqual(update.call_count, 10)
                groups = []
                for start in range(0, 10, 2):
                    labels = [
                        label
                        for call in update.call_args_list[start : start + 2]
                        for label in call.args[0]["obs"][:, 0, 0, 0, 0, 0].tolist()
                    ]
                    self.assertEqual(len(labels), 4)
                    groups.append(sorted(labels))
                self.assertEqual(groups[:4], [groups[0]] * 4)
                self.assertTrue(set(groups[0]).isdisjoint(groups[4]))
                self.assertCountEqual(groups[0] + groups[4], list(range(4)) * 2)
                self.assertTrue(torch.isfinite(learner.critic.edges).all())
                self.assertFalse(torch.equal(before, learner.critic.edges))
                normalizer = learner.value_normalizer
                self.assertAlmostEqual(
                    normalizer.debiasing_term.item(),
                    1 - normalizer.beta**8,
                    delta=1e-8,
                )

    def test_split_fraction_rounding_and_minimum_episode_count(self) -> None:
        """Keep both groups nonempty and reject an impossible split before any update.

        Returns:
            None. Fractions count usable episodes regardless of their length.
            An entirely empty batch still skips training and warmup.
        """
        for fraction, count in ((0.01, 1), (0.25, 2), (0.5, 3), (0.99, 5)):
            with self.subTest(fraction=fraction):
                case = make_case(
                    "commformer",
                    batch_size=6,
                    bilevel_rollout_mode="separate",
                    graph_training_fraction=fraction,
                )
                model, graph = case.learner._split_episode_masks(case.batch)
                self.assertEqual(graph[:, 0].sum().item(), count)
                self.assertTrue((model + graph).eq(1).all())
                self.assertTrue(graph.eq(graph[:, :1]).all())

        case = make_case("commformer", bilevel_rollout_mode="separate")
        case.batch["filled"][1:, 1:] = 0
        with self.assertRaisesRegex(ValueError, "at least two episodes"):
            case.learner.train(case.batch, t_env=10, episode_num=0)
        case.batch["filled"].zero_()
        case.learner.train(case.batch, t_env=20, episode_num=6)
        self.assertEqual(case.learner.completed_rollouts, 0)
        self.assertFalse(case.learner.optimizer.state)
        self.assertFalse(case.learner.edge_optimizer.state)

    def test_no_graph_epoch_uses_all_model_data_without_a_split(self) -> None:
        """Keep all decisions when the graph cannot receive an optimizer step.

        Returns:
            None. Full attention, disabled bilevel updates, short schedules and
            frozen graphs use all valid rows without an episode permutation.
        """
        for options in (
            dict(use_bilevel=False),
            dict(use_decentralized_actor=False),
            dict(ppo_epochs=4),
            dict(freeze_communication_graph=True),
        ):
            with self.subTest(options=options):
                warning = (
                    expect_warning(UserWarning, "5 ppo_epochs")
                    if "ppo_epochs" in options
                    else nullcontext()
                )
                with warning:
                    case = make_case("commformer", bilevel_rollout_mode="separate", **options)
                collect_actions(case)
                learner = case.learner
                with mock.patch.object(learner, "ppo_update", wraps=learner.ppo_update) as update:
                    with mock.patch.object(torch, "randperm", wraps=torch.randperm) as draw:
                        learner.train(case.batch, t_env=51, episode_num=0)
                draw.assert_not_called()
                self.assertEqual(update.call_count, case.args.ppo_epochs)
                self.assertTrue(all(c.args[0]["batch_size"] == 8 for c in update.call_args_list))
                self.assertFalse(learner.edge_optimizer.state)

    def test_empty_batch_does_not_consume_warmup(self) -> None:
        """Ignore batches consisting entirely of padding.

        Returns:
            None. Neither the graph schedule nor optimizer history advances.
        """
        case = make_case("commformer")
        case.batch["filled"].zero_()
        case.learner.train(case.batch, t_env=100, episode_num=16)
        self.assertEqual(case.learner.completed_rollouts, 0)
        self.assertFalse(case.learner.optimizer.state)
        self.assertFalse(case.learner.edge_optimizer.state)

    def test_freezing_takes_precedence_over_dense_warmup(self) -> None:
        """Test the overlapping windows of a short training run.

        Returns:
            None. Both PPO scoring and the edge optimizer honor the freeze point.
        """
        case = self.make_graph_case(False)
        critic = case.learner.critic
        collect_actions(case)
        initial = critic.edges.detach().clone()
        with traced_graphs(critic) as graphs:
            case.learner.train(case.batch, t_env=61, episode_num=0)
        self.assertEqual(len(graphs), case.args.ppo_epochs)
        for graph in graphs:
            torch.testing.assert_close(graph, torch.eye(2))
        torch.testing.assert_close(critic.edges, initial)
        self.assertFalse(case.learner.edge_optimizer.state)
        stats = case.learner.logger.stats
        self.assertNotIn("edge_grad_norm", stats)
        self.assertEqual(stats["model_grad_norm"], stats["grad_norm"])

    def test_checkpoint_rejects_changed_or_missing_graph_sparsity(self) -> None:
        """Require the saved graph setting before loading any model or optimizer tensors.

        Returns:
            None. Four agents retain one edge at 0.4 and four at 1.0. Both actor modes
            also reject an unverified fraction or a change that rounds to the same k.
        """
        for decentralized in (True, False):
            options = dict(n_agents=4, state_shape=12, use_decentralized_actor=decentralized)
            with self.subTest(decentralized=decentralized), tempfile.TemporaryDirectory() as path:
                source = make_case("commformer", **options, communication_graph_sparsity=0.4)
                source.learner.save_models(path)
                for fraction in (1.0, 0.45):
                    with self.subTest(fraction=fraction):
                        other = make_case(
                            "commformer",
                            **options,
                            communication_graph_sparsity=fraction,
                        )
                        with mock.patch.object(torch, "load", wraps=torch.load) as read:
                            with self.assertRaisesRegex(ValueError, "communication_graph_sparsity"):
                                other.learner.load_models(path)
                            read.assert_not_called()

                metadata = Path(path) / "checkpoint_metadata.json"
                data = json.loads(metadata.read_text(encoding="utf-8"))
                self.assertEqual(data.pop("communication_graph_sparsity"), 0.4)
                metadata.write_text(json.dumps(data), encoding="utf-8")
                with mock.patch.object(torch, "load", wraps=torch.load) as read:
                    with self.assertRaisesRegex(ValueError, "communication_graph_sparsity"):
                        source.learner.load_models(path)
                    read.assert_not_called()

    def test_checkpoint_allows_changes_to_graph_training_schedule(self) -> None:
        """Verify that scheduling changes preserve the restored rollout policy.

        Returns:
            None. Equivalent integer and floating-point fractions describe the same
            graph. Values, greedy actions and their log probabilities match exactly.
        """
        seed_everything(70)
        for saved, current in ((0.4, 0.4), (1, 1.0)):
            with self.subTest(saved=saved), tempfile.TemporaryDirectory() as path:
                source = make_case("commformer", communication_graph_sparsity=saved)
                collect_actions(source)
                source.learner.train(source.batch, t_env=10, episode_num=0)
                source.learner.save_models(path)
                restored = make_case(
                    "commformer",
                    communication_graph_sparsity=current,
                    communication_graph_warmup_rollouts=2,
                    freeze_communication_graph=True,
                    communication_graph_freeze_fraction=0.6,
                    ppo_graph_mode="rollout_consistent",
                )
                restored.learner.load_models(path)
                self.assertEqual(restored.learner.completed_rollouts, 1)
                with torch.no_grad():
                    expected = source.mac.forward(source.batch, 0, test_mode=True)
                    actual = restored.mac.forward(source.batch, 0, test_mode=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_checkpoint_requires_reliable_warmup_progress(self) -> None:
        """Require a real completed batch count for every CommFormer checkpoint.

        Returns:
            None. Evaluation and a disabled warmup can read complete checkpoints.
            Neither may turn a missing counter into a model with zero completed batches.
        """
        source = make_case("commformer")
        collect_actions(source)
        source.learner.train(source.batch, t_env=16, episode_num=0)
        with tempfile.TemporaryDirectory() as path:
            source.learner.save_models(path)
            graph_path = Path(path) / "edge_opt.th"
            state = torch.load(str(graph_path), map_location="cpu")
            self.assertEqual(state["completed_rollouts"], 1)
            restored = make_case("commformer")
            for value in (True, -1, 0.5, None):
                with self.subTest(counter=value):
                    state["completed_rollouts"] = value
                    torch.save(state, str(graph_path))
                    with self.assertRaisesRegex(ValueError, "completed_rollouts"):
                        restored.learner.load_models(path)
            state["completed_rollouts"] = 1
            missing = dict(state)
            del missing["completed_rollouts"]
            for changes in ({}, dict(evaluate=True), dict(communication_graph_warmup_rollouts=0)):
                with self.subTest(options=changes):
                    restored = make_case("commformer", **changes)
                    torch.save(state, str(graph_path))
                    restored.learner.load_models(path)
                    self.assertEqual(restored.learner.completed_rollouts, 1)
                    torch.testing.assert_close(
                        restored.learner.critic.edges, source.learner.critic.edges
                    )
                    self.assertTrue(restored.learner.edge_optimizer.state)
                    torch.save(missing, str(graph_path))
                    with self.assertRaisesRegex(ValueError, "completed_rollouts"):
                        restored.learner.load_models(path)
                    self.assertEqual(restored.learner.completed_rollouts, 1)

    def test_graph_checkpoint_always_identifies_the_critic_target_mode(self) -> None:
        """Reject ambiguous graph state even when both learners share online weights.

        Returns:
            None. A damaged TD checkpoint cannot silently resume as GAE. Evaluation
            can ignore a valid target choice but still requires a complete graph file.
        """
        with tempfile.TemporaryDirectory() as path:
            graph_path = Path(path) / "edge_opt.th"
            for mode in ("td_target", "gae"):
                with self.subTest(saved_mode=mode):
                    source = make_case("commformer", critic_target_mode=mode)
                    source.learner.save_models(path)
                    state = torch.load(str(graph_path), map_location="cpu")
                    self.assertEqual(state.get("critic_target_mode"), mode)
                    missing = dict(state)
                    del missing["critic_target_mode"]
                    for evaluate in (False, True):
                        restored = make_case("commformer", evaluate=evaluate)
                        for damaged in (missing, dict(state, critic_target_mode="unknown")):
                            torch.save(damaged, str(graph_path))
                            with mock.patch.object(restored.mac, "load_models") as install:
                                with self.assertRaisesRegex(ValueError, "critic_target_mode"):
                                    restored.learner.load_models(path)
                                install.assert_not_called()

    def test_checkpoint_preserves_adam_slots_and_rejects_obsolete_layers(self) -> None:
        """Restore current weights and Adam moments for vector and image policies.

        Returns:
            None. Current checkpoints resume training. Unexpected decoder layers
            must fail strict loading even if the directory has valid metadata.
        """
        for image in (False, True):
            with self.subTest(image=image), tempfile.TemporaryDirectory() as directory:
                case = self.make_graph_case(image)
                agent = case.mac.agent
                parameters = dict(agent.named_parameters())
                adam = case.learner.optimizer
                # Distinct gradients catch silent swaps even between same-shaped layers.
                for index, parameter in enumerate(case.learner.actor_critic_params, start=1):
                    parameter.grad = torch.full_like(parameter, index / 100)
                adam.step()
                case.learner.save_models(directory)
                restored = self.make_graph_case(image)
                restored.learner.load_models(directory)
                for name, new in restored.mac.agent.named_parameters():
                    old = parameters[name]
                    torch.testing.assert_close(new, old)
                    if name != "critic.edges":
                        torch.testing.assert_close(
                            restored.learner.optimizer.state[new], adam.state[old]
                        )
                collect_actions(restored)
                restored.learner.train(restored.batch, t_env=21, episode_num=0)
                self.assertTrue(all(torch.isfinite(p).all() for p in restored.mac.parameters()))

                weights = agent.state_dict()
                weights["decoder.obs_encoder.0.weight"] = torch.ones(agent.input_shape)
                torch.save(weights, Path(directory) / "agent.th")
                with self.assertRaisesRegex(RuntimeError, "decoder.obs_encoder"):
                    restored.learner.load_models(directory)

    def test_collection_and_bootstrap_use_exact_topk(self) -> None:
        """Keep rollout graphs exact across RNG seeds, action modes and schedule phases.

        Returns:
            None: Vector/image and both decoder modes use the known identity graph.
            Collection values equal deterministic bootstrap values with fixed weights;
            all selected actions remain available and their stored statistics finite.
        """
        for image in (False, True):
            for decentralized in (False, True):
                with self.subTest(image=image, decentralized=decentralized):
                    case = self.make_graph_case(image, decentralized)
                    expected = torch.eye(case.args.n_agents)
                    with traced_graphs(case.learner.critic) as graphs, torch.no_grad():
                        reference = case.mac.get_values(case.batch, t=0).reshape(
                            case.batch.batch_size,
                            case.args.n_agents,
                            1,
                        )
                        torch.testing.assert_close(graphs[-1], expected, rtol=0, atol=0)
                        for test_mode in (False, True):
                            for seed, step in enumerate((0, 20, 21, 60, 61, 100)):
                                torch.manual_seed(seed)
                                actions, extras = case.mac.select_actions(
                                    case.batch,
                                    t_ep=0,
                                    t_env=step,
                                    test_mode=test_mode,
                                )
                                torch.testing.assert_close(graphs[-1], expected, rtol=0, atol=0)
                                torch.testing.assert_close(
                                    extras["values"],
                                    reference,
                                    rtol=0,
                                    atol=0,
                                )
                                available = case.batch["avail_actions"][:, 0]
                                self.assertTrue(available.gather(-1, actions.long()).all())
                                self.assertTrue(torch.isfinite(extras["log_probs"]).all())
                                self.assertFalse(extras["log_probs"].requires_grad)
                                self.assertFalse(extras["values"].requires_grad)
                        case.mac.get_values(case.batch, t=case.batch.max_seq_length - 1)
                        torch.testing.assert_close(graphs[-1], expected, rtol=0, atol=0)

    def test_exact_graph_preserves_categorical_action_sampling(self) -> None:
        """Match an independent categorical draw without consuming graph-sampling RNG.

        Returns:
            None: Uniform real decoder logits give exact reference actions and logs
            in training collection. Evaluation selects the modal available action
            without advancing RNG. Vector/image and both decoder modes are covered.
        """
        for image in (False, True):
            for decentralized in (False, True):
                with self.subTest(image=image, decentralized=decentralized):
                    case = self.make_graph_case(image, decentralized)
                    with torch.no_grad():
                        for parameter in case.mac.agent.decoder.parameters():
                            parameter.zero_()
                    available = case.batch["avail_actions"][:, 0]
                    logits = torch.zeros_like(available, dtype=torch.float32)
                    logits[available == 0] = -1e10
                    for seed in (7, 11, 19, 23):
                        torch.manual_seed(seed)
                        expected = torch.stack(
                            [
                                Categorical(logits=logits[:, agent]).sample()
                                for agent in range(case.args.n_agents)
                            ],
                            dim=1,
                        ).unsqueeze(-1)
                        expected_rng = torch.get_rng_state()
                        torch.manual_seed(seed)
                        with torch.no_grad():
                            actions, extras = case.mac.select_actions(case.batch, 0, 10)
                        torch.testing.assert_close(actions, expected, rtol=0, atol=0)
                        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                        expected_logs = Categorical(logits=logits).log_prob(expected[..., 0])
                        torch.testing.assert_close(extras["log_probs"][..., 0], expected_logs)
                    rng = torch.get_rng_state()
                    with torch.no_grad():
                        actions, _ = case.mac.select_actions(case.batch, 0, 10, test_mode=True)
                    torch.testing.assert_close(actions[..., 0], logits.argmax(-1))
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_invalid_mode_fails_during_direct_construction(self) -> None:
        """Reject unknown graph rules even when the launcher is bypassed.

        Returns:
            None: The agent must identify the invalid setting before training.
        """
        with self.assertRaisesRegex(AssertionError, "ppo_graph_mode"):
            self.make_graph_case(False, ppo_graph_mode="unknown")

    def test_training_retains_dense_sampled_and_frozen_phases(self) -> None:
        """Preserve the critic's graph schedule and check the policy pass in both modes.

        Returns:
            None. Warmup spans two training batches. Freezing starts strictly after
            60 environment steps. Both graph modes preserve these independent clocks.
        """
        for image, mode in product((False, True), ("original", "rollout_consistent")):
            for freeze in (False, True):
                with self.subTest(image=image, mode=mode, freeze=freeze):
                    case = self.make_graph_case(image, freeze=freeze, ppo_graph_mode=mode)
                    expected = torch.eye(case.args.n_agents)
                    with traced_graphs(case.learner.critic) as graphs, torch.no_grad():
                        for index, step in enumerate((0, 20, 21, 60, 61, 100)):
                            frozen = freeze and step > 60
                            separate = mode == "rollout_consistent" and not frozen
                            sampled: List[Tensor] = []
                            for seed in range(8):
                                graphs.clear()
                                torch.manual_seed(seed)
                                rng = torch.get_rng_state()
                                values, logs, entropy = case.mac.evaluate_actions(
                                    case.batch,
                                    t=0,
                                    steps=step,
                                    total_step=case.args.t_max,
                                    rollout_index=index,
                                )
                                self.assertTrue(torch.isfinite(values).all())
                                self.assertTrue(torch.isfinite(logs).all())
                                self.assertTrue(torch.isfinite(entropy).all())
                                self.assertEqual(len(graphs), 2 if separate else 1)
                                if mode == "rollout_consistent":
                                    torch.testing.assert_close(graphs[0], expected, rtol=0, atol=0)
                                graph = graphs[-1]
                                if index < 2:
                                    torch.testing.assert_close(graph, case.learner.critic.edges)
                                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                                elif frozen:
                                    torch.testing.assert_close(graph, expected, rtol=0, atol=0)
                                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                                else:
                                    self.assertTrue(((graph == 0) | (graph == 1)).all())
                                    torch.testing.assert_close(graph.sum(-1), torch.ones(2))
                                    self.assertFalse(torch.equal(torch.get_rng_state(), rng))
                                    sampled.append(graph)
                            if sampled:
                                self.assertTrue(
                                    any(not torch.equal(sampled[0], graph) for graph in sampled)
                                )

    def test_default_shares_one_training_graph_for_policy_and_value(self) -> None:
        """Compare the default PPO outputs with one scheduled encoder and decoder pass.

        Returns:
            None: Replaying the same random draws in training mode must reproduce the
            values, log probabilities and entropy for both decoder architectures.
        """
        for decentralized, (index, step) in product((False, True), ((0, 10), (2, 30), (3, 90))):
            with self.subTest(decentralized=decentralized, step=step):
                case = self.make_graph_case(False, decentralized)
                self.assertEqual(case.args.ppo_graph_mode, "original")
                collect_actions(case)
                case.learner.prep_training()
                batch = case.batch
                # Replay graph sampling and dropout so the reference and the PPO call
                # differ only if they use different encoder or decoder inputs.
                rng = torch.get_rng_state()
                values, features, graph, embeddings = case.learner.critic(
                    batch, 0, steps=step, total_step=100, rollout_index=index
                )
                logs, entropy = case.mac.agent(
                    features,
                    batch["obs"][:, 0],
                    batch["actions"][:, 0],
                    batch["avail_actions"][:, 0],
                    graph,
                    embeddings,
                )
                torch.set_rng_state(rng)
                actual_values, actual_logs, actual_entropy = case.mac.evaluate_actions(
                    batch, 0, steps=step, total_step=100, rollout_index=index
                )
                torch.testing.assert_close(actual_values, values.reshape(-1, 1))
                torch.testing.assert_close(actual_logs, logs.reshape(-1, 1))
                torch.testing.assert_close(actual_entropy, entropy.mean())
                self.assertTrue(case.mac.agent.training)

    def test_pre_update_likelihood_matches_rollout_in_every_graph_phase(self) -> None:
        """Check the initial PPO ratio under the rollout-consistent graph rule.

        Returns:
            None: Both decoder architectures reproduce the recorded log probabilities
            for vector and image inputs and restore training mode after scoring.
        """
        for image, decentralized in product((False, True), repeat=2):
            case = self.make_graph_case(image, decentralized, ppo_graph_mode="rollout_consistent")
            collect_actions(case)
            expected = case.batch["log_probs"][:, 0].reshape(-1, 1)
            case.learner.prep_training()
            for index, step in ((0, 10), (2, 30), (3, 90)):
                _, actual, _ = case.mac.evaluate_actions(
                    case.batch, 0, steps=step, total_step=100, rollout_index=index
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
                self.assertTrue(case.mac.agent.training)

    def test_real_updates_remain_finite_in_each_training_phase(self) -> None:
        """Train terminal/truncated batches through real PPO optimizers in both modes.

        Returns:
            None: The model and shared image CNN update in all phases. Dense
            and sampled graphs learn in epoch five. Frozen scores remain fixed.
        """
        for image, mode in product((False, True), ("original", "rollout_consistent")):
            for index, step in ((1, 20), (2, 21), (3, 61)):
                with self.subTest(image=image, mode=mode, step=step):
                    case = self.make_graph_case(image, ppo_graph_mode=mode)
                    case.learner.completed_rollouts = index
                    case.batch["terminated"][1].zero_()
                    collect_actions(case)
                    edges = case.learner.critic.edges
                    initial_edges = edges.detach().clone()
                    groups = {
                        "actor": list(case.mac.agent.decoder.parameters()),
                        "critic": list(case.learner.critic.encoder.parameters()),
                    }
                    if image:
                        groups["shared_cnn"] = list(case.learner.critic.cnn.parameters())
                    before = {
                        name: [parameter.detach().clone() for parameter in parameters]
                        for name, parameters in groups.items()
                    }
                    case.learner.train(case.batch, t_env=step, episode_num=0)
                    self.assertTrue(torch.isfinite(edges).all())
                    self.assertEqual(not torch.equal(initial_edges, edges), step <= 60)
                    for name, parameters in groups.items():
                        self.assertTrue(
                            any(
                                not torch.equal(old, new)
                                for old, new in zip(before[name], parameters)
                            ),
                            name,
                        )
                        self.assertTrue(all(torch.isfinite(p).all() for p in parameters), name)
                        gradients = [p.grad for p in parameters if p.grad is not None]
                        self.assertTrue(gradients, name)
                        self.assertTrue(all(torch.isfinite(g).all() for g in gradients), name)
                        self.assertTrue(any(torch.count_nonzero(g) for g in gradients), name)
                    self.assertTrue(case.learner.optimizer.state)
                    for optimizer in (case.learner.optimizer, case.learner.edge_optimizer):
                        for state in optimizer.state.values():
                            for value in state.values():
                                if isinstance(value, Tensor):
                                    self.assertTrue(torch.isfinite(value).all())
                    self.assertTrue(case.learner.logger.stats)
                    for values in case.learner.logger.stats.values():
                        self.assertTrue(torch.isfinite(torch.as_tensor(values)).all())
