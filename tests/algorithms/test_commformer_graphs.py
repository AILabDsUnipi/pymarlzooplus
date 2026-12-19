from __future__ import annotations

import unittest
from contextlib import contextmanager
from itertools import product
from typing import Any, Iterator, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from tests.helpers.component_helpers import (
    AlgorithmCase,
    collect_actions,
    make_case,
    seed_everything,
)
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
            lasts through step 20, and the total environment-step budget is 100.
            Edge scores are close enough for stochastic graph sampling to explore.
        """
        seed_everything(61)
        options = dict(
            batch_size_run=2,
            episode_limit=2,
            ppo_epochs=5,
            use_decentralized_actor=decentralized,
            communication_graph_warmup_steps=20,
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
            None: Warmup uses raw dense scores through step 20, sparse sampling starts
            at 21, and optional freezing starts strictly after 60. Training graph
            changes remain possible with unchanged model parameters, as upstream.
        """
        for image, mode in product((False, True), ("original", "rollout_consistent")):
            for freeze in (False, True):
                with self.subTest(image=image, mode=mode, freeze=freeze):
                    case = self.make_graph_case(image, freeze=freeze, ppo_graph_mode=mode)
                    expected = torch.eye(case.args.n_agents)
                    with traced_graphs(case.learner.critic) as graphs, torch.no_grad():
                        for step in (0, 20, 21, 60, 61, 100):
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
                                )
                                self.assertTrue(torch.isfinite(values).all())
                                self.assertTrue(torch.isfinite(logs).all())
                                self.assertTrue(torch.isfinite(entropy).all())
                                self.assertEqual(len(graphs), 2 if separate else 1)
                                if mode == "rollout_consistent":
                                    torch.testing.assert_close(graphs[0], expected, rtol=0, atol=0)
                                graph = graphs[-1]
                                if step <= 20:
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
        for decentralized, step in product((False, True), (10, 30, 90)):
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
                    batch, 0, steps=step, total_step=100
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
                    batch, 0, steps=step, total_step=100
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
            for step in (10, 30, 90):
                _, actual, _ = case.mac.evaluate_actions(case.batch, 0, steps=step, total_step=100)
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
                self.assertTrue(case.mac.agent.training)

    def test_real_updates_remain_finite_in_each_training_phase(self) -> None:
        """Train terminal/truncated batches through real PPO optimizers in both modes.

        Returns:
            None: Actor/critic and image CNNs receive finite gradients and change
            parameters in all three phases. Only the sampled phase updates edge scores
            on the fifth minibatch. The truncated episode keeps its final observation.
        """
        for image, mode in product((False, True), ("original", "rollout_consistent")):
            for step in (20, 21, 61):
                with self.subTest(image=image, mode=mode, step=step):
                    case = self.make_graph_case(image, ppo_graph_mode=mode)
                    case.batch["terminated"][1].zero_()
                    collect_actions(case)
                    edges = case.learner.critic.edges
                    initial_edges = edges.detach().clone()
                    groups = {
                        "actor": list(case.mac.agent.decoder.parameters()),
                        "critic": list(case.learner.critic.encoder.parameters()),
                    }
                    if image:
                        groups["actor_cnn"] = list(case.mac.agent.cnn.parameters())
                        groups["critic_cnn"] = list(case.learner.critic.cnn.parameters())
                    before = {
                        name: [parameter.detach().clone() for parameter in parameters]
                        for name, parameters in groups.items()
                    }
                    case.learner.train(case.batch, t_env=step, episode_num=0)
                    self.assertTrue(torch.isfinite(edges).all())
                    self.assertEqual(not torch.equal(initial_edges, edges), step == 21)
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
