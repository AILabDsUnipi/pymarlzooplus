from __future__ import annotations

import copy
import math
import unittest
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union
from unittest import mock

import numpy as np
import torch
from torch import Tensor, nn

from tests.helpers.component_helpers import AlgorithmCase, make_case, seed_everything
from tests.images.test_image_observations import image_rollout
from tests.runners.test_runners import runner_case


@dataclass
class ExplorationUpdate:
    """Exploration-only derivatives observed inside a real MASER training call.

    Attributes:
        loss: Reduced KL divergence, including optional episode importance weights.
        goals: Fixed target-selected transition indices with shape (B, N).
        policy_gradients: Detached derivatives in live-controller parameter order.
        q_gradients: Direct action-utility derivatives with shape (B, T+1, N, A).
            Earlier recurrent observations may still influence later utilities.
    """

    loss: float
    goals: Tensor
    policy_gradients: Tuple[Tensor, ...]
    q_gradients: Tensor


class TestMaserExploration(unittest.TestCase):
    """Verify live-policy entropy gradients, ownership and real optimizer updates."""

    def _reference(
        self,
        utilities: Tensor,
        available: Tensor,
        lengths: Tensor,
        goals: Tensor,
        weights: Optional[Tuple[float, ...]],
        aggregation: str,
    ) -> Tuple[Tensor, Tensor]:
        """Calculate an independent entropy oracle and its analytic utility derivative.

        Args:
            utilities: Detached live Q-values with axes (B, T+1, N, A).
            available: Matching action mask; every real transition has a legal action.
            lengths: Number of real transitions per episode, excluding final observations.
            goals: Selected transition per episode and agent, included in the suffix.
            weights: Optional per-episode importance weights.
            aggregation: "original" averages over suffixes, agents and episodes.
                "paper" sums over the same valid terms.

        Returns:
            Tuple[Tensor, Tensor]: Scalar KL loss against the uniform available-action policy,
            and analytic d(KL)/dQ with zeros before goals, on unavailable actions and after
            real transitions. Uses Categorical entropy on compact available-action vectors.
        """
        batch_size, _, agents, _ = utilities.shape
        expected = utilities.new_zeros(())
        gradients = torch.zeros_like(utilities)
        for row, length_tensor in enumerate(lengths):
            length = int(length_tensor)
            weight = 1.0 if weights is None else weights[row]
            for agent in range(agents):
                goal = int(goals[row, agent])
                scale = weight
                if aggregation == "original":
                    scale /= batch_size * agents * (length - goal)
                for step in range(goal, length):
                    legal = available[row, step, agent].bool()
                    distribution = torch.distributions.Categorical(
                        logits=utilities[row, step, agent, legal]
                    )
                    probabilities = distribution.probs
                    logs = distribution.logits
                    expected += scale * (math.log(int(legal.sum())) - distribution.entropy())
                    gradients[row, step, agent, legal] = (
                        scale * probabilities * (logs - (probabilities * logs).sum())
                    )
        return expected, gradients

    def _observe(
        self, case: AlgorithmCase, weights: Optional[Tuple[float, ...]] = None
    ) -> ExplorationUpdate:
        """Extract the production exploration derivative without replacing its calculation.

        Args:
            case: Owned, untrained components. The learner performs its normal TD update.
                Only the distance coefficient is zeroed and exploration is scaled to one
                so the auxiliary reduction exposes exploration without other derivatives.
            weights: Optional PER weights aligned with episode rows.

        Returns:
            ExplorationUpdate: Saved derivatives checked against the entropy oracle.
            Transparent hooks observe Q-values and target-selected goals. The aggregation
            wrapper computes derivatives with retain_graph before the normal optimizer
            step. All hooks and the patched method are restored on exit.
        """
        learner, batch = case.learner, case.batch
        learner.dis = 0.0
        learner.expl = 1.0
        case.args.prioritized_buffer = weights is not None
        outputs: List[Tensor] = []
        mixer_inputs: List[Tensor] = []
        mixer_outputs: List[Tensor] = []
        observations: List[ExplorationUpdate] = []
        policy = tuple(case.mac.parameters())
        unrelated = tuple(learner.mixer.parameters()) + tuple(learner.distance.parameters())
        targets = tuple(learner.target_mac.parameters()) + tuple(learner.target_mixer.parameters())
        lengths = batch["filled"].sum(dim=1).squeeze(-1).long() - 1
        aggregate = learner._aggregate_losses

        def capture_live(
            module: nn.Module, args: Tuple[object, ...], output: Tuple[Tensor, Tensor]
        ) -> None:
            """Retain live action outputs, without altering inputs or recurrent history.

            Args:
                module: Production recurrent agent, optionally with its trainable CNN.
                args: Features and recurrent hidden state.
                output: Action utilities (B*N, A) and next hidden state.

            Returns:
                None: Retains the exact utility tensors used by the learner's graph.
            """
            outputs.append(output[0])

        def capture_mixer(module: nn.Module, args: Tuple[Tensor, ...], output: Tensor) -> None:
            """Record fixed target scores for independent subgoal reconstruction.

            Args:
                module: Target QMIX or VDN mixer.
                args: Per-agent target utilities and states.
                output: Joint utilities (B, T, 1); the second call selects subgoals.

            Returns:
                None: Stores detached copies without changing target computations.
            """
            mixer_inputs.append(args[0].detach().clone())
            mixer_outputs.append(output.detach().clone())

        def record_exploration(
            team_squared: Tensor,
            individual_squared: Tensor,
            exploration: Tensor,
            distance: Tensor,
            counts: Tensor,
            importance: Optional[Union[Tensor, np.ndarray, Sequence[float]]],
        ) -> Tensor:
            """Isolate exploration with the learner's actual reduction and PER scaling.

            Args:
                team_squared: Masked team TD errors squared.
                individual_squared: Masked individual TD errors squared.
                exploration: Live KL reduced over each agent's valid suffix.
                distance: Per-agent distance loss with coefficient zero for this check.
                counts: Number of real transitions per episode.
                importance: Original replay weights or None.

            Returns:
                Tensor: Full training loss. A second call with zero TD inputs isolates
                the KL derivative without changing the learner's optimizer update.
            """
            loss = aggregate(
                torch.zeros_like(team_squared),
                torch.zeros_like(individual_squared),
                exploration,
                distance,
                counts,
                importance,
            )
            scores = learner.alpha * mixer_inputs[1]
            scores += (1 - learner.alpha) * mixer_outputs[1] / case.args.n_agents
            goals = torch.stack(
                [scores[row, : int(length)].argmax(dim=0) for row, length in enumerate(lengths)]
            )
            utilities = torch.stack(
                [
                    output.detach().reshape(batch.batch_size, case.args.n_agents, -1)
                    for output in outputs
                ],
                dim=1,
            )
            expected, expected_gradients = self._reference(
                utilities,
                batch["avail_actions"],
                lengths,
                goals,
                weights,
                case.args.maser_loss_aggregation,
            )
            derivatives = torch.autograd.grad(
                loss,
                policy + unrelated + targets + tuple(outputs),
                retain_graph=True,
                allow_unused=True,
            )
            policy_gradients = derivatives[: len(policy)]
            self.assertTrue(all(gradient is not None for gradient in policy_gradients))
            for gradient in derivatives[len(policy) : len(policy) + len(unrelated)]:
                self.assertTrue(gradient is None or torch.count_nonzero(gradient) == 0)
            target_start = len(policy) + len(unrelated)
            self.assertTrue(
                all(
                    gradient is None
                    for gradient in derivatives[target_start : target_start + len(targets)]
                )
            )
            q_gradients = torch.stack(
                [
                    (torch.zeros_like(output) if gradient is None else gradient).reshape(
                        batch.batch_size, case.args.n_agents, -1
                    )
                    for output, gradient in zip(outputs, derivatives[-len(outputs) :])
                ],
                dim=1,
            )
            torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(q_gradients, expected_gradients, rtol=1e-5, atol=1e-7)
            self.assertTrue(torch.isfinite(q_gradients).all())
            observations.append(
                ExplorationUpdate(
                    loss.item(),
                    goals,
                    tuple(g.detach().clone() for g in policy_gradients),
                    q_gradients.detach().clone(),
                )
            )
            return aggregate(
                team_squared,
                individual_squared,
                exploration,
                distance,
                counts,
                importance,
            )

        # ---------------- Observed exploration derivative ---------------- #
        handles = [
            case.mac.agent.register_forward_hook(capture_live),
            learner.target_mixer.register_forward_hook(capture_mixer),
        ]
        try:
            with mock.patch.object(learner, "_aggregate_losses", record_exploration):
                learner.train(batch, t_env=10, episode_num=0, per_weights=weights)
        finally:
            for handle in handles:
                handle.remove()
        # -------------- End Observed exploration derivative -------------- #
        self.assertEqual(len(observations), 1)
        self.assertTrue(all(parameter.grad is None for parameter in targets))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in learner.params))
        return observations[0]

    def test_exploration_changes_collected_episode_updates(self) -> None:
        """Changing only exploration strength must change real gradients and learned weights.

        Returns:
            None: Terminal/truncated parallel collections and unequal PER weights produce
            finite, distinct updates from identical initial parameters. All other MASER
            objectives retain their configured coefficients. Runner resources are closed.
        """
        for terminal in (False, True):
            for weights in (None, (0.25, 0.75)):
                with self.subTest(terminal=terminal, weights=weights):
                    seed_everything()
                    with runner_case("maser", parallel=True, time_limit=not terminal) as pair:
                        template, runner = pair
                        disabled, enabled = copy.deepcopy(template), copy.deepcopy(template)
                        with torch.no_grad():
                            batch, _ = runner.run()
                        snapshots = []
                        priorities = []
                        disabled.learner.expl = 0.0
                        for case in (disabled, enabled):
                            learner = case.learner
                            case.args.prioritized_buffer = weights is not None
                            priorities.append(
                                learner.train(
                                    copy.deepcopy(batch),
                                    t_env=10,
                                    episode_num=0,
                                    per_weights=weights,
                                )
                            )
                            snapshots.append(
                                tuple(
                                    parameter.grad.detach().clone()
                                    for parameter in case.mac.parameters()
                                )
                            )
                            self.assertTrue(all(torch.isfinite(g).all() for g in snapshots[-1]))
                            self.assertTrue(
                                all(
                                    parameter.grad is None
                                    for parameter in learner.target_mac.parameters()
                                )
                            )
                        self.assertTrue(
                            any(not torch.equal(left, right) for left, right in zip(*snapshots))
                        )
                        self.assertTrue(
                            any(
                                not torch.equal(left, right)
                                for left, right in zip(
                                    disabled.mac.parameters(), enabled.mac.parameters()
                                )
                            )
                        )
                        if weights is not None:
                            np.testing.assert_array_equal(priorities[0], priorities[1])

    def test_isolated_exploration_step_reduces_policy_kl(self) -> None:
        """Apply captured exploration gradients alone with the real learner optimizer.

        Returns:
            None: Vector and image policies receive nonzero gradients and move toward
            uniform available-action probabilities; CNN parameters participate for images.
            Targets, distance networks and mixers have no exploration derivatives.
        """
        for images in (False, True):
            for weights in (None, (0.25, 0.75)):
                with self.subTest(images=images, weights=weights):
                    seed_everything()
                    case = (
                        AlgorithmCase(*image_rollout("maser", episode_limit=4))
                        if images
                        else make_case("maser", episode_limit=4)
                    )
                    case.batch["filled"][0, 3:] = 0
                    case.batch["terminated"].zero_()
                    case.batch["terminated"][1, 3] = 1
                    case.batch["avail_actions"][:, :, 0, -1] = 0
                    case.batch["avail_actions"][:, :, 1, 1:] = 0
                    # Different live and target utilities expose accidental target-Q reuse.
                    with torch.no_grad():
                        case.mac.agent.fc2.bias[0] += 1.5
                    isolated = copy.deepcopy(case)
                    observed = self._observe(case, weights)
                    self.assertGreater(observed.loss, 0)
                    self.assertTrue(any(torch.count_nonzero(g) for g in observed.policy_gradients))
                    before = tuple(p.detach().clone() for p in isolated.mac.parameters())
                    isolated.learner.optimiser.zero_grad()
                    for parameter, gradient in zip(
                        isolated.mac.parameters(), observed.policy_gradients
                    ):
                        parameter.grad = gradient.clone()
                    if images:
                        self.assertTrue(
                            any(
                                torch.count_nonzero(parameter.grad)
                                for parameter in isolated.mac.agent.cnn.parameters()
                            )
                        )
                    isolated.learner.optimiser.step()
                    self.assertTrue(
                        any(
                            not torch.equal(left, right)
                            for left, right in zip(before, isolated.mac.parameters())
                        )
                    )
                    with torch.no_grad():
                        isolated.mac.init_hidden(isolated.batch.batch_size)
                        utilities = torch.stack(
                            [
                                isolated.mac.forward(isolated.batch, t=step)
                                for step in range(isolated.batch.max_seq_length)
                            ],
                            dim=1,
                        )
                        lengths = isolated.batch["filled"].sum(dim=1).squeeze(-1).long() - 1
                        after, _ = self._reference(
                            utilities,
                            isolated.batch["avail_actions"],
                            lengths,
                            observed.goals,
                            weights,
                            isolated.args.maser_loss_aggregation,
                        )
                    self.assertLess(after.item(), observed.loss)

    def test_summed_exploration_counts_each_valid_step_and_agent(self) -> None:
        """Check paper and released KL derivatives with the same nonuniform live policy.

        Returns:
            None. All three agents have identical, nonzero KL at each step. Fixing
            the goals at index zero gives two and four eligible steps per episode.
            Unequal replay weights scale complete episodes in both reductions.
        """
        logits = torch.tensor([1.0, 0.0, -1.0])
        kl = math.log(3) - torch.distributions.Categorical(logits=logits).entropy().item()
        for mode, multiplier in (("original", 0.5), ("paper", 3 * (0.25 * 2 + 0.75 * 4))):
            with self.subTest(mode=mode):
                seed_everything()
                case = make_case(
                    "maser",
                    mixer="vdn",
                    n_agents=3,
                    episode_limit=4,
                    maser_loss_aggregation=mode,
                )
                case.batch["filled"][0, 3:] = 0
                case.batch["terminated"][0].zero_()
                case.batch["terminated"][0, 1] = 1
                case.batch["avail_actions"].fill_(1)
                case.batch["avail_actions"][0, 3:] = 0
                with torch.no_grad():
                    case.mac.agent.fc2.weight.zero_()
                    case.mac.agent.fc2.bias.copy_(logits)
                    case.learner.target_mac.agent.fc2.weight.zero_()
                observed = self._observe(case, weights=(0.25, 0.75))
                self.assertEqual(torch.count_nonzero(observed.goals).item(), 0)
                self.assertAlmostEqual(observed.loss, multiplier * kl, places=5)

    def test_single_available_action_has_zero_exploration(self) -> None:
        """An agent with only one legal action has no entropy objective or derivative.

        Returns:
            None: One-step terminal/truncated rows yield exactly zero KL and gradients,
            even when unavailable actions have much larger live utilities.
        """
        seed_everything()
        case = make_case("maser", episode_limit=1)
        case.batch["terminated"][0].zero_()
        case.batch["avail_actions"][..., 1:] = 0
        with torch.no_grad():
            case.mac.agent.fc2.bias[1:] = 1000.0
        observed = self._observe(case)
        self.assertEqual(observed.loss, 0.0)
        self.assertEqual(torch.count_nonzero(observed.q_gradients).item(), 0)
        self.assertTrue(all(torch.count_nonzero(g) == 0 for g in observed.policy_gradients))

    def test_extreme_utilities_have_finite_exploration_gradients(self) -> None:
        """Large finite logit differences must not create log(0) or 0*infinity NaNs.

        Returns:
            None: Saturated live distributions agree with entropy and its analytic
            derivative, and the complete production optimizer step stays finite.
        """
        seed_everything()
        case = make_case("maser", episode_limit=1)
        case.batch["avail_actions"].fill_(1)
        with torch.no_grad():
            case.mac.agent.fc2.bias[0] = 1000.0
            case.mac.agent.fc2.bias[1:] = -1000.0
        observed = self._observe(case)
        self.assertAlmostEqual(observed.loss, math.log(case.args.n_actions), places=5)
