from __future__ import annotations

import copy
import unittest
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tests.helpers.component_helpers import AlgorithmCase, make_case, seed_everything
from tests.images.test_image_observations import image_rollout
from tests.runners.test_runners import runner_case

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


@dataclass
class MaserUpdate:
    """Detached results of one real MASER training call.

    Attributes:
        goals: Selected observations, in episode-major then agent-major order.
        auxiliary: Unweighted exploration/distance losses with shape (episodes, agents).
        stats: Scalar training logs, including total loss and valid-transition TD errors.
        gradients: Cloned gradients of all optimized parameters after clipping.
        parameters: Cloned parameters after the optimizer step, in learner order.
        optimizer: Heterogeneous RMSprop state containing tensors and scalar settings.
        priorities: Per-episode replay errors, or None when prioritized replay is disabled.
    """

    goals: Tensor
    auxiliary: Tensor
    stats: Dict[str, float]
    gradients: Tuple[Tensor, ...]
    parameters: Tuple[Tensor, ...]
    optimizer: Dict[str, Any]
    priorities: Optional[np.ndarray]


class TestMaserAuxiliary(unittest.TestCase):
    """Check subgoals, auxiliary reductions and real updates with all MASER terms enabled."""

    def _set_endings(
        self,
        batch: EpisodeBatch,
        lengths: Tuple[int, ...],
        terminals: Tuple[bool, ...],
    ) -> None:
        """Mark complete episodes while keeping their final observations filled.

        Args:
            batch: Owned fixture modified in place; unused storage retains finite data.
            lengths: Positive transition counts smaller than the storage length.
            terminals: True for environment termination, False for time-limit truncation.

        Returns:
            None: Sets filled and terminated fields without altering trajectory features.
        """
        self.assertEqual(len(lengths), batch.batch_size)
        self.assertEqual(len(terminals), batch.batch_size)
        batch["filled"].zero_()
        batch["terminated"].zero_()
        for row, (length, terminal) in enumerate(zip(lengths, terminals)):
            self.assertGreater(length, 0)
            self.assertLess(length, batch.max_seq_length)
            batch["filled"][row, : length + 1] = 1
            batch["terminated"][row, length - 1] = int(terminal)

    def _change_padding(self, batch: EpisodeBatch) -> EpisodeBatch:
        """Change only unfilled observations and states in an independent batch copy.

        Args:
            batch: Complete episodes with filled final observations and trailing padding.

        Returns:
            EpisodeBatch: Same real transitions, bootstrap observations, rewards and endings.
            Large finite padding values expose unmasked subgoal scores and distance losses.
        """
        changed = copy.deepcopy(batch)
        padding = batch["filled"].squeeze(-1) == 0
        changed["state"][padding] = 100.0
        changed["obs"][padding] = 1000.0
        return changed

    def _update(
        self,
        template: AlgorithmCase,
        original: EpisodeBatch,
        weights: Optional[Tuple[float, ...]] = None,
    ) -> MaserUpdate:
        """Observe a real update and compare its auxiliaries with an episode-length oracle.

        Args:
            template: Untrained components copied before every comparison. Intrinsic,
                individual-TD, exploration and distance coefficients remain enabled.
            original: Vector or raw-image CPU episodes copied before enabling input gradients.
            weights: Optional PER importance weights aligned with the supplied episode rows.

        Returns:
            MaserUpdate: Detached results. The oracle evaluates only each episode's real
            transition prefix using the pre-update distance network and recorded live/target Qs.
            Hooks and a transparent weighting wrapper observe, but never replace, model
            computations or optimizer steps. They are removed even if training raises.
        """
        case = copy.deepcopy(template)
        learner = case.learner
        case.args.prioritized_buffer = weights is not None
        self.assertGreater(min(learner.lam, learner.ind, learner.expl, learner.dis), 0)
        paper = case.args.maser_loss_aggregation == "paper"
        batch = copy.deepcopy(original)
        saved = {key: batch[key].detach().clone() for key in batch.scheme}
        batch["obs"].requires_grad_(True)
        lengths = batch["filled"].sum(dim=1).squeeze(-1).long() - 1
        before = [parameter.detach().clone() for parameter in learner.params]
        reference_distance = copy.deepcopy(learner.distance)
        live_outputs: List[Tensor] = []
        target_outputs: List[Tensor] = []
        mixer_inputs: List[Tensor] = []
        mixer_outputs: List[Tensor] = []
        goals: List[Tensor] = []
        reductions: List[Tensor] = []
        # Fixtures restore their isolated imports after construction. Observe the actual
        # registered method's namespace, not a second separately imported learner module.
        training_globals = learner.train.__func__.__globals__
        original_weighting = training_globals["weight_episodes"]

        def capture_live(
            module: nn.Module,
            args: Tuple[object, ...],
            output: Tuple[Tensor, Tensor],
        ) -> None:
            """Record live utilities for the exploration oracle before optimization.

            Args:
                module: Production live agent, optionally with its trainable CNN.
                args: Agent features and recurrent hidden state.
                output: Action utilities and recurrent state returned by the real agent.

            Returns:
                None: Stores utilities as (B, N, A) without changing their training graph.
            """
            self.assertTrue(output[0].requires_grad)
            live_outputs.append(
                output[0].detach().reshape(batch.batch_size, case.args.n_agents, -1)
            )

        def capture_target(
            module: nn.Module,
            args: Tuple[object, ...],
            output: Tuple[Tensor, Tensor],
        ) -> None:
            """Record detached target utilities without changing their gradient ownership.

            Args:
                module: Production target agent.
                args: Agent features (tensor or image/vector sequence), and hidden state.
                output: Action utilities and recurrent state returned by the real agent.

            Returns:
                None: Stores utilities as (B, N, A); target forward must record no gradients.
            """
            self.assertFalse(output[0].requires_grad)
            target_outputs.append(
                output[0].detach().reshape(batch.batch_size, case.args.n_agents, -1)
            )

        def capture_mixer(module: nn.Module, args: Tuple[Tensor, ...], output: Tensor) -> None:
            """Record the target mixer's bootstrap and subgoal-score calls.

            Args:
                module: Production QMIX or VDN target mixer.
                args: Individual utilities (B, T, N) and corresponding states.
                output: Joint utilities (B, T, 1).

            Returns:
                None: Copies utilities used to compute subgoal scores before optimization.
            """
            mixer_inputs.append(args[0].detach().clone())
            mixer_outputs.append(output.detach().clone())

        def capture_goal(module: nn.Module, args: Tuple[Tensor, ...]) -> None:
            """Observe the single-observation calls that encode selected agent subgoals.

            Args:
                module: Production distance network, including its CNN for image inputs.
                args: Observation tensor with optional episode/time/agent leading axes.

            Returns:
                None: Records selected observations without changing model inputs.
            """
            if args[0].ndim == batch["obs"].ndim - 3:
                goals.append(args[0].detach().clone())

        def record_weighting(
            values: Tensor,
            importance: Optional[Union[Tensor, np.ndarray, Sequence[float]]],
        ) -> Tensor:
            """Record unweighted loss terms and apply the actual replay weighting function.

            Args:
                values: Team/individual squared errors or episode-agent auxiliary losses.
                importance: Original per-episode importance weights, or None.

            Returns:
                Tensor: Unmodified production weighting result, with its autograd graph.
            """
            reductions.append(values.detach().clone())
            return original_weighting(values, importance)

        # ---------------- Observed optimizer update ---------------- #
        handles = [
            case.mac.agent.register_forward_hook(capture_live),
            learner.target_mac.agent.register_forward_hook(capture_target),
            learner.target_mixer.register_forward_hook(capture_mixer),
            learner.distance.register_forward_pre_hook(capture_goal),
        ]
        try:
            seed_everything(73)
            with mock.patch.dict(training_globals, weight_episodes=record_weighting):
                priorities = learner.train(batch, t_env=10, episode_num=0, per_weights=weights)
        finally:
            for handle in handles:
                handle.remove()
        # -------------- End Observed optimizer update -------------- #

        self.assertEqual(len(reductions), 3)
        self.assertEqual(len(mixer_outputs), 2)
        self.assertEqual(len(goals), batch.batch_size * case.args.n_agents)
        live_q = torch.stack(live_outputs[:-1], dim=1)
        target_q = torch.stack(target_outputs[:-1], dim=1)
        target_q = target_q.masked_fill(batch["avail_actions"][:, :-1] == 0, 0.0)
        scores = learner.alpha * mixer_inputs[1]
        scores += (1 - learner.alpha) * mixer_outputs[1] / case.args.n_agents
        expected_auxiliary = torch.zeros_like(reductions[2])
        with torch.no_grad():
            for row, length_tensor in enumerate(lengths):
                length = int(length_tensor)
                for agent in range(case.args.n_agents):
                    goal = int(scores[row, :length, agent].argmax())
                    goal_obs = batch["obs"][row, goal, agent]
                    torch.testing.assert_close(
                        goals[row * case.args.n_agents + agent], goal_obs, rtol=0, atol=0
                    )
                    values = target_q[row, :length, agent]
                    goal_values = values[goal].expand_as(values)
                    similarity = 1 - F.cosine_similarity(values, goal_values, dim=-1, eps=1e-8)
                    embedded = reference_distance(batch["obs"][row, :length, agent])
                    embedded_goal = reference_distance(goal_obs)
                    distance = ((embedded - embedded_goal).norm(dim=-1) - similarity).square()
                    exploration = live_q.new_zeros(())
                    for step in range(goal, length):
                        available = batch["avail_actions"][row, step, agent].bool()
                        distribution = torch.distributions.Categorical(
                            logits=live_q[row, step, agent, available]
                        )
                        exploration += available.sum().to(live_q.dtype).log()
                        exploration -= distribution.entropy()
                    if not paper:
                        exploration /= length - goal
                    expected_auxiliary[row, agent] = (
                        case.args.maser_distance_loss_coef * distance.sum() / length
                        + case.args.maser_exploration_loss_coef * exploration
                    )
        torch.testing.assert_close(reductions[2], expected_auxiliary, rtol=1e-5, atol=1e-7)

        # Invalid observation slots must not influence the policy or auxiliary gradients.
        self.assertIsNotNone(batch["obs"].grad)
        for row, length in enumerate(lengths):
            self.assertEqual(torch.count_nonzero(batch["obs"].grad[row, length:]).item(), 0)
        self.assertTrue(torch.isfinite(batch["obs"].grad).all())
        for module in (case.mac.agent, learner.mixer, learner.distance):
            gradients = [parameter.grad for parameter in module.parameters()]
            self.assertTrue(all(gradient is not None for gradient in gradients))
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            if gradients and (module is not learner.distance or int(lengths.max()) > 1):
                self.assertTrue(any(torch.count_nonzero(gradient).item() for gradient in gradients))
        for module in (learner.target_mac.agent, learner.target_mixer):
            self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
        parameters = tuple(parameter.detach().clone() for parameter in learner.params)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, parameters)))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in parameters))
        for key in saved:
            torch.testing.assert_close(batch[key], saved[key], rtol=0, atol=0)
            torch.testing.assert_close(original[key], saved[key], rtol=0, atol=0)
        stats = {key: float(value) for key, value in learner.logger.stats.items()}
        self.assertTrue(all(np.isfinite(value) for value in stats.values()))
        # Reconstruct the total from each row's valid prefix and the independent
        # entropy/distance oracle. Never include PER weights in denominators.
        expected_loss = reductions[0].new_zeros(())
        for row, length in enumerate(lengths.tolist()):
            weight = 1.0 if weights is None else weights[row]
            team = reductions[0][row, :length].sum()
            local = reductions[1][row, :length].sum()
            td = team + case.args.maser_individual_td_loss_coef * local
            auxiliary = expected_auxiliary[row].sum()
            if paper:
                expected_loss += weight * (td / length + auxiliary)
            else:
                mean_auxiliary = auxiliary / expected_auxiliary.numel()
                expected_loss += weight * (td / lengths.sum() + mean_auxiliary)
        self.assertAlmostEqual(stats["loss"], expected_loss.item(), places=5)
        if weights is None:
            self.assertIsNone(priorities)
        else:
            self.assertEqual(priorities.shape, (batch.batch_size,))
            self.assertTrue(np.isfinite(priorities).all())
        return MaserUpdate(
            torch.stack(goals),
            reductions[2],
            stats,
            tuple(parameter.grad.detach().clone() for parameter in learner.params),
            parameters,
            copy.deepcopy(learner.optimiser.state_dict()),
            priorities,
        )

    def _assert_same_update(self, left: MaserUpdate, right: MaserUpdate) -> None:
        """Compare auxiliary behavior, complete losses, gradients, weights and optimizer state.

        Args:
            left: Update on an original batch with fixed initial weights and RNG.
            right: Update on the same valid data with padding changed or removed.

        Returns:
            None: Asserts numerical equality with CPU reduction-rounding tolerance. Selected
            subgoal observations agree exactly and PER priorities remain aligned per episode.
        """
        torch.testing.assert_close(left.goals, right.goals, rtol=0, atol=0)
        for actual, expected in (
            (left.auxiliary, right.auxiliary),
            (left.gradients, right.gradients),
            (left.parameters, right.parameters),
            (left.optimizer, right.optimizer),
        ):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        self.assertEqual(left.stats.keys(), right.stats.keys())
        for key in left.stats:
            self.assertAlmostEqual(left.stats[key], right.stats[key], places=5, msg=key)
        if left.priorities is None:
            self.assertIsNone(right.priorities)
        else:
            np.testing.assert_allclose(left.priorities, right.priorities, rtol=1e-5, atol=1e-7)

    def test_collected_episode_matches_trimmed_update(self) -> None:
        """Compare real runner episodes with and without a longer companion's padding.

        Returns:
            None: Terminal/truncated losses and updates agree for uniform replay and PER.
            Runner-owned workers and pipes are closed by the fixture context.
        """
        for terminal in (False, True):
            for weights in (None, (0.5,)):
                with self.subTest(terminal=terminal, weights=weights):
                    seed_everything()
                    with runner_case("maser", parallel=True, time_limit=not terminal) as pair:
                        case, runner = pair
                        template = copy.deepcopy(case)
                        with torch.no_grad():
                            batch, _ = runner.run()
                        padded = self._update(template, batch[0:1, :], weights)
                        trimmed = self._update(template, batch[0:1, :3], weights)
                        self._assert_same_update(padded, trimmed)

    def test_mixed_episodes_ignore_changed_padding(self) -> None:
        """Exercise unequal lengths, mixed endings, both mixers, and unequal PER weights.

        Returns:
            None: Subgoals, auxiliary reductions and complete updates ignore finite padding.
            Synthetic padding retains available actions so availability cannot stand in for
            transition validity when selecting subgoals.
        """
        for mixer in ("qmix", "vdn"):
            for lengths in ((1, 4), (2, 3)):
                for terminals in ((False, False), (True, True), (False, True), (True, False)):
                    for weights in (None, (0.25, 0.75)):
                        with self.subTest(
                            mixer=mixer,
                            lengths=lengths,
                            terminals=terminals,
                            weights=weights,
                        ):
                            seed_everything()
                            case = make_case("maser", episode_limit=4, mixer=mixer)
                            self._set_endings(case.batch, lengths, terminals)
                            baseline = self._update(case, case.batch, weights)
                            changed = self._update(case, self._change_padding(case.batch), weights)
                            self._assert_same_update(baseline, changed)

    def test_aggregation_with_unequal_lengths_and_agent_counts(self) -> None:
        """Compare real updates with the two aggregation formulas on unequal episodes.

        Returns:
            None. Direct coefficients apply once each. Episode weights, padding,
            subgoals and unweighted priorities remain aligned in both reductions.
        """
        for agents, mixer in product((1, 3), ("qmix", "vdn")):
            with self.subTest(agents=agents, mixer=mixer):
                updates = []
                for mode in ("original", "paper"):
                    seed_everything()
                    case = make_case(
                        "maser",
                        mixer=mixer,
                        n_agents=agents,
                        episode_limit=5,
                        maser_loss_aggregation=mode,
                        maser_individual_td_loss_coef=0.25,
                        maser_exploration_loss_coef=0.75,
                        maser_distance_loss_coef=0.5,
                    )
                    self._set_endings(case.batch, (2, 4), (True, False))
                    weights = (0.25, 0.75)
                    baseline = self._update(case, case.batch, weights)
                    changed = self._update(case, self._change_padding(case.batch), weights)
                    self._assert_same_update(baseline, changed)
                    updates.append(baseline)
                original, paper = updates
                torch.testing.assert_close(original.goals, paper.goals, rtol=0, atol=0)
                np.testing.assert_array_equal(original.priorities, paper.priorities)
                self.assertGreater(paper.stats["loss"], original.stats["loss"])

    def test_single_transition_batches_preserve_batch_and_time_axes(self) -> None:
        """Keep the only real transition eligible as a subgoal in one-step batches.

        Returns:
            None: Single and multiple episode rows retain correct shapes, finite reductions,
            and terminal/truncated bootstrapping with no padding available to hide errors.
        """
        for count, reverse in ((1, False), (2, False), (2, True)):
            for mixer, double_q in product(("qmix", "vdn"), (True, False)):
                with self.subTest(count=count, mixer=mixer, reverse=reverse, double_q=double_q):
                    seed_everything()
                    case = make_case(
                        "maser", episode_limit=1, batch_size=count, mixer=mixer, double_q=double_q
                    )
                    self._set_endings(case.batch, (1,) * count, (False, True)[:count])
                    if reverse:
                        case.batch = case.batch[[1, 0], :]
                    self._update(case, case.batch)

    def test_double_q_selects_subgoals_with_legal_actions(self) -> None:
        """Force opposite subgoal rankings while keeping all legal target values negative.

        Returns:
            None. With only action 0 legal, either selector scores -2. With all actions
            legal, the online selector picks action 1 (target -3) and the target selector
            picks action 2 (target -1). The auxiliary oracle checks live KL from each goal.
        """
        for double_q in (True, False):
            with self.subTest(double_q=double_q):
                seed_everything()
                case = make_case("maser", mixer="vdn", episode_limit=2, double_q=double_q)
                batch = case.batch
                self._set_endings(batch, (2, 2), (True, False))
                batch["actions"][:, :2].zero_()
                batch["avail_actions"].fill_(1)
                batch["avail_actions"][0, 0, :, 1:] = 0
                batch["avail_actions"][1, 1, :, 1:] = 0
                with torch.no_grad():
                    live = case.mac.agent.fc2
                    target = case.learner.target_mac.agent.fc2
                    live.weight.zero_()
                    target.weight.zero_()
                    live.bias.copy_(torch.tensor([-2.0, -1.0, -3.0]))
                    target.bias.copy_(torch.tensor([-2.0, -3.0, -1.0]))

                update = self._update(case, batch)
                first, second = (0, 1) if double_q else (1, 0)
                expected = torch.cat([batch["obs"][0, first], batch["obs"][1, second]])
                torch.testing.assert_close(update.goals, expected, rtol=0, atol=0)

    def test_individual_reward_allocation_and_bootstrap(self) -> None:
        """Separate agent credit from the choice of TD bootstrap in a real update.

        Returns:
            None. A terminal and a truncated transition have identical rewards
            and utilities. Only the truncated row should include future values.
            The gradient on the executed action identifies each individual target.
        """
        modes = ("original", "paper")
        for double_q, mode, aggregation in product((True, False), modes, modes):
            with self.subTest(double_q=double_q, mode=mode, aggregation=aggregation):
                seed_everything()
                case = make_case(
                    "maser",
                    mixer="vdn",
                    episode_limit=1,
                    gamma=0.5,
                    double_q=double_q,
                    maser_reward_allocation=mode,
                    maser_loss_aggregation=aggregation,
                    maser_individual_td_loss_coef=0.125,
                    maser_exploration_loss_coef=0.0,
                    maser_distance_loss_coef=0.0,
                )
                learner, batch = case.learner, case.batch
                self._set_endings(batch, (1, 1), (True, False))
                batch["reward"][:, 0] = 10.0
                batch["actions"][:, 0] = 1
                batch["avail_actions"][:, 0] = torch.tensor([1, 1, 0])
                batch["avail_actions"][:, 1] = torch.tensor([0, 1, 1])

                # The executed utilities are zero. Current online maxima are (3, 1),
                # current target values are (2, 2), and action 2 is illegal at t.
                current = torch.tensor([[3.0, 0.0, 99.0], [1.0, 0.0, 99.0]]).repeat(2, 1, 1)
                current.requires_grad_()
                target = torch.tensor([2.0, 0.0, 99.0]).repeat(2, 2, 1)
                # At t+1 the live network chooses action 2. Its target values are
                # (1, 3), even though action 1 maximizes the target network itself.
                successor = torch.tensor([99.0, 0.0, 2.0]).repeat(2, 2, 1)
                future = torch.tensor([[99.0, 5.0, 1.0], [99.0, 5.0, 3.0]]).repeat(2, 1, 1)
                with mock.patch.object(
                    case.mac,
                    "forward",
                    side_effect=[current, successor],
                ), mock.patch.object(
                    learner.target_mac,
                    "forward",
                    side_effect=[target, future],
                ):
                    learner.train(batch, t_env=10, episode_num=0)

                # Each agent's only observation is its subgoal, so intrinsic rewards vanish.
                # With two one-step episodes, the derivative at Q=0 is -target for
                # the global TD mean and -2*target for the sum of episode means.
                next_values = torch.tensor([1.0, 3.0] if double_q else [5.0, 5.0])
                scores = next_values if mode == "original" else torch.tensor([3.0, 1.0])
                shares = scores.softmax(dim=0) * 10.0
                individual = torch.stack([shares, shares + 0.5 * next_values])
                team = torch.tensor([[10.0], [12.0 if double_q else 15.0]])
                expected = torch.zeros_like(current)
                scale = 2 if aggregation == "paper" else 1
                expected[:, :, 1] = -scale * (team + 0.125 * individual)
                torch.testing.assert_close(current.grad, expected, rtol=0, atol=2e-6)

    def test_final_observation_stays_outside_auxiliaries(self) -> None:
        """Keep final observations available to TD targets but outside auxiliary objectives.

        Returns:
            None: Subgoals and distance/exploration losses stay fixed when the final observation
            changes. Truncated team TD targets change; true-terminal team targets stay fixed.
            Paper allocation also leaves the entire true-terminal update unchanged.
            Original allocation still uses next-state utilities at true termination.
        """
        for mode, terminal in product(("original", "paper"), (False, True)):
            with self.subTest(mode=mode, terminal=terminal):
                seed_everything()
                case = make_case("maser", episode_limit=4, maser_reward_allocation=mode)
                self._set_endings(case.batch, (2, 4), (terminal, terminal))
                batch = case.batch[0:1, :]
                changed = copy.deepcopy(batch)
                changed["state"][:, 2] = 100.0
                changed["obs"][:, 2] = 200.0
                baseline = self._update(case, batch)
                actual = self._update(case, changed)
                torch.testing.assert_close(actual.goals, baseline.goals, rtol=0, atol=0)
                torch.testing.assert_close(actual.auxiliary, baseline.auxiliary, rtol=0, atol=0)
                if terminal:
                    self.assertEqual(actual.stats["target_mean"], baseline.stats["target_mean"])
                    self.assertEqual(actual.stats["td_error_abs"], baseline.stats["td_error_abs"])
                    if mode == "paper":
                        self._assert_same_update(baseline, actual)
                else:
                    self.assertNotAlmostEqual(
                        actual.stats["target_mean"], baseline.stats["target_mean"], places=5
                    )

    def test_image_rewards_reuse_valid_distances(self) -> None:
        """Check both TD targets and the number of frames processed by the distance CNN.

        Returns:
            None. Zero utilities make the first frame each agent's goal and divide the
            team reward equally. A separate dense calculation supplies the reference
            rewards, including the terminal step and excluding all padding.
        """
        seed_everything()
        args, mac, learner, batch, _ = image_rollout(
            "maser",
            mixer="vdn",
            episode_limit=4,
            cnn_microbatch_size=2,
            maser_intrinsic_reward_coef=1.0,
        )
        lengths = (2, 4)
        self._set_endings(batch, lengths, (True, False))
        for key in ("obs", "state"):
            batch.data.transition_data[key] = batch[key].to(torch.uint8)
        batch["reward"].fill_(-1.0)
        with torch.no_grad():
            for agent in (mac.agent, learner.target_mac.agent):
                agent.fc2.weight.zero_()
                agent.fc2.bias.zero_()
            embeddings = learner.distance(batch["obs"][:, :-1])
            intrinsic = -(embeddings - embeddings[:, :1]).norm(dim=-1)
            self.assertTrue((intrinsic[:, 1] < 0).any())
            valid = batch["filled"][:, 1:].bool()
            team = -1.0 + intrinsic.mean(dim=-1, keepdim=True)
            individual = team / args.n_agents + intrinsic

        with mock.patch.object(
            learner.distance, "forward", wraps=learner.distance.forward
        ) as encode, mock.patch.object(
            learner, "_aggregate_losses", wraps=learner._aggregate_losses
        ) as aggregate:
            learner.train(batch, t_env=10, episode_num=0)

        team_squared, individual_squared = aggregate.call_args.args[:2]
        torch.testing.assert_close(team_squared, (team * valid).square(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            individual_squared, (individual * valid).square(), rtol=1e-5, atol=1e-6
        )
        # Allow one encoding per valid observation and one per episode-agent goal.
        # Count frames across calls so splitting a redundant pass cannot hide it.
        pixels_per_frame = batch["obs"][0, 0, 0].numel()
        frames = sum(call.args[0].numel() // pixels_per_frame for call in encode.call_args_list)
        self.assertEqual(frames, (sum(lengths) + batch.batch_size) * args.n_agents)

    def test_image_distance_network_ignores_padding(self) -> None:
        """Retain trainable CNN gradients from real observations and selected valid goals.

        Returns:
            None: Mixed endings preserve float32 updates when padding values change.
            Trimming uses float64 to keep convolution reduction-rounding differences below
            the same strict tolerances when tensor sizes change. Global dtype is restored.
        """
        for mode, terminals in product(("original", "paper"), ((False, True), (True, False))):
            with self.subTest(mode=mode, terminals=terminals):
                seed_everything()
                rollout = image_rollout(
                    "maser",
                    episode_limit=4,
                    maser_reward_allocation=mode,
                    maser_loss_aggregation=mode,
                )
                case = AlgorithmCase(*rollout)
                self._set_endings(case.batch, (2, 4), terminals)
                if mode == "paper":
                    # Check the masked maximum when padding has no legal actions.
                    case.batch["avail_actions"][0, 3:] = 0
                baseline = self._update(case, case.batch, (0.25, 0.75))
                changed = self._update(case, self._change_padding(case.batch), (0.25, 0.75))
                self._assert_same_update(baseline, changed)
                for module in (
                    case.mac.agent,
                    case.learner.target_mac.agent,
                    case.learner.mixer,
                    case.learner.target_mixer,
                    case.learner.distance,
                ):
                    module.double()
                for key, value in case.batch.data.transition_data.items():
                    if value.is_floating_point():
                        case.batch.data.transition_data[key] = value.double()
                original_dtype = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.float64)
                    padded = self._update(case, case.batch[0:1, :])
                    trimmed = self._update(case, case.batch[0:1, :3])
                    self._assert_same_update(padded, trimmed)
                finally:
                    torch.set_default_dtype(original_dtype)

    def test_empty_episodes_fail_before_optimizer_mutation(self) -> None:
        """Reject rows without an eligible transition instead of choosing a padded subgoal.

        Returns:
            None: A clear ValueError is raised without model, optimizer or replay mutation.
        """
        seed_everything()
        case = make_case("maser", episode_limit=4)
        case.batch["filled"][0].zero_()
        before = [parameter.detach().clone() for parameter in case.learner.params]
        saved = {key: case.batch[key].clone() for key in case.batch.scheme}
        with self.assertRaisesRegex(ValueError, "at least one valid transition"):
            case.learner.train(case.batch, t_env=10, episode_num=0)
        for actual, expected in zip(case.learner.params, before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(case.learner.optimiser.state)
        for key in saved:
            torch.testing.assert_close(case.batch[key], saved[key], rtol=0, atol=0)
