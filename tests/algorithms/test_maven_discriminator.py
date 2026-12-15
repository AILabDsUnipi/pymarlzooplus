from __future__ import annotations

import copy
import unittest
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from tests.helpers.component_helpers import AlgorithmCase, make_case, seed_everything
from tests.images.test_image_observations import image_rollout
from tests.runners.test_runners import runner_case

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


@dataclass
class MavenUpdate:
    """Detached observations of one real MAVEN optimizer update.

    Attributes:
        features: Discriminator inputs with shape (episodes, encoder hidden width).
        logits: Predicted latent logits with shape (episodes, number of skills).
        episode_losses: Unweighted discriminator cross-entropies, one per episode.
        stats: Scalar training logs, including total and weighted discriminator losses.
        gradients: Cloned gradients of all optimized parameters after clipping.
        parameters: Cloned parameters after the optimizer step, in learner order.
        optimizer: Heterogeneous RMSprop state dictionary containing tensors and settings.
        priorities: Per-episode replay errors, or None when prioritized replay is disabled.
    """

    features: Tensor
    logits: Tensor
    episode_losses: Tensor
    stats: Dict[str, float]
    gradients: Tuple[Tensor, ...]
    parameters: Tuple[Tensor, ...]
    optimizer: Dict[str, Any]
    priorities: Optional[np.ndarray]


class TestMavenDiscriminator(unittest.TestCase):
    """Check real trajectory endpoints, gradients and updates with the MI loss enabled."""

    def _set_endings(
        self,
        batch: EpisodeBatch,
        lengths: Tuple[int, ...],
        terminals: Tuple[bool, ...],
    ) -> None:
        """Mark complete episodes while retaining each final observation for bootstrapping.

        Args:
            batch: Owned fixture modified in place; unused storage retains finite data.
            lengths: Positive transition counts, each smaller than the storage length.
            terminals: True for environment termination, False for time-limit truncation.

        Returns:
            None: Sets filled and terminated fields without altering episode features.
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
            EpisodeBatch: Same valid transitions, final observations, rewards and endings.
            Different finite padding exercises both policy and trajectory-encoder inputs.
        """
        changed = copy.deepcopy(batch)
        padding = batch["filled"].squeeze(-1) == 0
        changed["state"][padding] = 100.0
        changed["obs"][padding] = 200.0
        return changed

    def _update(
        self,
        template: AlgorithmCase,
        batch: EpisodeBatch,
        weights: Optional[Tuple[float, ...]] = None,
    ) -> MavenUpdate:
        """Train a fresh learner copy and observe its actual discriminator computation.

        Args:
            template: Untrained components copied before every comparison. The shipped
                nonzero mutual-information coefficient and real optimizer remain active.
            batch: Vector or raw-image CPU episodes; each includes its final observation.
            weights: Optional unequal PER weights, aligned with the supplied episode rows.

        Returns:
            MavenUpdate: Detached model/optimizer results. Checks endpoint selection,
            zero auxiliary gradients after each endpoint, finite nonzero model gradients,
            actual updates and unchanged replay data. Target networks receive no gradients.
            Hooks only record tensors and are removed even if training raises an exception.
        """
        case = copy.deepcopy(template)
        learner = case.learner
        case.args.prioritized_buffer = weights is not None
        self.assertGreater(case.args.mutual_information_loss_coef, 0)
        saved = {key: batch[key].clone() for key in batch.scheme}
        before = [parameter.detach().clone() for parameter in learner.params]
        lengths = batch["filled"].sum(dim=1).squeeze(-1).long() - 1
        inputs: List[Tensor] = []
        hidden: List[Tensor] = []
        features: List[Tensor] = []
        logits: List[Tensor] = []
        losses: List[Tensor] = []

        def capture_encoder(module: nn.Module, args: Tuple[Tensor, ...], output: Tensor) -> None:
            """Retain feature gradients and copy each recurrent output before optimization.

            Args:
                module: Production trajectory encoder being observed.
                args: Feature matrix (B, N*A+S) and recurrent state (B, H).
                output: Updated recurrent state (B, H), still connected to autograd.

            Returns:
                None: Records tensors without replacing outputs or modifying the graph.
            """
            args[0].retain_grad()
            inputs.append(args[0])
            hidden.append(output.detach().clone())

        def capture_discriminator(
            module: nn.Module,
            args: Tuple[Tensor, ...],
            output: Tensor,
        ) -> None:
            """Record the actual classifier input and per-episode latent predictions.

            Args:
                module: Production latent discriminator.
                args: One feature tensor (B, H) selected by the production learner.
                output: Latent logits (B, Z) used in the real cross-entropy objective.

            Returns:
                None: Stores independent detached copies without changing model behavior.
            """
            features.append(args[0].detach().clone())
            logits.append(output.detach().clone())

        def capture_loss(module: nn.Module, args: Tuple[Tensor, ...], output: Tensor) -> None:
            """Record unreduced discriminator loss before optional importance weighting.

            Args:
                module: Production cross-entropy loss module.
                args: Latent logits (B, Z) and integer episode labels (B,).
                output: Unweighted episode cross-entropies (B,).

            Returns:
                None: Retains a detached copy; backward uses the original output.
            """
            losses.append(output.detach().clone())

        # ---------------- Observed optimizer update ---------------- #
        handles = [
            learner.rnn_agg.register_forward_hook(capture_encoder),
            learner.discrim.register_forward_hook(capture_discriminator),
            learner.discrim_loss.register_forward_hook(capture_loss),
        ]
        try:
            seed_everything(73)
            priorities = learner.train(batch, t_env=10, episode_num=0, per_weights=weights)
        finally:
            for handle in handles:
                handle.remove()
        # -------------- End Observed optimizer update -------------- #

        expected = torch.stack([hidden[length - 1][row] for row, length in enumerate(lengths)])
        torch.testing.assert_close(features[0], expected, rtol=0, atol=0)
        for timestep, value in enumerate(inputs):
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertEqual(torch.count_nonzero(value.grad[timestep >= lengths]).item(), 0)
        for module in (case.mac.agent, learner.mixer, learner.rnn_agg, learner.discrim):
            gradients = [parameter.grad for parameter in module.parameters()]
            self.assertTrue(all(gradient is not None for gradient in gradients))
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            self.assertTrue(any(torch.count_nonzero(gradient).item() for gradient in gradients))
        if case.mac.is_image:
            self.assertTrue(
                any(torch.count_nonzero(p.grad).item() for p in learner.rnn_agg.cnn.parameters())
            )
        for module in (learner.target_mac.agent, learner.target_mixer):
            self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
        parameters = tuple(parameter.detach().clone() for parameter in learner.params)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, parameters)))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in parameters))
        for key in saved:
            torch.testing.assert_close(batch[key], saved[key], rtol=0, atol=0)
        stats = {key: float(value) for key, value in learner.logger.stats.items()}
        self.assertTrue(all(np.isfinite(value) for value in stats.values()))
        scales = torch.ones_like(losses[0]) if weights is None else torch.tensor(weights)
        self.assertAlmostEqual(stats["discrim_loss"], (losses[0] * scales).mean().item(), places=6)
        if weights is not None:
            self.assertEqual(priorities.shape, (batch.batch_size,))
            self.assertTrue(np.isfinite(priorities).all())
        else:
            self.assertIsNone(priorities)
        return MavenUpdate(
            features[0],
            logits[0],
            losses[0],
            stats,
            tuple(parameter.grad.detach().clone() for parameter in learner.params),
            parameters,
            copy.deepcopy(learner.optimiser.state_dict()),
            priorities,
        )

    def _assert_same_update(self, left: MavenUpdate, right: MavenUpdate) -> None:
        """Compare auxiliary inputs, complete losses, gradients, weights and optimizer moments.

        Args:
            left: Update on an original batch with fixed initial weights and RNG.
            right: Update on the same valid data with padding changed or removed.

        Returns:
            None: Asserts numerical equality, allowing normal CPU matrix-rounding differences
            when trimming changes the flattened matrix sizes. PER priorities also agree.
        """
        for actual, expected in (
            (left.features, right.features),
            (left.logits, right.logits),
            (left.episode_losses, right.episode_losses),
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
        """Train the real runner's short episode with and without longer-episode padding.

        Returns:
            None: Terminal/truncated updates match for ordinary/double Q and uniform/PER
            objectives. Runner-owned workers and pipes are closed by the fixture context.
        """
        for terminal in (False, True):
            for double_q in (False, True):
                for weights in (None, (0.5,)):
                    with self.subTest(terminal=terminal, double_q=double_q, weights=weights):
                        seed_everything()
                        with runner_case("maven", parallel=True, time_limit=not terminal) as pair:
                            case, runner = pair
                            case.args.double_q = double_q
                            template = copy.deepcopy(case)
                            with torch.no_grad():
                                batch, _ = runner.run()
                            padded = self._update(template, batch[0:1, :], weights)
                            trimmed = self._update(template, batch[0:1, :3], weights)
                            self._assert_same_update(padded, trimmed)

    def test_mixed_lengths_ignore_changed_padding(self) -> None:
        """Exercise one-step and longest episodes, mixed endings, latent labels and PER.

        Returns:
            None: Padding values never affect full training updates, including the default
            discriminator objective. A longest row ending at the storage boundary stays valid.
        """
        for lengths in ((1, 4), (2, 3)):
            for terminals in ((False, False), (True, True), (False, True), (True, False)):
                for weights in (None, (0.25, 0.75)):
                    with self.subTest(lengths=lengths, terminals=terminals, weights=weights):
                        seed_everything()
                        case = make_case("maven", episode_limit=4)
                        self._set_endings(case.batch, lengths, terminals)
                        baseline = self._update(case, case.batch, weights)
                        changed = self._update(case, self._change_padding(case.batch), weights)
                        self._assert_same_update(baseline, changed)

    def test_batch_companions_preserve_episode_features(self) -> None:
        """Compare each mixed-batch representation and loss against its trimmed solo episode.

        Returns:
            None: Adding a longer or shorter companion cannot change a trajectory's encoded
            features, latent logits or unweighted cross-entropy, for either ending type.
        """
        for terminals in ((False, True), (True, False)):
            with self.subTest(terminals=terminals):
                seed_everything()
                case = make_case("maven", episode_limit=4)
                lengths = (2, 4)
                self._set_endings(case.batch, lengths, terminals)
                together = self._update(case, case.batch, (0.25, 0.75))
                for row, length in enumerate(lengths):
                    alone = self._update(case, case.batch[row : row + 1, : length + 1])
                    for actual, expected in (
                        (together.features[row : row + 1], alone.features),
                        (together.logits[row : row + 1], alone.logits),
                        (together.episode_losses[row : row + 1], alone.episode_losses),
                    ):
                        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)

    def test_final_observation_bootstraps_without_extending_trajectory(self) -> None:
        """Keep the final observation available only to the appropriate bootstrap target.

        Returns:
            None: Changing a final observation alters truncated TD targets while keeping
            discriminator inputs/logits/losses fixed. True-terminal updates remain identical.
        """
        for terminal in (False, True):
            with self.subTest(terminal=terminal):
                seed_everything()
                case = make_case("maven", episode_limit=4)
                self._set_endings(case.batch, (2, 4), (terminal, terminal))
                batch = case.batch[0:1, :]
                changed = copy.deepcopy(batch)
                changed["state"][:, 2] = 100.0
                changed["obs"][:, 2] = 200.0
                baseline = self._update(case, batch)
                actual = self._update(case, changed)
                torch.testing.assert_close(actual.features, baseline.features, rtol=0, atol=0)
                torch.testing.assert_close(actual.logits, baseline.logits, rtol=0, atol=0)
                torch.testing.assert_close(
                    actual.episode_losses, baseline.episode_losses, rtol=0, atol=0
                )
                if terminal:
                    self._assert_same_update(baseline, actual)
                else:
                    self.assertNotAlmostEqual(
                        actual.stats["target_mean"], baseline.stats["target_mean"], places=5
                    )

    def test_image_trajectories_ignore_padding(self) -> None:
        """Keep the trainable trajectory CNN connected only to valid image features.

        Returns:
            None: Mixed terminal/truncated raw-image batches retain the same inputs,
            gradients and optimizer updates when padding is changed or a short row is trimmed.
            Padding-value checks use float32; trimming uses float64 to keep convolution
            reduction rounding below the same strict tolerances when matrix sizes change.
        """
        for terminals in ((False, True), (True, False)):
            with self.subTest(terminals=terminals):
                seed_everything()
                case = AlgorithmCase(*image_rollout("maven", episode_limit=4))
                self._set_endings(case.batch, (2, 4), terminals)
                baseline = self._update(case, case.batch, (0.25, 0.75))
                changed = self._update(case, self._change_padding(case.batch), (0.25, 0.75))
                self._assert_same_update(baseline, changed)

                # Trimming changes convolution reduction sizes. Use higher precision
                # for this comparison instead of relaxing the gradient/state assertions.
                for module in (
                    case.mac.agent,
                    case.learner.target_mac.agent,
                    case.learner.mixer,
                    case.learner.target_mixer,
                    case.learner.rnn_agg,
                    case.learner.discrim,
                ):
                    module.double()
                for key, value in case.batch.data.transition_data.items():
                    if value.is_floating_point():
                        case.batch.data.transition_data[key] = value.double()
                original_dtype = torch.get_default_dtype()
                try:
                    # The learner allocates its recurrent initial state in the default dtype.
                    torch.set_default_dtype(torch.float64)
                    padded = self._update(case, case.batch[0:1, :])
                    trimmed = self._update(case, case.batch[0:1, :3])
                    self._assert_same_update(padded, trimmed)
                finally:
                    torch.set_default_dtype(original_dtype)
