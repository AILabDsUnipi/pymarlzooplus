from __future__ import annotations

import copy
import math
import unittest
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from tests.helpers.component_helpers import (
    AlgorithmCase,
    episodic_memory,
    learner_units,
    make_case,
    seed_everything,
)
from tests.algorithms.test_algorithm_configs import validate_algorithm_config
from tests.images.test_image_observations import image_rollout


class TestAuxiliaryMasks(unittest.TestCase):
    """Check real auxiliary objectives against episode validity and replay weights.

    Each case owns real policies, mixers, optimizers and replay tensors. EMC exercises
    its curiosity update and populated episodic memory. CDS retains both observation
    predictors and its configured diversity reward unless a numerical oracle explicitly
    isolates the local-Q penalty. Logging uses the fixture's in-memory recorder.
    """

    def _case(self, name: str, images: bool = False) -> AlgorithmCase:
        """Construct unequal complete episodes with terminal and time-limit endings.

        Args:
            name: CDS, EMC or QPLEX; QPLEX selects the supported Qatten mixer explicitly.
            images: Use real CNN policies/state encoders with normalized RGB pixels when True.

        Returns:
            AlgorithmCase: One one-transition truncation and one two-transition terminal
                episode in five storage slots. Both retain their final observations.
                Auxiliary coefficients keep their shipped values; normalization is disabled
                to isolate the loss reductions and hard target updates remain deferred.
        """
        seed_everything(31)
        options = dict(standardise_rewards=False, episode_limit=4, batch_size_run=1)
        if name == "qplex":
            options.update(
                mixer="qplex_qatten",
                use_advantage_attention=True,
                use_mixer_state_weights=False,
                mixer_attention_heads=4,
                attention_logit_reg_coef=0.001,
                use_mixer_state_bias=True,
                mask_inactive_agents_in_attention=False,
                include_q_values_in_attention_keys=False,
            )
        if images:
            case = AlgorithmCase(*image_rollout(name, **options))
            # Keep prediction rewards numerically comparable to the vector cases. These are
            # normalized RGB frames; raw pixel scale is covered by the existing image suite.
            case.batch["obs"].div_(255.0)
            case.batch["state"].div_(255.0)
        else:
            case = make_case(name, **options)
        validate_algorithm_config(case.args)
        case.batch["filled"].zero_()
        case.batch["filled"][0, :2] = 1
        case.batch["filled"][1, :3] = 1
        case.batch["terminated"].zero_()
        case.batch["terminated"][1, 1] = 1
        return case

    def _update(
        self,
        case: AlgorithmCase,
        weights: Optional[Tuple[float, ...]],
        step: int = 10,
        expect_update: bool = True,
    ) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
        """Perform a real learner update and verify finite state and replay ownership.

        Args:
            case: Real learner, complete replay episodes and associated live controller.
            weights: Optional episode importance weights, aligned with the replay rows.
            step: Environment counter used to force a fresh set of scalar statistics.
            expect_update: False only for a fresh optimizer receiving all-zero weights.

        Returns:
            Tuple: Scalar logs and detached priorities. Checks actual primary parameter
                changes, gradients and optimizer moments, including EMC's curiosity learner.
                Target networks receive no gradients; replay tensors remain unchanged.
        """
        learner, batch = case.learner, case.batch
        case.args.prioritized_buffer = weights is not None
        saved = {key: batch[key].clone() for key in batch.scheme}
        before = [parameter.detach().clone() for parameter in learner.params]
        for unit in learner_units(case):
            unit.log_stats_t = -case.args.learner_log_interval - 1
        seed_everything(73)
        if case.args.name == "emc":
            memory = episodic_memory(case)
            priorities = learner.train(batch, step, 0, ec_buffer=memory, per_weights=weights)
        else:
            priorities = learner.train(batch, step, 0, per_weights=weights)
        self.assertEqual(
            any(not torch.equal(old, new) for old, new in zip(before, learner.params)),
            expect_update,
        )
        for unit in learner_units(case):
            gradients = [parameter.grad for parameter in unit.params if parameter.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            self.assertTrue(all(torch.isfinite(parameter).all() for parameter in unit.params))
            self.assertTrue(unit.optimiser.state)
            for state in unit.optimiser.state.values():
                for value in state.values():
                    if isinstance(value, Tensor):
                        self.assertTrue(torch.isfinite(value).all())
            self.assertTrue(all(p.grad is None for p in unit.target_mac.parameters()))
            if unit.mixer is not None:
                self.assertTrue(all(p.grad is None for p in unit.target_mixer.parameters()))
        if expect_update:
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in learner.params)
            )
        stats = {key: float(value) for key, value in learner.logger.stats.items()}
        self.assertTrue(all(math.isfinite(value) for value in stats.values()))
        for key in saved:
            torch.testing.assert_close(batch[key], saved[key], rtol=0, atol=0)
        if weights is None:
            self.assertIsNone(priorities)
        else:
            self.assertEqual(priorities.shape, (batch.batch_size,))
            self.assertTrue(np.isfinite(priorities).all())
        return stats, priorities

    def _compare(self, left: AlgorithmCase, right: AlgorithmCase) -> None:
        """Compare live parameters, retained gradients and all core optimizer moments.

        Args:
            left: Updated reference case with the original storage length and padding.
            right: Independently updated case containing the same valid transitions.

        Returns:
            None: Uses numerical tolerances for changed tensor/reduction sizes. Both main
                learning and EMC's separate curiosity optimizer must agree.
        """
        for original, changed in zip(learner_units(left), learner_units(right)):
            for a, b in zip(original.params, changed.params):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                if a.grad is None:
                    self.assertIsNone(b.grad)
                else:
                    torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6)
                a_state, b_state = original.optimiser.state[a], changed.optimiser.state[b]
                self.assertEqual(a_state.keys(), b_state.keys())
                for key in a_state:
                    if isinstance(a_state[key], Tensor):
                        torch.testing.assert_close(a_state[key], b_state[key], rtol=1e-5, atol=1e-6)
                    else:
                        self.assertEqual(a_state[key], b_state[key])

    def test_padding_preserves_real_learner_updates(self) -> None:
        """Changing or removing padding must preserve complete learner updates.

        Returns:
            None: Checks two successive vector/image updates for all affected learners,
                ordinary/PER replay, unequal terminal/truncated episodes, active auxiliary
                objectives, TD priorities, policy/mixer gradients and optimizer moments.
        """
        for name in ("cds", "emc", "qplex"):
            for images in (False, True):
                for weights in (None, (0.25, 1.0)):
                    with self.subTest(name=name, images=images, weights=weights):
                        baseline = self._case(name, images)
                        changed, trimmed = copy.deepcopy(baseline), copy.deepcopy(baseline)
                        padding = changed.batch["filled"].squeeze(-1) == 0
                        changed.batch["state"][padding] = 100.0
                        changed.batch["obs"][padding] = 10.0
                        trimmed.batch = trimmed.batch[:, :3]
                        for step in (10, 20):
                            expected, expected_priorities = self._update(baseline, weights, step)
                            for label, variant in (("changed", changed), ("trimmed", trimmed)):
                                with self.subTest(step=step, storage=label):
                                    observed, priorities = self._update(variant, weights, step)
                                    for key in ("loss", "td_error_abs", "grad_norm"):
                                        self.assertAlmostEqual(
                                            expected[key],
                                            observed[key],
                                            places=5,
                                            msg=key,
                                        )
                                    if weights is not None:
                                        np.testing.assert_allclose(
                                            priorities,
                                            expected_priorities,
                                            rtol=1e-5,
                                            atol=1e-6,
                                        )
                                    self._compare(baseline, variant)

    def test_zero_importance_weights_block_auxiliary_updates(self) -> None:
        """Episode weights must suppress attention and local-Q gradients along with TD loss.

        Returns:
            None: Fresh real optimizers leave all primary parameters unchanged and report
                zero loss/gradient norm, while unweighted replay priorities stay positive.
        """
        for name in ("cds", "emc", "qplex"):
            with self.subTest(name=name):
                case = self._case(name)
                stats, priorities = self._update(case, (0.0, 0.0), expect_update=False)
                self.assertEqual(stats["loss"], 0.0)
                self.assertEqual(stats["grad_norm"], 0.0)
                self.assertTrue((priorities > 0).all())

    def test_raw_pixel_padding_preserves_updates(self) -> None:
        """Keep raw 0-255 image coverage while holding convolution batch dimensions fixed.

        Returns:
            None: Changing padded images/states leaves the real loss, gradients, parameters,
                optimizer moments and PER priorities unchanged in all three learners. Storage
                trimming is covered separately with normalized frames, avoiding large pixel
                prediction rewards magnifying float32 convolution/reduction roundoff.
        """
        for name in ("cds", "emc", "qplex"):
            with self.subTest(name=name):
                baseline = self._case(name, images=True)
                baseline.batch["obs"].mul_(255.0)
                baseline.batch["state"].mul_(255.0)
                changed = copy.deepcopy(baseline)
                padding = changed.batch["filled"].squeeze(-1) == 0
                changed.batch["obs"][padding] = 10.0
                changed.batch["state"][padding] = 100.0
                expected, expected_priorities = self._update(baseline, (0.25, 1.0))
                observed, priorities = self._update(changed, (0.25, 1.0))
                for key in ("loss", "td_error_abs", "grad_norm"):
                    self.assertAlmostEqual(expected[key], observed[key], places=5, msg=key)
                np.testing.assert_allclose(priorities, expected_priorities, rtol=1e-5, atol=1e-6)
                self._compare(baseline, changed)

    def test_attention_penalty_contributes_to_real_learner_loss(self) -> None:
        """Require the actual learner loss to include the returned attention penalty once.

        Returns:
            None: Identically seeded updates with the attention coefficient enabled/zero
                differ by exactly the real value-branch regularizer. This prevents padding
                invariance from passing merely because a learner dropped its auxiliary loss.
        """
        for name in ("cds", "emc", "qplex"):
            for weights in (None, (0.25, 1.0)):
                with self.subTest(name=name, weights=weights):
                    enabled = self._case(name)
                    disabled = copy.deepcopy(enabled)
                    disabled.learner.mixer.attention_weight.attend_reg_coef = 0.0
                    penalties: List[Tensor] = []

                    def capture_penalty(
                        module: nn.Module,
                        inputs: Tuple[Tensor, Tensor],
                        output: Tuple[Tensor, Tensor, List[Tensor]],
                    ) -> None:
                        """Observe the live mixer's returned value/advantage penalties.

                        Args:
                            module: Real Qatten mixer used in the main learner update.
                            inputs: Selected per-agent utilities and aligned states.
                            output: Mixed values, scalar penalty and per-head entropies.

                        Returns:
                            None: Records detached penalties without changing the forward path.
                        """
                        penalties.append(output[1].detach().clone())

                    handle = enabled.learner.mixer.register_forward_hook(capture_penalty)
                    try:
                        actual, _ = self._update(enabled, weights)
                    finally:
                        handle.remove()
                    without, _ = self._update(disabled, weights)
                    self.assertEqual(len(penalties), 2)
                    self.assertGreater(penalties[0].item(), 0.0)
                    self.assertAlmostEqual(
                        actual["td_error_abs"],
                        without["td_error_abs"],
                        places=6,
                    )
                    self.assertAlmostEqual(
                        actual["loss"],
                        without["loss"] + penalties[0].item(),
                        places=6,
                    )

    def test_local_q_loss_and_gradients_use_only_real_transitions(self) -> None:
        """Use constant nonzero local utilities and zero TD error as an exact L1 oracle.

        Returns:
            None: Verifies the weighted valid-sample denominator, unchanged coefficient,
                agent/action averaging, and zero local-Q gradients on final observations
                and padding. True terminal transitions still receive the L1 gradient.
        """
        for weights in (None, (0.25, 1.0), (0.0, 0.0)):
            with self.subTest(weights=weights):
                seed_everything(31)
                case = make_case(
                    "cds",
                    mixer=None,
                    gamma=0.0,
                    standardise_rewards=False,
                    cds_intrinsic_reward_coef=0.0,
                )
                case.batch["filled"].zero_()
                case.batch["filled"][0, :2] = 1
                case.batch["filled"][1, :3] = 1
                case.batch["terminated"].zero_()
                case.batch["terminated"][1, 1] = 1
                case.batch["reward"].zero_()
                case.args.prioritized_buffer = weights is not None
                with torch.no_grad():
                    for parameter in case.mac.parameters():
                        parameter.zero_()
                    case.mac.agent.fc2.bias.fill_(-2.0)
                    for head in case.mac.agent.mlp:
                        head.bias.fill_(2.0)
                local_outputs: List[Tensor] = []

                def capture_local(module: nn.Module, inputs: Tuple[Tensor], output: Tensor) -> None:
                    """Retain real local-head gradients without replacing predictions.

                    Args:
                        module: Agent-specific linear head producing one utility per action.
                        inputs: Recurrent features with batch, storage-time and feature axes.
                        output: Local utilities with axes (batch, storage-time, actions).

                    Returns:
                        None: Retains the live tensor so its post-backward gradient is visible.
                    """
                    output.retain_grad()
                    local_outputs.append(output)

                handles = [head.register_forward_hook(capture_local) for head in case.mac.agent.mlp]
                try:
                    case.learner.train(case.batch, 10, 0, per_weights=weights)
                finally:
                    for handle in handles:
                        handle.remove()
                valid = torch.zeros(2, 5, 1)
                valid[0, 0] = 1
                valid[1, :2] = 1
                importance = torch.ones(2) if weights is None else torch.tensor(weights)
                weighted = valid * importance[:, None, None]
                coefficient = case.args.cds_local_q_l1_coef
                expected_loss = coefficient * 2.0 * weighted.sum() / 3.0
                self.assertAlmostEqual(
                    case.learner.logger.stats["loss"],
                    expected_loss.item(),
                    places=6,
                )
                self.assertEqual(case.learner.logger.stats["td_error_abs"], 0.0)
                expected_grad = (
                    coefficient * weighted / (3.0 * case.args.n_agents * case.args.n_actions)
                ).expand(-1, -1, case.args.n_actions)
                self.assertEqual(len(local_outputs), case.args.n_agents)
                for output in local_outputs:
                    torch.testing.assert_close(output.grad, expected_grad, rtol=1e-6, atol=1e-8)

    def test_attention_reduction_matches_individual_valid_states(self) -> None:
        """Compare masked attention to independent single-state evaluations in float64.

        Returns:
            None: Checks scalar return compatibility, preserved head/agent scaling, exact
                exclusion of invalid states, weighted penalties, unweighted valid entropies,
                gradients through states/Q-keys and finite zero-mask behavior.
        """
        seed_everything(31)
        case = make_case("cds", include_q_values_in_attention_keys=True)
        network = case.learner.mixer.attention_weight.double()
        # Head h has raw score h * (sum of this agent's state features + its Q-value).
        # This supplies a closed-form check of the original head sum and agent mean.
        with torch.no_grad():
            for index, (selector, key) in enumerate(
                zip(network.selector_extractors, network.key_extractors),
                start=1,
            ):
                for parameter in selector.parameters():
                    parameter.zero_()
                selector[0].bias.fill_(1.0)
                selector[2].weight.fill_(index / selector[2].in_features)
                key.weight.fill_(1.0 / network.embed_dim)
        qs = torch.randn(2, 3, 2, dtype=torch.float64, requires_grad=True)
        states = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[[1], [0], [0]], [[1], [1], [0]]], dtype=torch.float64)
        for weights in (None, (0.25, 1.0), (0.0, 0.0)):
            with self.subTest(weights=weights):
                scales = (1.0, 1.0) if weights is None else weights
                penalty = torch.zeros((), dtype=torch.float64)
                entropies = [torch.zeros_like(penalty) for _ in range(network.n_head)]
                for row, step in ((0, 0), (1, 0), (1, 1)):
                    _, _, single_penalty, single_entropies = network(
                        qs[row : row + 1, step : step + 1],
                        states[row : row + 1, step : step + 1],
                        None,
                    )
                    penalty = penalty + scales[row] * single_penalty / 3.0
                    entropies = [a + b / 3.0 for a, b in zip(entropies, single_entropies)]
                _, _, actual, actual_entropies = network(
                    qs,
                    states,
                    None,
                    mask=valid,
                    per_weights=weights,
                )
                self.assertEqual(actual.ndim, 0)
                torch.testing.assert_close(actual, penalty, rtol=1e-12, atol=1e-12)
                for a, b in zip(actual_entropies, entropies):
                    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
                expected_grads = torch.autograd.grad(penalty, (qs, states))
                actual_grads = torch.autograd.grad(actual, (qs, states))
                for a, b in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
                    self.assertEqual(torch.count_nonzero(a[valid.squeeze(-1) == 0]).item(), 0)
        _, _, original, _ = network(qs, states, None)
        base_logits = states.reshape(2, 3, 2, 3).sum(dim=-1) + qs
        legacy_penalty = (
            network.attend_reg_coef
            * sum(index**2 for index in range(1, network.n_head + 1))
            * base_logits.square().mean()
        )
        torch.testing.assert_close(original, legacy_penalty, rtol=1e-12, atol=1e-12)
        _, _, all_valid, _ = network(qs, states, None, mask=torch.ones_like(valid))
        torch.testing.assert_close(original, all_valid, rtol=1e-12, atol=1e-12)
        _, _, empty, empty_entropies = network(qs, states, None, mask=torch.zeros_like(valid))
        self.assertEqual(empty.item(), 0.0)
        self.assertTrue(all(value.item() == 0.0 for value in empty_entropies))


if __name__ == "__main__":
    unittest.main()
