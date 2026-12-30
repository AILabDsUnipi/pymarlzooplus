from __future__ import annotations

import copy
import unittest
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
import torch

from pymarlzooplus.components.buffers.regular_buffer import transition_actions, transition_mask
from tests.helpers.component_helpers import (
    AlgorithmCase,
    assert_nested_equal,
    make_case,
    optimizer_snapshot,
    seed_everything,
    train_case,
)
from tests.runners.test_runners import runner_case

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class TestTruncationMasks(unittest.TestCase):
    """Exercise transition validity through real runners, models, optimizers, and PER.

    The parallel fixture collects two and four transitions with unit rewards. Its
    thread-hosted workers use real pipes and are closed by ``runner_case``. All
    losses are computed by production learners; controlled target predictions in
    the bootstrap test make terminal and truncated targets numerically distinct.
    """

    def _isolate_transition_objective(self, case: AlgorithmCase) -> None:
        """Separate transition masking from other independently audited objectives.

        Args:
            case (AlgorithmCase): Owned fixture whose configuration is changed in place.
                Reward/return normalization is disabled. CDS disables its local-Q L1 and
                attention regularizers here; test_auxiliary_masks covers them. MASER retains its
                default shaping and auxiliary coefficients, MAVEN its discriminator coefficient,
                and ICES its default multi-step TD-lambda return settings.

        Returns:
            None: Real networks and optimizers remain active with the stated settings.
        """
        case.args.standardise_rewards = False
        case.args.standardise_returns = False
        case.args.prioritized_buffer = case.args.name != "magic"
        if case.args.name == "cds":
            case.args.cds_local_q_l1_coef = 0.0
            case.learner.mixer.attention_weight.attend_reg_coef = 0.0

    def _train(
        self,
        case: AlgorithmCase,
        batch: EpisodeBatch,
        weights: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[Dict[str, float], Optional[np.ndarray], List[Tensor]]:
        """Train once and verify finite gradients, parameter changes, and batch ownership.

        Args:
            case (AlgorithmCase): Real learner and its shared live controller.
            batch (EpisodeBatch): CPU episodes including each final observation. Padding
                may follow a shorter episode's final observation within this batch.
            weights (Optional[Tuple[float, ...]]): One PER importance weight per row;
                replay priorities must remain independent of these loss weights.

        Returns:
            Tuple: Scalar logs, detached priorities (None for MAGIC), and cloned primary
            optimizer parameters after the update. Target networks receive no gradients.
        """
        before = [parameter.detach().clone() for parameter in case.learner.params]
        filled = batch["filled"].clone()
        terminated = batch["terminated"].clone()
        # Replay the same policy randomness for padded and individually trimmed input.
        torch.manual_seed(73)
        if case.args.name == "magic":
            priorities = case.learner.train(batch, t_env=10, episode_num=0)
        else:
            priorities = case.learner.train(batch, t_env=10, episode_num=0, per_weights=weights)
            self.assertTrue(all(p.grad is None for p in case.learner.target_mac.parameters()))
            if case.learner.mixer is not None:
                self.assertTrue(all(p.grad is None for p in case.learner.target_mixer.parameters()))
            self.assertEqual(priorities.shape, (batch.batch_size,))
            self.assertTrue(np.isfinite(priorities).all())
        after = [parameter.detach().clone() for parameter in case.learner.params]
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, after)))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in after))
        gradients = [p.grad for p in case.learner.params if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertTrue(any(torch.count_nonzero(gradient).item() for gradient in gradients))
        torch.testing.assert_close(batch["filled"], filled, rtol=0, atol=0)
        torch.testing.assert_close(batch["terminated"], terminated, rtol=0, atol=0)
        stats = {key: float(value) for key, value in case.learner.logger.stats.items()}
        return stats, priorities, after

    def test_parallel_iql_has_six_transitions_and_unit_loss(self) -> None:
        """Reproduce the audited seven-transition failure with actual zero-valued Q networks.

        Returns:
            None: Six real unit-reward transitions produce loss 1 and priority 1 per row,
            despite the shorter truncated row containing an extra filled observation.
        """
        seed_everything()
        with runner_case("iql", parallel=True, time_limit=True) as (case, runner):
            self._isolate_transition_objective(case)
            with torch.no_grad():
                for network in (case.mac, case.learner.target_mac):
                    for parameter in network.parameters():
                        parameter.zero_()
                batch, returns = runner.run()
            self.assertEqual(returns, [2.0, 4.0])
            self.assertEqual(batch["filled"].squeeze(-1).tolist(), [[1, 1, 1, 0, 0], [1] * 5])
            self.assertEqual(int(batch["reward"].sum()), 6)
            self.assertEqual(int(batch["terminated"].sum()), 0)
            stats, priorities, _ = self._train(case, batch)
            self.assertAlmostEqual(stats["loss"], 1.0)
            self.assertAlmostEqual(stats["td_error_abs"], 1.0)
            np.testing.assert_allclose(priorities, [1.0, 1.0])

    def test_bootstrap_and_per_weights_for_mixed_episode_endings(self) -> None:
        """Keep terminal rewards and truncated bootstrap values with ordinary or double Q.

        Returns:
            None: Exact losses and row priorities for every terminal/truncated pairing.
            The target controller supplies Q=2 and gamma=0.5, so a valid nonterminal
            transition targets 2 while a true terminal transition targets 1.
        """
        for double_q in (False, True):
            for endings in ((False, False), (True, True), (True, False), (False, True)):
                for weights in (None, (0.25, 0.75)):
                    with self.subTest(double_q=double_q, terminal=endings, weights=weights):
                        seed_everything()
                        with runner_case("iql", parallel=True, time_limit=True) as (case, runner):
                            self._isolate_transition_objective(case)
                            case.args.double_q = double_q
                            case.args.gamma = 0.5
                            with torch.no_grad():
                                for parameter in case.mac.parameters():
                                    parameter.zero_()
                                batch, _ = runner.run()
                            lengths = (2, 4)
                            for row, (length, terminal) in enumerate(zip(lengths, endings)):
                                batch["terminated"][row, length - 1] = int(terminal)
                            predictions = torch.full(
                                (2, case.args.n_agents, case.args.n_actions), 2.0
                            )
                            with mock.patch.object(
                                case.learner.target_mac, "forward", return_value=predictions
                            ):
                                stats, priorities, _ = self._train(case, batch, weights)
                            scales = (1.0, 1.0) if weights is None else weights
                            expected_loss = sum(
                                scale * (4 * length - 3 * int(terminal))
                                for scale, length, terminal in zip(scales, lengths, endings)
                            ) / sum(lengths)
                            self.assertAlmostEqual(stats["loss"], expected_loss, places=6)
                            np.testing.assert_allclose(
                                priorities,
                                [
                                    2.0 - int(terminal) / length
                                    for length, terminal in zip(lengths, endings)
                                ],
                            )

    def test_transition_actions_preserve_executed_indices(self) -> None:
        """Check that the placeholder cannot hide an invalid executed action.

        Returns:
            None. A terminal action is still visible to validation. Only the
            observation-only slot and later padding get safe lookup indices.
        """
        case = make_case("iql")
        batch = case.batch
        batch["filled"][0, 2:] = 0
        batch["terminated"][0, 0] = 1
        batch["actions"][0] = case.args.n_actions
        actions = transition_actions(batch, transition_mask(batch))
        self.assertTrue((actions[0, 0] == case.args.n_actions).all())
        self.assertTrue((actions[0, 1:] == 0).all())
        self.assertTrue((batch["actions"][0] == case.args.n_actions).all())

    def test_auxiliary_updates_ignore_nontransition_actions(self) -> None:
        """Exercise EMC curiosity and ICES Q-lambda with unindexable placeholders.

        Returns:
            None. Both the short and full episode endpoints can lack recorded
            actions. Model parameters and optimizer histories must agree exactly
            with a clean batch, including ICES intrinsic and EMC curiosity updates.
        """
        for name, options in (("emc", {}), ("ices", {"q_lambda": True})):
            with self.subTest(algorithm=name):
                updates = []
                for poison in (False, True):
                    seed_everything(61)
                    case = make_case(name, **options)
                    batch = case.batch
                    batch["filled"][0, 2:] = 0
                    batch["terminated"][0] = 0
                    if poison:
                        batch["actions"][0, 1:] = case.args.n_actions
                        batch["actions"][1, -1] = -1
                    recorded = batch["actions"].clone()
                    if name == "ices":
                        rewards = case.explorer.get_intrinsic_rewards(batch)
                        self.assertTrue((rewards[0, 1:] == 0).all())
                    train_case(case)
                    self.assertTrue(torch.equal(recorded, batch["actions"]))
                    self.assertTrue(case.learner.optimiser.state)
                    updates.append(optimizer_snapshot(case))
                assert_nested_equal(self, updates[0], updates[1])

    def test_padding_preserves_transition_updates_and_priorities(self) -> None:
        """Compare a collected episode with its own trimmed copy in every affected preset.

        Returns:
            None: Terminal/truncated TD or MAGIC losses, primary optimizer updates, and
            supported PER priorities agree even with out-of-range action placeholders
            after the last transition. Independent normalization and auxiliary issues
            are isolated as documented.
        """
        algorithms = (
            "iql",
            "iql_ns",
            "vdn",
            "vdn_ns",
            "qmix",
            "qmix_ns",
            "updet",
            "qplex",
            "cds",
            "qtran",
            "maser",
            "maven",
            "ices",
            "magic",
        )
        for name in algorithms:
            for terminal in (False, True):
                with self.subTest(algorithm=name, terminal=terminal):
                    seed_everything()
                    with runner_case(name, parallel=True, time_limit=not terminal) as pair:
                        case, runner = pair
                        self._isolate_transition_objective(case)
                        # Clone before rollout so recurrent graphs never enter deepcopy.
                        padded_case = copy.deepcopy(case)
                        trimmed_case = copy.deepcopy(case)
                        with torch.no_grad():
                            batch, _ = runner.run()
                        # Advanced indexing isolates the changed actions from the
                        # clean trimmed reference. Step 2 is the final observation.
                        short = batch[[0], :]
                        short["actions"][:, 2] = case.args.n_actions
                        short["actions"][:, 3:] = -1
                        recorded = short["actions"].clone()
                        padded = self._train(padded_case, short, (0.5,))
                        self.assertTrue(torch.equal(recorded, short["actions"]))
                        trimmed = self._train(trimmed_case, batch[0:1, :3], (0.5,))
                        padded_stats, padded_priorities, padded_parameters = padded
                        trimmed_stats, trimmed_priorities, trimmed_parameters = trimmed
                        keys = ("loss", "td_error_abs")
                        if name == "magic":
                            keys = ("loss", "value_loss", "action_loss", "entropy")
                        elif name == "ices":
                            keys += ("int_loss", "loss_int_c")
                        elif name == "maven":
                            keys += ("discrim_loss",)
                        elif name == "qtran":
                            keys += ("td_loss", "opt_loss", "nopt_loss")
                        for key in keys:
                            self.assertAlmostEqual(
                                padded_stats[key], trimmed_stats[key], places=5, msg=key
                            )
                        if name != "magic":
                            np.testing.assert_allclose(
                                padded_priorities, trimmed_priorities, rtol=1e-5
                            )
                        for left, right in zip(padded_parameters, trimmed_parameters):
                            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
