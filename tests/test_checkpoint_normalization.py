from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np
import torch

from tests.component_helpers import (
    AlgorithmCase,
    assert_nested_equal,
    collect_actions,
    learner_units,
    load_modules,
    make_case,
    optimizer_snapshot,
    seed_everything,
    train_case,
)

if TYPE_CHECKING:
    from pymarlzooplus.components.data_processing.normalization import RunningMeanStd


(normalization,) = load_modules("components.data_processing.normalization")
ALGORITHMS = (
    "cds",
    "coma",
    "coma_ns",
    "emc",
    "eoi",
    "ia2c",
    "ia2c_ns",
    "ippo",
    "ippo_ns",
    "iql",
    "iql_ns",
    "maa2c",
    "maa2c_ns",
    "maddpg",
    "maddpg_ns",
    "magic",
    "mappo",
    "mappo_ns",
    "qmix",
    "qmix_ns",
    "qplex",
    "updet",
    "vdn",
    "vdn_ns",
)
REWARD_ONLY = ("cds", "emc", "qplex")
Q_PRESETS = ("iql", "iql_ns", "qmix", "qmix_ns", "updet", "vdn", "vdn_ns")
ACTOR_CRITIC = ("coma", "coma_ns", "eoi", "ia2c", "ia2c_ns", "maa2c", "maa2c_ns")
PPO_PRESETS = ("ippo", "ippo_ns", "mappo", "mappo_ns")


class TestCheckpointNormalization(unittest.TestCase):
    """Check required running moments and actual resumed learning across every affected preset."""

    def _case(self, name: str, rewards: bool, returns: bool) -> AlgorithmCase:
        """Construct real models and behavior data with normalization configured at setup.

        Args:
            name: Shipped preset. Off-policy learners also exercise replay priorities.
            rewards: Whether reward moments must be saved and loaded.
            returns: Whether return moments must be saved and loaded.

        Returns:
            AlgorithmCase: CPU learner, models, optimizers and a complete behavior batch.
        """
        seed_everything()
        case = make_case(
            name,
            standardise_rewards=rewards,
            standardise_returns=returns,
            prioritized_buffer=name in Q_PRESETS + REWARD_ONLY + ("maddpg", "maddpg_ns"),
        )
        collect_actions(case)
        return case

    def _normalizers(self, case: AlgorithmCase) -> Dict[str, RunningMeanStd]:
        """Enumerate enabled normalization state through declared configuration fields.

        Args:
            case: Real learner whose constructor has applied the requested profile.

        Returns:
            Dict: Required relative filenames and their owned normalizers, including EMC's
            independent curiosity reward history. Disabled normalizers are not accessed.
        """
        result = {}
        if case.args.standardise_rewards:
            result["reward_normalization.th"] = case.learner.rew_ms
            if case.args.name == "emc":
                result["curiosity/reward_normalization.th"] = case.learner.vdn_learner.rew_ms
        if case.args.standardise_returns:
            result["return_normalization.th"] = case.learner.ret_ms
        return result

    def _match_loader_targets(self, case: AlgorithmCase) -> None:
        """Align targets with the existing loader's synchronization policy before comparison.

        Args:
            case: Trained learner about to be checkpointed. These explicit copies isolate
                normalization from the existing choice to reconstruct some targets from
                online weights. EMC's separately saved auxiliary target mixer is retained.

        Returns:
            None: Copies only target networks; online models, optimizers and moments stay intact.
        """
        learner = case.learner
        name = case.args.name
        if name in Q_PRESETS + ("maddpg", "maddpg_ns"):
            learner._update_targets_hard()
        elif name in ACTOR_CRITIC + PPO_PRESETS:
            learner.target_critic.load_state_dict(learner.critic.state_dict())
        elif name in ("cds", "qplex", "emc"):
            learner.target_mac.load_state(learner.mac)
            learner.target_mixer.load_state_dict(learner.mixer.state_dict())
            if name == "cds":
                # The explorer loader also initializes delayed predictors from online weights.
                learner.explorer.update_targets()
            if name == "emc":
                auxiliary = learner.vdn_learner
                auxiliary.target_mac.load_state(auxiliary.mac)
                auxiliary.soft_target_mac.load_state(auxiliary.mac)

    def _update(self, case: AlgorithmCase) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
        """Run real optimizer steps with fixed randomness and fresh numerical loss logs.

        Args:
            case: Learner and behavior batch. EMC receives real episodic memory through
                the existing fixture; targets and rewards are not mocked.

        Returns:
            Tuple: Finite loss statistics and replay priorities when supported. Every core
            optimizer group must change parameters without introducing nonfinite values.
        """
        before = optimizer_snapshot(case)
        for unit in learner_units(case):
            unit.log_stats_t = -case.args.learner_log_interval - 1
        seed_everything(73)
        priorities = train_case(case, t_env=11)
        after = optimizer_snapshot(case)
        for key in before:
            self.assertTrue(
                any(
                    not torch.equal(left, right)
                    for left, right in zip(before[key]["parameters"], after[key]["parameters"])
                ),
                key,
            )
            self.assertTrue(all(torch.isfinite(value).all() for value in after[key]["parameters"]))
        losses = {
            key: float(value) for key, value in case.learner.logger.stats.items() if "loss" in key
        }
        self.assertTrue(losses)
        self.assertTrue(all(np.isfinite(value) for value in losses.values()))
        if priorities is not None:
            self.assertEqual(priorities.shape, (case.batch.batch_size,))
            self.assertTrue(np.isfinite(priorities).all())
        return losses, priorities

    def _assert_moments_equal(self, actual: AlgorithmCase, expected: AlgorithmCase) -> None:
        """Compare every enabled mean, population variance and effective sample count exactly.

        Args:
            actual: Freshly restored or subsequently updated learner.
            expected: Corresponding continuing learner with the same configured feature axes.

        Returns:
            None: Asserts equal state, correct device and independent tensor ownership.
        """
        actual_moments = self._normalizers(actual)
        expected_moments = self._normalizers(expected)
        self.assertEqual(actual_moments.keys(), expected_moments.keys())
        for filename, wanted in expected_moments.items():
            found = actual_moments[filename]
            torch.testing.assert_close(found.mean, wanted.mean, rtol=0, atol=0)
            torch.testing.assert_close(found.var, wanted.var, rtol=0, atol=0)
            self.assertEqual(found.count, wanted.count)
            self.assertEqual(found.mean.device, wanted.mean.device)
            self.assertNotEqual(found.mean.data_ptr(), wanted.mean.data_ptr())
            self.assertNotEqual(found.var.data_ptr(), wanted.var.data_ptr())
            self.assertFalse(found.mean.requires_grad)
            self.assertFalse(found.var.requires_grad)

    def test_all_profiles_restore_moments_and_preserve_next_update(self) -> None:
        """Round-trip trained state and compare the next real update for all affected presets.

        Returns:
            None: Reward-only, return-only and combined profiles restore exact moments and
            optimizer state. With matched targets, batch and RNG, subsequent losses, weights,
            optimizer moments and PER priorities agree. EMC's two histories remain separate.
            PPO's separately missing old-policy restoration is controlled explicitly here;
            this test does not certify complete training-state resumption for that learner.
        """
        for name in ALGORITHMS:
            profiles = (
                ((True, False),)
                if name in REWARD_ONLY
                else ((True, False), (False, True), (True, True))
            )
            for rewards, returns in profiles:
                with self.subTest(name=name, rewards=rewards, returns=returns):
                    case = self._case(name, rewards, returns)
                    if name == "emc":
                        case.learner.vdn_learner.rew_ms.update(torch.tensor([[3.0], [9.0]]))
                    self._update(case)
                    self._match_loader_targets(case)
                    # ---------------- Checkpoint round trip ---------------- #
                    expected = optimizer_snapshot(case)
                    restored = self._case(name, rewards, returns)
                    restored.batch = copy.deepcopy(case.batch)
                    with tempfile.TemporaryDirectory() as directory:
                        case.learner.save_models(directory)
                        restored.learner.load_models(directory)
                        self._assert_moments_equal(restored, case)
                        for filename in self._normalizers(case):
                            self.assertTrue((Path(directory) / filename).is_file())
                    assert_nested_equal(self, optimizer_snapshot(restored), expected)
                    # -------------- End Checkpoint round trip -------------- #

                    # ---------------- Resumed optimizer update ---------------- #
                    if name in PPO_PRESETS:
                        # Isolate normalization from the independently missing old-policy load.
                        restored.learner.old_mac.load_state(case.learner.old_mac)
                    first = self._update(case)
                    second = self._update(restored)
                    self.assertEqual(first[0].keys(), second[0].keys())
                    for key in first[0]:
                        self.assertAlmostEqual(first[0][key], second[0][key], places=6)
                    if first[1] is not None:
                        np.testing.assert_allclose(first[1], second[1], rtol=1e-6, atol=1e-7)
                    self._assert_moments_equal(restored, case)
                    assert_nested_equal(
                        self, optimizer_snapshot(restored), optimizer_snapshot(case)
                    )
                    # -------------- End Resumed optimizer update -------------- #

    def test_disabled_normalization_needs_no_state_files(self) -> None:
        """Keep the explicit no-normalization profile independent of normalization checkpoints.

        Returns:
            None: Every affected preset saves and reloads its models without normalization files.
        """
        for name in ALGORITHMS:
            with self.subTest(name=name):
                case = self._case(name, False, False)
                expected = optimizer_snapshot(case)
                restored = self._case(name, False, False)
                with tempfile.TemporaryDirectory() as directory:
                    case.learner.save_models(directory)
                    self.assertEqual(list(Path(directory).rglob("*normalization.th")), [])
                    restored.learner.load_models(directory)
                assert_nested_equal(self, optimizer_snapshot(restored), expected)

    def test_enabled_normalization_requires_every_state_file(self) -> None:
        """Reject missing normalization state instead of resuming with new statistics.

        Returns:
            None: Removing either main or EMC auxiliary moments causes FileNotFoundError.
            Checkpoint model and optimizer files remain available throughout each test.
        """
        for name in ALGORITHMS:
            case = self._case(name, True, name not in REWARD_ONLY)
            for filename in self._normalizers(case):
                with self.subTest(name=name, missing=filename):
                    restored = self._case(name, True, name not in REWARD_ONLY)
                    with tempfile.TemporaryDirectory() as directory:
                        case.learner.save_models(directory)
                        missing = Path(directory) / filename
                        self.assertTrue(missing.is_file())
                        missing.unlink()
                        with self.assertRaises(FileNotFoundError):
                            restored.learner.load_models(directory)

    def test_emc_requires_the_auxiliary_checkpoint_directory(self) -> None:
        """Reject an EMC checkpoint with main state but no auxiliary normalization history.

        Returns:
            None: Having all main learner files cannot silently bypass curiosity restoration.
        """
        case = self._case("emc", True, False)
        restored = self._case("emc", True, False)
        with tempfile.TemporaryDirectory() as directory:
            complete = Path(directory) / "complete"
            incomplete = Path(directory) / "incomplete"
            complete.mkdir()
            incomplete.mkdir()
            case.learner.save_models(str(complete))
            for path in complete.iterdir():
                if path.is_file():
                    (incomplete / path.name).write_bytes(path.read_bytes())
            with self.assertRaises(FileNotFoundError):
                restored.learner.load_models(str(incomplete))

    def test_learner_rejects_malformed_normalization_files(self) -> None:
        """Exercise schema and feature checks through actual serialized learner checkpoints.

        Returns:
            None: Required files with incomplete, nonfinite or mismatched state are rejected
            rather than accepted as an initialized normalizer or a broadcastable feature shape.
        """
        case = self._case("iql", True, True)
        for state in (
            {"mean": torch.zeros(2), "var": torch.ones(2)},
            {"mean": torch.zeros(1), "var": torch.ones(1), "count": 2.0},
            {"mean": torch.zeros(2), "var": torch.full((2,), float("nan")), "count": 2.0},
        ):
            with self.subTest(state=state):
                restored = self._case("iql", True, True)
                with tempfile.TemporaryDirectory() as directory:
                    case.learner.save_models(directory)
                    torch.save(state, Path(directory) / "return_normalization.th")
                    with self.assertRaises(ValueError):
                        restored.learner.load_models(directory)

    def test_invalid_checkpoint_moments_fail_without_partial_mutation(self) -> None:
        """Validate complete finite state and feature dimensions before changing live moments.

        Returns:
            None: Missing fields, wrong feature dimensions, nonfinite moments, negative variance
            and invalid counts are rejected. The previously valid normalizer remains intact.
        """
        moments = normalization.RunningMeanStd(shape=(2,))
        moments.update(torch.tensor([[1.0, 3.0], [5.0, 9.0]]))
        valid = {"mean": moments.mean.clone(), "var": moments.var.clone(), "count": moments.count}
        bad_states = (
            {"mean": valid["mean"], "var": valid["var"]},
            dict(valid, mean=torch.zeros(1)),
            dict(valid, var=torch.ones(1)),
            dict(valid, mean=torch.tensor([float("nan"), 0.0])),
            dict(valid, var=torch.tensor([1.0, float("inf")])),
            dict(valid, var=torch.tensor([-1.0, 1.0])),
            dict(valid, mean=torch.zeros(2, dtype=torch.long)),
            dict(valid, count=-1.0),
            dict(valid, count=float("nan")),
            dict(valid, count=True),
        )
        for state in bad_states:
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    moments.load_state_dict(state)
                torch.testing.assert_close(moments.mean, valid["mean"], rtol=0, atol=0)
                torch.testing.assert_close(moments.var, valid["var"], rtol=0, atol=0)
                self.assertEqual(moments.count, valid["count"])

    def test_state_preserves_precision_device_and_gradient_ownership(self) -> None:
        """Persist independent detached tensors and restore the saved floating-point precision.

        Returns:
            None: A float64 round trip retains exact moments and subsequent updates. Loading
            follows the destination device; a meta destination checks transfer without CUDA.
            Neither saved nor loaded tensors alias the source's mutable running state.
        """
        source = normalization.RunningMeanStd(epsilon=0, shape=(2,))
        source.update(
            torch.tensor([[1.0, 10.0], [3.0, 14.0]], dtype=torch.float64, requires_grad=True)
        )
        state = source.state_dict()
        self.assertFalse(state["mean"].requires_grad)
        self.assertFalse(state["var"].requires_grad)
        self.assertNotEqual(state["mean"].data_ptr(), source.mean.data_ptr())
        self.assertNotEqual(state["var"].data_ptr(), source.var.data_ptr())
        restored = normalization.RunningMeanStd(shape=(2,))
        restored.load_state_dict(state)
        torch.testing.assert_close(restored.mean, source.mean, rtol=0, atol=0)
        torch.testing.assert_close(restored.var, source.var, rtol=0, atol=0)
        self.assertEqual(restored.count, source.count)
        self.assertNotEqual(restored.mean.data_ptr(), state["mean"].data_ptr())
        self.assertNotEqual(restored.var.data_ptr(), state["var"].data_ptr())
        with torch.no_grad():
            values = torch.tensor([[5.0, 18.0]], dtype=torch.float64)
            source.update(values)
            restored.update(values)
        torch.testing.assert_close(restored.mean, source.mean, rtol=0, atol=0)
        torch.testing.assert_close(restored.var, source.var, rtol=0, atol=0)
        self.assertEqual(restored.count, source.count)
        self.assertEqual(state["count"], 2)
        torch.testing.assert_close(state["mean"], torch.tensor([2.0, 12.0]).double())
        destination = normalization.RunningMeanStd(shape=(2,), device="meta")
        destination.load_state_dict(state)
        self.assertEqual(destination.mean.device.type, "meta")
        self.assertEqual(destination.var.device.type, "meta")
        self.assertEqual(destination.mean.dtype, torch.float64)
        fresh = normalization.RunningMeanStd(epsilon=0, shape=(2,))
        restored.load_state_dict(fresh.state_dict())
        self.assertEqual(restored.count, 0)
        torch.testing.assert_close(restored.mean, fresh.mean)
        torch.testing.assert_close(restored.var, fresh.var)
