from __future__ import annotations

import copy
import io
import tempfile
import unittest
from contextlib import contextmanager
from itertools import product
from math import sqrt
from pathlib import Path
from typing import Iterator, List

import numpy as np
import torch

from tests.helpers.component_helpers import (
    AlgorithmCase,
    assert_nested_equal,
    collect_actions,
    learner_units,
    load_modules,
    make_case,
    optimizer_snapshot,
    policy_parameters,
    seed_everything,
    train_case,
)
from tests.images.test_image_observations import image_rollout


(normalization,) = load_modules("components.data_processing.normalization")
STATE_KEYS = ("running_mean", "running_mean_sq", "debiasing_term")
NORMALIZED_CASES = (
    *product(("happo", "mat_dec", "commformer"), ("valuenorm", "popart")),
    ("happo", "valuenorm_per_minibatch"),
)


@contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Temporarily change factory defaults to exercise constructor conversion.

    Args:
        dtype (torch.dtype): Floating-point dtype used by tensor factories.

    Yields:
        None: Restore the previous default even when construction or assertions fail.
    """
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(previous)


class TestPopArtState(unittest.TestCase):
    """Check real moment persistence, conversion, gradients and strict restoration."""

    def test_constructor_statistics_survive_serialization(self) -> None:
        """Preserve mean three through CPU dtype-conversion checkpoint round trips.

        Returns:
            None: All three statistics are persistent non-trainable buffers under
            float32/float64 factory defaults, including per-element moment updates.
            A second update after restoration matches uninterrupted normalization.
        """
        for dtype in (torch.float32, torch.float64):
            for per_element in (False, True):
                with self.subTest(dtype=dtype, per_element=per_element), default_dtype(dtype):
                    source = normalization.PopArt(1, per_element_update=per_element)
                    source(torch.tensor([[2.0], [4.0]]))
                    stream = io.BytesIO()
                    torch.save(source.state_dict(), stream)
                    stream.seek(0)
                    state = torch.load(stream, weights_only=True)
                    self.assertEqual(set(state), set(STATE_KEYS))
                    self.assertEqual(set(dict(source.named_buffers())), set(STATE_KEYS))
                    self.assertEqual(list(source.parameters()), [])
                    self.assertEqual(source.running_mean.dtype, torch.float32)
                    restored = normalization.PopArt(1, per_element_update=per_element)
                    restored.load_state_dict(state)
                    for model in (source, restored):
                        mean, variance = model.running_mean_var()
                        torch.testing.assert_close(mean, torch.tensor([3.0], dtype=torch.float32))
                        torch.testing.assert_close(variance, torch.ones_like(variance))
                        torch.testing.assert_close(
                            model.denormalize(torch.zeros(1, 1)),
                            torch.tensor([[3.0]], dtype=torch.float32),
                        )
                    next_values = torch.tensor([[5.0], [9.0]])
                    torch.testing.assert_close(source(next_values), restored(next_values))
                    assert_nested_equal(self, source.state_dict(), restored.state_dict())
                    self.assertNotEqual(
                        source.running_mean.data_ptr(),
                        restored.running_mean.data_ptr(),
                    )

    def test_input_conversion_follows_current_buffer_dtype(self) -> None:
        """Keep float64 input precision after a module conversion and preserve gradients.

        Returns:
            None: Large exactly represented float64 inputs retain unit variance;
            stale float32 input conversion would lose their low bits and change moments.
            Evaluation freezes moments, NumPy input works, and reset retains registration.
        """
        model = normalization.PopArt(1, beta=0.5).double()
        values = torch.tensor([[16777217.0], [16777219.0]], dtype=torch.float64, requires_grad=True)
        normalized = model(values)
        mean, variance = model.running_mean_var()
        torch.testing.assert_close(mean, torch.tensor([16777218.0], dtype=torch.float64))
        torch.testing.assert_close(variance, torch.ones(1, dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(normalized, torch.tensor([[-1.0], [1.0]], dtype=torch.float64))
        torch.testing.assert_close(model.denormalize(normalized), values, rtol=0, atol=0)
        normalized.sum().backward()
        torch.testing.assert_close(values.grad, torch.ones_like(values), rtol=0, atol=0)
        saved = copy.deepcopy(model.state_dict())
        model(np.array([[7.0], [11.0]], dtype=np.float64), train=False)
        assert_nested_equal(self, model.state_dict(), saved)
        for buffer in model.buffers():
            self.assertFalse(buffer.requires_grad)
            self.assertIsNone(buffer.grad)
        model.float()
        self.assertEqual(model(torch.tensor([[2.0], [4.0]])).dtype, torch.float32)
        model.reset_parameters()
        self.assertEqual(set(model.state_dict()), set(STATE_KEYS))
        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in model.buffers()))

    def test_device_conversion_keeps_registration_without_cuda(self) -> None:
        """Exercise device-changing construction and module movement using meta tensors.

        Returns:
            None: Direct meta construction and CPU-to-meta movement retain all keys
            and device metadata. This checks registration, not CUDA arithmetic.
        """
        for model in (normalization.PopArt(1, device="meta"), normalization.PopArt(1).to("meta")):
            self.assertEqual(set(model.state_dict()), set(STATE_KEYS))
            self.assertEqual(set(dict(model.named_buffers())), set(STATE_KEYS))
            self.assertTrue(all(value.device.type == "meta" for value in model.buffers()))

    def test_empty_and_partial_statistics_are_rejected(self) -> None:
        """Reject absent state even when constructor dtype conversion is necessary.

        Returns:
            None: Empty dictionaries and every individually missing statistic fail
            strict loading instead of silently preserving newly initialized moments.
        """
        with default_dtype(torch.float64):
            model = normalization.PopArt(1)
            complete = {
                "running_mean": torch.zeros(1, dtype=torch.float32),
                "running_mean_sq": torch.zeros(1, dtype=torch.float32),
                "debiasing_term": torch.zeros((), dtype=torch.float32),
            }
            states = [{}] + [
                {key: value for key, value in complete.items() if key != missing}
                for missing in STATE_KEYS
            ]
            for state in states:
                with self.subTest(keys=list(state)):
                    with self.assertRaisesRegex(RuntimeError, "Missing key"):
                        model.load_state_dict(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware is unavailable")
    def test_cuda_construction_movement_and_cpu_restore(self) -> None:
        """Check real GPU statistics and cross-device checkpoint loading when available.

        Returns:
            None: Direct CUDA construction and module movement follow buffer devices
            for Tensor/NumPy inputs, then restore the same moments on CPU.
        """
        target = torch.device("cuda", torch.cuda.current_device())
        for model in (normalization.PopArt(1, device=target), normalization.PopArt(1).to(target)):
            result = model(np.array([[2.0], [4.0]], dtype=np.float32))
            self.assertEqual(result.device, target)
            self.assertEqual(set(model.state_dict()), set(STATE_KEYS))
            stream = io.BytesIO()
            torch.save(model.state_dict(), stream)
            stream.seek(0)
            restored = normalization.PopArt(1)
            restored.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
            torch.testing.assert_close(restored.running_mean_var()[0], torch.tensor([3.0]))
            model.cpu().double()
            output = model.denormalize(torch.zeros(1, 1, device=target))
            self.assertEqual(output.device.type, "cpu")
            self.assertEqual(output.dtype, torch.float64)
            torch.testing.assert_close(output, torch.tensor([[3.0]], dtype=torch.float64))


class TestPopArtLearnerCheckpoints(unittest.TestCase):
    """Check complete affected learner checkpoints with real CPU models and optimizers."""

    def make_value_case(
        self,
        name: str,
        image: bool = False,
        mode: str = "popart",
    ) -> AlgorithmCase:
        """Construct normalized learners with mixed episode endings.

        Args:
            name (str): HAPPO, MAT-DEC or CommFormer configuration name.
            image (bool): Use raw RGB observations and real trainable CNNs.
            mode: ValueNorm or PopArt training and checkpoint convention.

        Returns:
            AlgorithmCase: Two episodes with true termination and time-limit truncation,
            respectively. The truncated endpoint contains its final pre-reset observation.
        """
        seed_everything(67)
        options = dict(
            value_normalization=mode,
            episode_limit=2,
            batch_size_run=2,
            ppo_epochs=5,
            learner_log_interval=1,
        )
        if image:
            case = AlgorithmCase(*image_rollout(name, **options))
        else:
            case = make_case(name, **options)
        case.batch["terminated"][1].zero_()
        return case

    def test_value_losses_and_decoded_predictions(self) -> None:
        """Check each supported mode with a fixed zero critic and known returns.

        Returns:
            None: For returns 8 and 12, half the mean squared error is 52 in raw
            units, 0.5 for either ValueNorm schedule and 13 for PopArt. Only
            ValueNorm changes the decoded prediction with a zero learning rate.
        """
        expected = {
            "none": (52.0, 0.0),
            "valuenorm": (0.5, 10.0),
            "valuenorm_per_minibatch": (0.5, 10.0),
            "popart": (13.0, 0.0),
        }
        cases = (*NORMALIZED_CASES, ("happo", "none"), ("mat_dec", "none"), ("commformer", "none"))
        for name, mode in cases:
            with self.subTest(name=name, mode=mode):
                seed_everything(67)
                case = make_case(
                    name,
                    value_normalization=mode,
                    gamma=0.0,
                    lr=0.0,
                    use_huber_loss=False,
                    ppo_epochs=1,
                    ppo_num_minibatches=1,
                    data_chunk_length=5,
                    learner_log_interval=1,
                )
                units = learner_units(case)
                heads = [
                    unit.critic.v_out if name == "happo" else unit.critic.encoder.head[-1]
                    for unit in units
                ]
                with torch.no_grad():
                    for head in heads:
                        head.weight.zero_()
                        head.bias.zero_()
                collect_actions(case)
                case.batch["reward"][0].fill_(8.0)
                case.batch["reward"][1].fill_(12.0)
                train_case(case)
                loss, prediction = expected[mode]
                metric = "critic_loss" if name == "happo" else "value_loss"
                for unit, head in zip(units, heads):
                    self.assertAlmostEqual(unit.logger.stats[metric], loss, delta=1e-4)
                    decoded = head.bias.detach().reshape(1, 1)
                    if unit.value_normalizer is not None:
                        decoded = unit.value_normalizer.denormalize(decoded)
                    self.assertAlmostEqual(decoded.item(), prediction, places=5)

    def test_happo_target_statistics_for_both_value_loss_branches(self) -> None:
        """Separate the two ValueNorm schedules when the distribution shifts.

        Returns:
            None. The larger clipped loss reveals the first normalized target.
            The ordinary residual reveals whether the same target was reused.
        """
        first = 1 / sqrt(2)
        second = 1 / sqrt(6)
        for mode, target in (("valuenorm", second), ("valuenorm_per_minibatch", first)):
            with self.subTest(mode=mode):
                seed_everything(67)
                case = make_case(
                    "happo",
                    value_normalization=mode,
                    gamma=0.0,
                    lr=0.0,
                    use_huber_loss=False,
                    ppo_clip_epsilon=0.2,
                    ppo_epochs=1,
                    ppo_num_minibatches=1,
                    learner_log_interval=1,
                )
                # With beta=1/2, a prior batch of zeros and a batch of threes
                # have relative weights 1:2. Observing the threes again gives
                # 1:6. The normalized target is sqrt(weight of zeros / weight of threes).
                for unit in learner_units(case):
                    unit.value_normalizer.beta = 0.5
                    unit.value_normalizer(torch.zeros(1, 1))
                    with torch.no_grad():
                        unit.critic.v_out.weight.zero_()
                        unit.critic.v_out.bias.fill_(-1.0)
                collect_actions(case)
                case.batch["reward"].fill_(3.0)
                # Move the prediction from -1 to 0. Clipping anchors it at -0.8.
                with torch.no_grad():
                    for unit in learner_units(case):
                        unit.critic.v_out.bias.zero_()
                train_case(case)
                for unit in learner_units(case):
                    stats = unit.logger.stats
                    self.assertAlmostEqual(stats["critic_loss"], (first + 0.8) ** 2 / 2, places=5)
                    self.assertAlmostEqual(stats["td_error_abs"], target, places=5)

    def test_statistics_follow_reference_minibatches_or_one_popart_update(self) -> None:
        """Verify how often each learner updates moments across repeated PPO epochs.

        Returns:
            None: PopArt counts a rollout once. Only HAPPO's default ValueNorm
            counts each minibatch twice. The other ValueNorm paths count it once.
            Neither padding nor the final observation contributes a target.
        """
        for name, mode in NORMALIZED_CASES:
            with self.subTest(name=name, mode=mode):
                seed_everything(67)
                case = make_case(
                    name,
                    value_normalization=mode,
                    gamma=0.0,
                    ppo_epochs=3,
                    ppo_num_minibatches=2,
                    data_chunk_length=3,
                )
                collect_actions(case)
                case.batch["reward"].fill_(7.0)
                case.batch["filled"][0, 2:] = 0
                case.batch["reward"][0, 1:] = 1000.0
                train_case(case)
                updates = 6  # Three epochs with two minibatches each.
                if mode == "popart":
                    updates = 1
                elif name == "happo" and mode == "valuenorm":
                    updates = 12
                for unit in learner_units(case):
                    norm = unit.value_normalizer
                    self.assertAlmostEqual(
                        norm.debiasing_term.item(),
                        1 - norm.beta**updates,
                        delta=1e-9,
                    )
                    self.assertAlmostEqual(norm.running_mean_var()[0].item(), 7.0, places=5)

    def test_return_updates_preserve_unnormalized_predictions(self) -> None:
        """Isolate PopArt from optimizer changes across several minibatches and epochs.

        Returns:
            None: The original batch and the critic's decoded predictions stay fixed.
        """
        for name in ("mat_dec", "commformer", "happo"):
            with self.subTest(name=name):
                case = self.make_value_case(name)
                collect_actions(case)
                case.batch["reward"].fill_(8.0)
                units = learner_units(case)
                inputs, before = [], []
                for unit in units:
                    head = unit.critic.v_out if name == "happo" else unit.critic.encoder.head[-1]
                    optimizer = unit.critic_optimiser if name == "happo" else unit.optimizer
                    for group in optimizer.param_groups:
                        group["lr"] = 0.0
                    features = torch.randn(4, head.in_features)
                    inputs.append((head, features))
                    before.append(unit.value_normalizer.denormalize(head(features)).detach())
                stored = case.batch["values"].clone()
                train_case(case)
                torch.testing.assert_close(case.batch["values"], stored, rtol=0, atol=0)
                for unit, (head, features), original in zip(units, inputs, before):
                    self.assertGreater(unit.value_normalizer.running_mean.item(), 0.0)
                    updated = unit.value_normalizer.denormalize(head(features))
                    torch.testing.assert_close(updated, original, rtol=1e-4, atol=5e-6)

    def normalizer_paths(self, case: AlgorithmCase, directory: str) -> List[Path]:
        """Locate the existing checkpoint filenames for every owned value normalizer.

        Args:
            case (AlgorithmCase): Components selecting a shared or per-agent checkpoint.
            directory (str): Owned temporary checkpoint directory.

        Returns:
            List[Path]: Required statistics files in learner-unit order.
        """
        root = Path(directory)
        if case.args.name == "happo":
            return [
                root / ("agent_" + str(i)) / "value_normalizer.th"
                for i in range(case.args.n_agents)
            ]
        return [root / "value_normalizer.th"]

    def test_restored_values_and_next_update_match_continuing_learning(self) -> None:
        """Preserve real values, losses, moments and optimizer updates across restoration.

        Returns:
            None: All three algorithms with vector/image observations restore each
            normalizer and resume identically from the same batch and RNG state.
            Actor parameters change with finite gradients in the resumed update.
        """
        for name, mode in NORMALIZED_CASES:
            for image in (False, True):
                with self.subTest(name=name, image=image, mode=mode):
                    source = self.make_value_case(name, image, mode)
                    collect_actions(source)
                    train_case(source)
                    restored = self.make_value_case(name, image, mode)
                    restored.batch = copy.deepcopy(source.batch)
                    with tempfile.TemporaryDirectory() as directory:
                        source.learner.save_models(directory)
                        restored.learner.load_models(directory)
                        for path in self.normalizer_paths(source, directory):
                            state = torch.load(path, weights_only=True)
                            self.assertEqual(set(state), set(STATE_KEYS))
                    for old, new in zip(learner_units(source), learner_units(restored)):
                        assert_nested_equal(
                            self,
                            new.value_normalizer.state_dict(),
                            old.value_normalizer.state_dict(),
                        )
                        probe = torch.tensor([[-1.0], [0.0], [1.0]])
                        torch.testing.assert_close(
                            new.value_normalizer.denormalize(probe),
                            old.value_normalizer.denormalize(probe),
                            rtol=0,
                            atol=0,
                        )
                        torch.testing.assert_close(
                            new.compute_returns(restored.batch),
                            old.compute_returns(source.batch),
                            rtol=0,
                            atol=0,
                        )
                    before = [p.detach().clone() for p in policy_parameters(restored)]
                    seed_everything(71)
                    train_case(source, t_env=20)
                    seed_everything(71)
                    train_case(restored, t_env=20)
                    assert_nested_equal(
                        self,
                        optimizer_snapshot(restored),
                        optimizer_snapshot(source),
                    )
                    parameters = policy_parameters(restored)
                    self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, parameters)))
                    self.assertTrue(all(torch.isfinite(p).all() for p in parameters))
                    gradients = [p.grad for p in parameters if p.grad is not None]
                    self.assertTrue(gradients)
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                    self.assertTrue(any(torch.count_nonzero(g) for g in gradients))
                    for old, new in zip(learner_units(source), learner_units(restored)):
                        assert_nested_equal(
                            self,
                            new.value_normalizer.state_dict(),
                            old.value_normalizer.state_dict(),
                        )
                        self.assertTrue(new.logger.stats)
                        for key, values in new.logger.stats.items():
                            self.assertTrue(torch.isfinite(torch.as_tensor(values)).all())
                            self.assertEqual(values, old.logger.stats[key])

    def test_learners_reject_missing_and_empty_normalizer_files(self) -> None:
        """Require every active normalizer file and its statistics during production load.

        Returns:
            None: Missing files raise FileNotFoundError; empty or partial dictionaries
            raise RuntimeError for MAT-DEC, CommFormer and every HAPPO agent.
        """
        for name, mode in NORMALIZED_CASES:
            with self.subTest(name=name, mode=mode), tempfile.TemporaryDirectory() as directory:
                source = self.make_value_case(name, mode=mode)
                source.learner.save_models(directory)
                for path in self.normalizer_paths(source, directory):
                    original = path.read_bytes()
                    try:
                        path.unlink()
                        restored = self.make_value_case(name, mode=mode)
                        with self.assertRaises(FileNotFoundError):
                            restored.learner.load_models(directory)
                        for state in ({}, {"running_mean": torch.zeros(1)}):
                            torch.save(state, path)
                            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                                restored.learner.load_models(directory)
                    finally:
                        path.write_bytes(original)

    def test_raw_values_require_no_statistics_file(self) -> None:
        """Train and restore all three learners without a value normalizer.

        Returns:
            None: Raw critics learn directly from returns, save no moment buffers,
            and resume with the trained optimizer and weights.
        """
        for name in ("happo", "mat_dec", "commformer"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                seed_everything(67)
                source = make_case(name, value_normalization="none")
                collect_actions(source)
                train_case(source)
                source.learner.save_models(directory)
                for path in self.normalizer_paths(source, directory):
                    self.assertFalse(path.exists())
                restored = make_case(name, value_normalization="none")
                restored.learner.load_models(directory)
                for unit in learner_units(restored):
                    self.assertIsNone(unit.value_normalizer)
                assert_nested_equal(self, optimizer_snapshot(restored), optimizer_snapshot(source))
