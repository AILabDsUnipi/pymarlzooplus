"""Selection, preprocessing, normalization, and episode-memory contracts."""

import copy
import unittest

import numpy as np
import torch

from tests.helpers.component_helpers import (
    assert_nested_equal,
    buffers,
    load_modules,
    seed_everything,
    small_args,
)
from tests.components.test_prioritized_replay import OneHot


selectors, schedules, normalization, memory = load_modules(
    "components.action_selection.selectors",
    "components.action_selection.schedules",
    "components.data_processing.normalization",
    "components.buffers.emc_buffer",
)


class TestSelection(unittest.TestCase):
    def setUp(self):
        seed_everything()

    def test_all_selectors_masked_sampling_and_input_ownership(self) -> None:
        """Check legal actions and input ownership during training and evaluation.

        Returns:
            None. Greedy evaluation takes the highest legal score. HAPPO reports
            the selected action's log probability under the masked policy in both modes.
        """
        self.assertEqual(set(selectors.REGISTRY), {"epsilon_greedy", "soft_policies"})
        scores = torch.tensor([[[100.0, 0.1, 0.9], [0.2, 100.0, 0.8]]]).expand(100, -1, -1)
        available = torch.tensor([[[0, 1, 1], [1, 0, 1]]]).expand(100, -1, -1)
        for name in selectors.REGISTRY:
            for evaluation in (False, True):
                with self.subTest(selector=name, evaluation=evaluation):
                    args = small_args(
                        "happo" if name == "soft_policies" else "qmix",
                        evaluation_epsilon=0,
                        test_greedy=True,
                    )
                    selector = selectors.REGISTRY[name](args)
                    # Even a high-scoring unavailable action must receive no mass.
                    inputs = scores.clone()
                    original = inputs.clone()
                    result = selector.select_action(inputs, available, 0, test_mode=evaluation)
                    actions = result[0] if name == "soft_policies" else result
                    self.assertTrue(available.gather(-1, actions.unsqueeze(-1)).all())
                    torch.testing.assert_close(inputs, original, rtol=0, atol=0)
                    if name == "soft_policies":
                        legal = inputs * available
                        expected = (legal / legal.sum(-1, keepdim=True)).gather(
                            -1, actions.unsqueeze(-1)
                        )
                        torch.testing.assert_close(result[1], expected.squeeze(-1).log())
                    if evaluation:
                        torch.testing.assert_close(actions, torch.full_like(actions, 2))

    def test_greedy_q_selection_leaves_the_random_stream_untouched(self) -> None:
        """Check deterministic Q selection with intrinsic exploration disabled.

        Returns:
            None. Greedy evaluation leaves the next draw unchanged. Positive
            evaluation epsilon samples only the ordinary exploration policy.
        """
        q = torch.tensor([[[9.0, 3.0, 4.0]]]).expand(32, 2, -1)
        available = torch.tensor([[[0, 1, 1]]]).expand_as(q)
        for name in ("qmix", "ices", "maser"):
            with self.subTest(name=name):
                args = small_args(name, evaluation_epsilon=0.0)
                selector = selectors.EpsilonGreedyActionSelector(args)
                before = torch.get_rng_state()
                result = selector.select_action(
                    q, available, 10, test_mode=True, int_agent_inputs=-q, int_ratio=1.0
                )
                torch.testing.assert_close(result, torch.full((32, 2), 2, dtype=torch.long))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

                args.evaluation_epsilon = 0.5
                selector.select_action(q, available, 10, test_mode=True, int_agent_inputs=-q)
                after = torch.get_rng_state()
                torch.set_rng_state(before)
                torch.rand_like(q[:, :, 0])
                torch.distributions.Categorical(available.float()).sample()
                self.assertTrue(torch.equal(after, torch.get_rng_state()))

    def test_maser_uses_its_availability_threshold_before_selection(self) -> None:
        """Check MASER's strict acceptance rule without recursive joint resampling.

        Returns:
            None. Greedy and exploratory choices must both use the same legal
            support. A row without an executable action fails before any draw.
        """
        scores = torch.tensor([[[9.0, 10.0, 3.0], [1.0, 2.0, 9.0]]])
        available = torch.tensor([[[0.0, 0.99, 1.0], [1.0, 0.0, 0.0]]])
        initial = available.clone()
        empty = available.clone()
        empty[:, 1] = 0
        args = small_args("maser", epsilon_start=1.0, evaluation_epsilon=0.0)
        selector = selectors.EpsilonGreedyActionSelector(args)
        for test_mode in (True, False):
            with self.subTest(test_mode=test_mode):
                before = torch.get_rng_state()
                with self.assertRaisesRegex(ValueError, "MASER.*legal action"):
                    selector.select_action(scores, empty, 0, test_mode=test_mode)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                picked = selector.select_action(scores, available, 0, test_mode=test_mode)
                torch.testing.assert_close(picked, torch.tensor([[2, 0]]))
                torch.testing.assert_close(available, initial)

    def test_soft_policies_use_the_masked_distribution_in_both_modes(self) -> None:
        """Compare every selection mode with the same independent categorical policy.

        Returns:
            None. Sampling must preserve the action sequence for a fixed seed.
            Greedy evaluation breaks ties by index and consumes no random draws.
        """
        scores = torch.tensor([[[9.0, 0.3, 0.3], [0.2, 0.6, 9.0]]]).expand(32, -1, -1)
        available = torch.tensor([[[0, 1, 1], [1, 1, 0]]]).expand_as(scores)
        probs = torch.tensor([[[0.0, 0.5, 0.5], [0.25, 0.75, 0.0]]]).expand_as(scores)
        policy = torch.distributions.Categorical(probs)
        for name in ("happo", "mappo"):
            for greedy in (False, True):
                selector = selectors.SoftPoliciesSelector(small_args(name, test_greedy=greedy))
                for test_mode in (False, True):
                    with self.subTest(algorithm=name, greedy=greedy, test_mode=test_mode):
                        before = torch.get_rng_state()
                        if test_mode and greedy:
                            expected = torch.ones(32, 2, dtype=torch.long)
                        else:
                            expected = policy.sample()
                        after = torch.get_rng_state()
                        torch.set_rng_state(before)
                        result = selector.select_action(scores, available, 0, test_mode=test_mode)
                        self.assertTrue(torch.equal(torch.get_rng_state(), after))
                        if name == "happo":
                            actions, logs = result
                            torch.testing.assert_close(logs, policy.log_prob(expected))
                        else:
                            actions = result
                        torch.testing.assert_close(actions, expected)

    def test_ices_intrinsic_selection_and_evaluation_use_distinct_policies(self) -> None:
        """Make the two policies prefer different actions with epsilon disabled.

        Returns:
            None. Training follows the intrinsic policy at probability one and
            evaluation follows the extrinsic policy even with the same inputs.
        """
        args = small_args("ices", epsilon_start=0, epsilon_finish=0, evaluation_epsilon=0)
        selector = selectors.EpsilonGreedyActionSelector(args)
        q = torch.tensor([[[10.0, 0.0, -10.0]]]).expand(32, 2, -1)
        intrinsic = torch.tensor([[[-100.0, 100.0, -100.0]]]).expand_as(q)
        available = torch.ones_like(q)
        actions = selector.select_action(
            q, available, 0, int_agent_inputs=intrinsic, int_ratio=1
        )
        torch.testing.assert_close(actions, torch.ones_like(actions))
        actions = selector.select_action(
            q, available, 0, test_mode=True, int_agent_inputs=intrinsic, int_ratio=1
        )
        torch.testing.assert_close(actions, torch.zeros_like(actions))
        with self.assertRaisesRegex(ValueError, "intrinsic"):
            selector.select_action(q, available, 0)

    def test_ices_mixed_exploration_preserves_draw_order(self) -> None:
        """Reproduce the masked intrinsic and epsilon draws from one RNG state.

        Returns:
            None. The random action overrides either policy. The chosen actions
            and the random state available to the next step must both match.
        """
        args = small_args("ices", epsilon_start=0.3, epsilon_finish=0.3)
        selector = selectors.EpsilonGreedyActionSelector(args)
        scores = torch.tensor([[[9.0, 3.0, 4.0]]]).expand(32, 2, -1)
        logits = torch.tensor([[[9.0, 1.0, 0.0]]]).expand_as(scores)
        available = torch.tensor([[[0, 1, 1]]]).expand_as(scores)
        before = torch.get_rng_state()
        policy = logits.masked_fill(available == 0, -torch.inf).softmax(dim=-1)
        intrinsic = torch.distributions.Categorical(policy).sample()
        random_mask = torch.rand_like(scores[..., 0]) < 0.3
        random_actions = torch.distributions.Categorical(available.float()).sample()
        intrinsic_mask = torch.rand_like(scores[..., 0]) < 0.6
        expected = torch.where(intrinsic_mask, intrinsic, torch.full_like(intrinsic, 2))
        expected = torch.where(random_mask, random_actions, expected)
        after = torch.get_rng_state()

        torch.set_rng_state(before)
        actions = selector.select_action(
            scores, available, 0, int_agent_inputs=logits, int_ratio=0.6
        )
        torch.testing.assert_close(actions, expected)
        self.assertTrue(torch.equal(torch.get_rng_state(), after))

    def test_schedules_end_at_the_floor_and_remain_monotonic(self):
        for mode in ("linear", "exp"):
            schedule = schedules.DecayThenFlatSchedule(1.0, 0.05, 100, decay=mode)
            values = [schedule.eval(t) for t in (0, 10, 50, 100, 1000)]
            self.assertEqual(values[0], 1)
            self.assertAlmostEqual(values[-1], 0.05)
            self.assertAlmostEqual(values[-2], 0.05)
            self.assertTrue(all(left >= right for left, right in zip(values, values[1:])))


class TestNormalization(unittest.TestCase):
    def test_scalar_moments_round_trip_and_reject_wrong_width(self) -> None:
        """A trailing singleton must not change the checkpoint's scalar shape."""
        moments = normalization.RunningMeanStd(epsilon=0)
        moments.update(torch.tensor([[3.0], [5.0]]))
        restored = normalization.RunningMeanStd()
        restored.load_state_dict(moments.state_dict())
        self.assertEqual(restored.mean.shape, torch.Size([]))
        self.assertEqual(restored.mean.item(), 4.0)
        with self.assertRaises(ValueError):
            restored.update(torch.ones(3, 2))
        self.assertEqual(restored.count, 2)

    def test_empty_popart_batch_preserves_moments(self) -> None:
        """Ignore empty batches and reject invalid widths before touching statistics."""
        model = normalization.PopArt(2)
        before = copy.deepcopy(model.state_dict())
        self.assertEqual(model(torch.empty(0, 2)).numel(), 0)
        with self.assertRaises(ValueError):
            model(torch.ones(3, 1))
        assert_nested_equal(self, model.state_dict(), before)
        self.assertTrue(torch.isfinite(model(torch.tensor([[2.0, 3.0]]))).all())


    def test_running_moments_match_population_statistics_across_partitions(self):
        data = torch.tensor([[1.0, 9.0], [3.0, 7.0], [5.0, 5.0], [7.0, 3.0]])
        for chunks in ((data,), (data[:1], data[1:3], data[3:])):
            moments = normalization.RunningMeanStd(epsilon=0, shape=(2,))
            for chunk in chunks:
                moments.update(chunk)
            torch.testing.assert_close(moments.mean, torch.tensor([4.0, 6.0]))
            torch.testing.assert_close(moments.var, torch.tensor([5.0, 5.0]))
            self.assertEqual(moments.count, 4)

    def test_single_sample_normalization_is_finite(self):
        moments = normalization.RunningMeanStd(epsilon=0, shape=(2,))
        moments.update(torch.tensor([[2.0, 5.0]]))
        torch.testing.assert_close(moments.var, torch.zeros(2))
        self.assertTrue(torch.isfinite(moments.mean).all())

    def test_popart_roundtrip_eval_freezes_statistics_and_reset_clears_history(self):
        for per_element in (False, True):
            normalizer = normalization.PopArt(2, beta=0.9, per_element_update=per_element)
            values = torch.tensor([[2.0, -4.0], [6.0, 8.0]], requires_grad=True)
            normalized = normalizer(values)
            torch.testing.assert_close(normalizer.denormalize(normalized), values)
            saved = copy.deepcopy(normalizer.state_dict())
            normalizer(values * 100, train=False)
            assert_nested_equal(self, normalizer.state_dict(), saved)
            normalized.sum().backward()
            self.assertTrue(torch.isfinite(values.grad).all())
            self.assertFalse(any(p.requires_grad for p in normalizer.parameters()))
            normalizer.reset_parameters()
            self.assertEqual(normalizer.debiasing_term.item(), 0)
            torch.testing.assert_close(normalizer.running_mean, torch.zeros(2))


class TestEpisodeStorage(unittest.TestCase):
    def setUp(self):
        seed_everything()
        self.scheme = {
            "obs": {"vshape": 2, "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
            "tag": {"vshape": (1,), "episode_const": True},
        }
        self.groups = {"agents": 2}
        self.preprocess = {"actions": ("actions_onehot", [OneHot(3)])}

    def batch(self, count=2):
        return buffers.EpisodeBatch(self.scheme, self.groups, count, 4, preprocess=self.preprocess)

    def test_update_preprocess_slicing_and_episode_constants(self):
        batch = self.batch()
        actions = torch.tensor([[[1], [2]], [[0], [1]]])
        batch.update({"obs": torch.arange(8).reshape(2, 2, 2), "actions": actions}, ts=1)
        batch.update({"tag": torch.tensor([[7.0], [9.0]])})
        torch.testing.assert_close(
            batch["actions_onehot"][:, 1],
            torch.nn.functional.one_hot(actions.squeeze(-1), 3).float(),
        )
        torch.testing.assert_close(
            batch["filled"][:, :, 0], torch.tensor([[0, 1, 0, 0], [0, 1, 0, 0]])
        )
        subset = batch[[1], 1:3]
        self.assertEqual(subset.batch_size, 1)
        self.assertEqual(subset.max_seq_length, 2)
        torch.testing.assert_close(subset["obs"], batch["obs"][1:2, 1:3])
        torch.testing.assert_close(subset["tag"], torch.tensor([[9.0]]))
        self.assertEqual(batch.max_t_filled().item(), 1)
        batch.to("cpu")
        self.assertEqual(batch["obs"].device.type, "cpu")

    def test_index_metadata_transforms_and_extension(self) -> None:
        """Preserve axes, masks, constants and action preprocessing after selection."""
        batch = self.batch(3)
        batch.update({"tag": [[1], [2], [3]]})
        batch["filled"].fill_(1)
        self.assertEqual(batch[-1].batch_size, 1)
        self.assertEqual(batch[-1]["tag"].item(), 3)
        for selector in (torch.tensor([0, 2]), np.array([True, False, True]), [0, 2]):
            selected = batch[selector, -1]
            self.assertEqual((selected.batch_size, selected.max_seq_length), (2, 1))
            self.assertEqual(selected["tag"].flatten().tolist(), [1.0, 3.0])
            selected.extend({"extra": {"vshape": 1}})
            self.assertTrue(selected["filled"].all())
            self.assertEqual(selected["extra"].sum().item(), 0)
            selected.update({"actions": torch.full((2, 1, 2, 1), 2)})
            self.assertTrue((selected["actions_onehot"].argmax(-1) == 2).all())
        for times in (np.array([3, 1, 0]), torch.tensor([1, 3]), slice(None, None, 2)):
            with self.assertRaises(IndexError):
                batch[:, times]

    def test_uniform_burn_in_and_batch_size_are_independent(self) -> None:
        """Require enough stored episodes for the batch and the optional warm-up.

        Returns:
            None: An omitted or zero threshold permits sampling any available batch.
        """
        for options, ready in (
            ({}, True),
            ({"burn_in_period": 0}, True),
            ({"burn_in_period": 3}, False),
        ):
            with self.subTest(options=options):
                replay = buffers.ReplayBuffer(
                    self.scheme, self.groups, 3, 4, preprocess=self.preprocess, **options
                )
                replay.insert_episode_batch(self.batch(2))
                self.assertEqual(replay.can_sample(1), ready)
                self.assertFalse(replay.can_sample(3))
                replay.insert_episode_batch(self.batch(1))
                self.assertTrue(replay.can_sample(3))

    def test_short_overwrites_clear_uniform_and_prioritized_replay(self) -> None:
        """Replace a full ring slot with one transition and its final observation."""
        per, = load_modules("components.buffers.per_buffer")
        for replay in (
            buffers.ReplayBuffer(self.scheme, self.groups, 1, 4, preprocess=self.preprocess),
            per.PrioritizedReplayBuffer(self.scheme, self.groups, 1, 4, 0.6, self.preprocess),
        ):
            batch = self.batch(1)
            batch["obs"].fill_(10)
            batch["filled"].fill_(1)
            replay.insert_episode_batch(batch)
            replay.insert_episode_batch(batch[:, :2])
            self.assertEqual(replay["filled"].flatten().tolist(), [1, 1, 0, 0])
            self.assertEqual(replay["obs"][:, 2:].count_nonzero().item(), 0)
            self.assertEqual(replay["obs"][:, 1].mean().item(), 10)

    def test_regular_replay_wraparound_retains_complete_episodes(self) -> None:
        """Keep complete episodes when an insertion wraps around the ring.

        Returns:
            None: A full ring contains all three most recent episodes in usable form.
        """
        replay = buffers.ReplayBuffer(
            self.scheme, self.groups, 3, 4, preprocess=self.preprocess, burn_in_period=2
        )
        first, second = self.batch(), self.batch()
        first.update({"tag": [[0], [1]], "obs": torch.zeros(2, 4, 2, 2)})
        second.update({"tag": [[2], [3]], "obs": torch.ones(2, 4, 2, 2)})
        replay.insert_episode_batch(first)
        self.assertFalse(replay.can_sample(3))
        replay.insert_episode_batch(second)
        self.assertEqual(replay.episodes_in_buffer, 3)
        self.assertEqual(replay.buffer_index, 1)
        sample = replay.sample(3)
        self.assertEqual(set(sample["tag"].flatten().tolist()), {1, 2, 3})
        self.assertTrue(sample["filled"].all())

    def test_memory_lookup_keeps_best_return_and_evicts_least_recently_used(self) -> None:
        """Check maximum-return updates and eviction after each index rebuild."""
        store = memory.NearestNeighborMemory(2, 2)
        first, second, third = (np.array(x, dtype=np.float32) for x in ([0, 0], [2, 2], [4, 4]))
        self.assertIsNone(store.peek(first, 0, False))
        store.add(first, 2)
        store.add(second, 4)
        store.update_kdtree()
        self.assertEqual(store.peek(first, 1, True), 2)
        self.assertEqual(store.peek(first, 6, True), 6)
        self.assertEqual(store.knn_value(first, 2), 5)
        store.peek(first, 0, False)
        store.add(third, 10)
        store.update_kdtree()
        self.assertIsNone(store.peek(second, 0, False))
        self.assertEqual(store.peek(first, 0, False), 6)
        self.assertEqual(store.peek(third, 0, False), 10)


if __name__ == "__main__":
    unittest.main()
