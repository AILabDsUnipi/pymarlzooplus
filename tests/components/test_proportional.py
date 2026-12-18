from __future__ import annotations

import importlib
import math
import random
import types
import unittest
from collections import Counter
from types import SimpleNamespace
from pathlib import Path

from tests.helpers.import_helpers import isolated_project_imports

ROOT = Path(__file__).resolve().parents[2]
packages = {}
for name in ["pymarlzooplus", "pymarlzooplus.components"]:
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
    packages[name] = package
with isolated_project_imports(packages):
    per_buffer = importlib.import_module("pymarlzooplus.components.buffers.per_buffer")
    Experience = per_buffer.Experience
    SumTree = per_buffer.SumTree


class TestProportionalReplay(unittest.TestCase):
    """Verify proportional replay distributions, importance weights, and sum-tree edge cases."""

    def setUp(self) -> None:
        """Seed replay sampling so the statistical checks are reproducible.

        Returns:
            None: No value is returned.
        """
        random.seed(41)

    def test_replay_flag_requires_boolean_dispatch(self) -> None:
        """Reject numeric lookalikes before the registry and sample unpacking disagree."""
        for flag in (1, 0, "true", None):
            args = SimpleNamespace(prioritized_buffer=flag)
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "boolean"):
                per_buffer.validate_replay_config(args, object)

    def test_sampling_preserves_priorities(self) -> None:
        """Verify sampling preserves priorities.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for alpha in [0, 0.6, 1]:
            replay = Experience(7, alpha)
            for value in [0, 1, 3, 5, 20, 50, 100]:
                replay.add(value)
            before = list(replay.tree.tree)
            for _ in range(100):
                indices, weights = replay.select(4, beta=0.4)
                self.assertTrue(all(0 <= i < 7 for i in indices))
                self.assertTrue(all(0 < w <= 1 for w in weights))
            self.assertEqual(before, replay.tree.tree)

    def test_alpha_zero_is_uniform_without_duplicates(self) -> None:
        """Verify alpha zero is uniform without duplicates.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        replay = Experience(7, alpha=0)
        for value in [0, 0, 1, 4, 20, 100, 1000]:
            replay.add(value)
        counts = Counter()
        for _ in range(10000):
            indices, weights = replay.select(3, beta=1)
            self.assertEqual(len(set(indices)), 3)
            self.assertEqual(weights, [1, 1, 1])
            counts.update(indices)
        for count in counts.values():
            self.assertLess(abs(count / 30000 - 1 / 7), 0.01)

    def test_distribution_and_normalized_importance_weights(self) -> None:
        """Verify distribution and normalized importance weights.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        replay = Experience(3, alpha=1)
        for value in [1, 2, 7]:
            replay.add(value)
        counts = Counter()
        corrected = [0.0, 0.0, 0.0]
        for _ in range(12000):
            indices, weights = replay.select(3, beta=1)
            counts.update(indices)
            for i, weight in zip(indices, weights):
                self.assertAlmostEqual(weight, 1 / [1, 2, 7][i])
                corrected[i] += weight
        for i, probability in enumerate([0.1, 0.2, 0.7]):
            self.assertLess(abs(counts[i] / 36000 - probability), 0.01)
            self.assertLess(abs(corrected[i] / sum(corrected) - 1 / 3), 0.02)
        self.assertEqual(replay.select(3, beta=0)[1], [1, 1, 1])

    def test_duplicate_updates_are_order_independent(self) -> None:
        """Verify duplicate updates are order independent.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        replay = Experience(3, alpha=0.6)
        for _ in range(3):
            replay.add()
        replay.priority_update([1, 1], [2, 8])
        self.assertAlmostEqual(replay.tree.get_val(1), 8**0.6)
        replay.priority_update([1, 1], [8, 2])
        self.assertAlmostEqual(replay.tree.get_val(1), 8**0.6)

    def test_zero_priorities_and_new_episode_priority(self) -> None:
        """Verify zero priorities and new episode priority.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        replay = Experience(3, alpha=0.6)
        replay.add(0)
        replay.add(20)
        replay.add()
        self.assertGreater(replay.tree.get_val(0), 0)
        self.assertEqual(replay.tree.get_val(1), replay.tree.get_val(2))
        replay.priority_update([0, 1, 2], [0, 0, 0])
        self.assertTrue(all(math.isfinite(w) for w in replay.select(3, beta=1)[1]))

    def test_rejects_invalid_priorities_without_partial_updates(self) -> None:
        """Verify rejects invalid priorities without partial updates.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        replay = Experience(3)
        for _ in range(3):
            replay.add()
        before = list(replay.tree.tree)
        for priorities in [[1, -1], [1, float("nan")], [1, float("inf")], [1]]:
            with self.assertRaises((ValueError, TypeError)):
                replay.priority_update([0, 1], priorities)
            self.assertEqual(replay.tree.tree, before)
        with self.assertRaises((TypeError, ValueError)):
            replay.priority_update([0], [[1, 2]])
        for alpha in [-1, 2, float("nan")]:
            with self.assertRaises(ValueError):
                Experience(3, alpha)
        with self.assertRaises(ValueError):
            replay.select(1, beta=2)

    def test_tree_boundaries_zero_leaves_and_wraparound(self) -> None:
        """Verify tree boundaries zero leaves and wraparound.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for capacity in [1, 3, 8, 13]:
            tree = SumTree(capacity)
            for _ in range(capacity * 3 + 1):
                tree.add(1)
            self.assertEqual(tree.filled_size(), capacity)
            self.assertEqual(tree.tree[0], capacity)
            self.assertTrue(0 <= tree.find(0)[1] < capacity)
            self.assertTrue(0 <= tree.find(1)[1] < capacity)
        tree = SumTree(5)
        for value in [0, 0, 2, 0, 0]:
            tree.add(value)
        self.assertEqual(tree.find(0)[1], 2)
        self.assertEqual(tree.find(1)[1], 2)
        tree.val_update(2, 0)
        with self.assertRaises(ValueError):
            tree.find(0)


if __name__ == "__main__":
    unittest.main()
