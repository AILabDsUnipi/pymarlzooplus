from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Sequence, Tuple
from unittest import mock

import numpy as np
import torch

from tests.components.test_prioritized_replay import (
    MEMORY_UPDATE,
    EpisodicMemoryBuffer,
    buffers,
    config,
    make_data,
    make_learner,
)
from tests.helpers.component_helpers import seed_everything

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


def collection(
    rewards: Sequence[Sequence[float]],
    terminals: Sequence[bool],
    max_seq_length: Optional[int] = None,
    state_shape: Tuple[int, ...] = (2,),
) -> Tuple[SimpleNamespace, EpisodeBatch, EpisodicMemoryBuffer]:
    """Build a real collection batch with distinct states and filled final observations.

    Args:
        rewards: Actual transition rewards for each episode, excluding padding.
        terminals: Whether each final transition truly terminates, rather than truncates.
        max_seq_length: Storage length including the final observation; defaults to
            the longest episode plus one observation.
        state_shape: Shape of one vector or raw-image state before projection.

    Returns:
        Tuple[SimpleNamespace, EpisodeBatch, EpisodicMemoryBuffer]: EMC settings,
            CPU collection batch, and an empty memory with the production projection.
    """
    length = max_seq_length or max(map(len, rewards)) + 1
    args = SimpleNamespace(name="emc", gamma=0.5, emdqn_buffer_size=64, emdqn_latent_dim=3)
    scheme = {
        "state": {"vshape": state_shape},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    batch = buffers.EpisodeBatch(scheme, {"agents": 2}, len(rewards), length)
    states = torch.arange(batch["state"].numel(), dtype=torch.float32) + 1
    batch["state"][:] = states.reshape(batch["state"].shape)
    for row, values in enumerate(rewards):
        steps = len(values)
        batch["reward"][row, :steps, 0] = torch.tensor(values)
        batch["filled"][row, : steps + 1] = 1
        if terminals[row] and steps:
            batch["terminated"][row, steps - 1] = 1
    return args, batch, EpisodicMemoryBuffer(args, scheme)


def key(memory: EpisodicMemoryBuffer, batch: EpisodeBatch, row: int, step: int) -> np.ndarray:
    """Project a stored state without retaining a tensor gradient or device reference.

    Args:
        memory: Memory owning the fixed Gaussian projection.
        batch: Collection containing vector or raw-image states.
        row: Episode index.
        step: Observation index, including final observations.

    Returns:
        np.ndarray: Projected key with the configured latent width.
    """
    return np.dot(memory.random_projection, batch["state"][row, step].detach().cpu().flatten())


class TestEMCMemory(unittest.TestCase):
    """Exercise complete collection batches, episode boundaries, and delayed index refreshes."""

    def test_normalize_the_winning_suffix_with_current_statistics(self) -> None:
        """Center every remaining reward at lookup, including after a change of moments."""
        _, batch, memory = collection([[1, 3, 5]], [True])
        memory.update_ec(batch)
        memory.update_kdtree()
        for mean, std in ((0.0, 1.0), (2.0, 3.0), (8.0, 0.25)):
            actual = memory.ec_buffer.peek(
                key(memory, batch, 0, 1),
                None,
                False,
                reward_mean=mean,
                reward_std=std,
            )
            self.assertAlmostEqual(actual, ((3 - mean) + 0.5 * (5 - mean)) / std)

    def test_successor_lookup_batches_transfers_and_skips_padding(self) -> None:
        """Look up valid next states in one batch, preserving memory semantics.

        Returns:
            None. A truncated final observation misses, a terminal successor hits
            with zero return, and neither padding nor GPU scalar checks reach memory.
        """
        _, batch, memory = collection([[1, 3, 5], [2, 4]], [True, False], state_shape=(1, 2, 2))
        memory.update_ec(batch)
        memory.update_kdtree()
        mask = batch["filled"][:, 1:]
        states = batch["state"][:, 1:].requires_grad_()
        original_cpu = torch.Tensor.cpu
        transfers = []

        def record_cpu(tensor: torch.Tensor) -> torch.Tensor:
            """Count host transfers during the lookup.

            Args:
                tensor: The full batch or a slice about to move to CPU.

            Returns:
                CPU tensor with the original dtype and dimensions.
            """
            transfers.append(tensor.shape[:2])
            return original_cpu(tensor)

        with mock.patch.object(torch.Tensor, "cpu", record_cpu), mock.patch.object(
            torch.Tensor, "__bool__", side_effect=AssertionError("scalar device read")
        ):
            values, hits = memory.lookup_successors(states, mask, reward_mean=2.0, reward_std=2.0)
        self.assertEqual(transfers, [mask.shape[:2], mask.shape[:2]])
        self.assertEqual(memory.lookup_count, 5)
        self.assertEqual(memory.qec_found, 4)
        np.testing.assert_array_equal(hits[..., 0], [[True, True, True], [True, False, False]])
        np.testing.assert_allclose(values[..., 0], [[1.25, 1.5, 0], [1, 0, 0]])

    def test_neighbors_follow_insertions_and_eviction(self) -> None:
        """Check live keys after both growth and replacement of a previously indexed slot."""
        _, _, memory = collection([[1]], [True])
        store = type(memory.ec_buffer)(2, 1, "test")
        store.add(np.array([0]), 3)
        store.update_kdtree()
        store.add(np.array([10]), 7)
        self.assertEqual(store.knn_value(np.array([0]), 2), 5)
        store.peek(np.array([10]), None, False)
        store.add(np.array([30]), 9)
        self.assertEqual(store.knn_value(np.array([0]), 1), 7)


    def test_complete_batch_keeps_independent_episode_returns(self) -> None:
        """Feed one unsliced batch through run.py's production memory-update block.

        Returns:
            None: Every episode's states have their own analytically known returns.
        """
        args, batch, memory = collection([[1, 2], [4, 8, 16], [3]], [True] * 3, 5)
        with mock.patch.object(memory, "update_kdtree", wraps=memory.update_kdtree) as rebuild:
            MEMORY_UPDATE(args, memory, batch)
            rebuild.assert_not_called()
        memory.update_kdtree()
        self.assertEqual(memory.ec_buffer.curr_capacity, 9)
        for row, returns in enumerate(([2, 2, 0], [12, 16, 16, 0], [3, 0])):
            for step, expected in enumerate(returns):
                with self.subTest(row=row, step=step):
                    self.assertEqual(
                        memory.peek(key(memory, batch, row, step), None, False), expected
                    )

    def test_padding_and_final_observation_rewards_never_enter_memory(self) -> None:
        """Ignore nonfinite padding and the unused reward slot at a final observation.

        Returns:
            None: Extra storage cannot alter returns, keys, or the number of entries.
        """
        _, batch, memory = collection([[1, 2], [3, 4, 8]], [True, False], 7)
        for row, length in enumerate((2, 3)):
            batch["reward"][row, length:] = float("nan")
            batch["state"][row, length + 1:] = float("nan")
        memory.update_ec(batch)
        memory.update_kdtree()
        self.assertEqual(memory.ec_buffer.curr_capacity, 6)
        for row, returns in enumerate(([2, 2, 0], [7, 8, 8])):
            for step, expected in enumerate(returns):
                self.assertEqual(memory.peek(key(memory, batch, row, step), None, False), expected)
        self.assertTrue(np.isfinite(memory.ec_buffer.states[:6]).all())
        self.assertTrue(np.isfinite(memory.ec_buffer.q_values_decay[:6]).all())
        self.assertIsNone(memory.peek(key(memory, batch, 1, 3), None, False))

    def test_terminal_stops_returns_but_truncation_does_not_invent_final_value(self) -> None:
        """Stop at true termination and retain only observed rewards at a time limit.

        Returns:
            None: Later filled slots cannot cross a terminal boundary; the truncated
            final state has no fabricated zero-valued entry.
        """
        _, batch, memory = collection([[1, 2, 100], [-2, -4]], [False, False], 5)
        batch["terminated"][0, 1] = 1
        memory.update_ec(batch)
        memory.update_kdtree()
        self.assertEqual(memory.ec_buffer.curr_capacity, 5)
        for row, returns in enumerate(([2, 2, 0], [-4, -4])):
            for step, expected in enumerate(returns):
                self.assertEqual(memory.peek(key(memory, batch, row, step), None, False), expected)
        self.assertIsNone(memory.peek(key(memory, batch, 0, 3), None, False))
        self.assertIsNone(memory.peek(key(memory, batch, 1, 2), None, False))

    def test_repeated_states_keep_maximum_before_and_after_index_refresh(self) -> None:
        """Coalesce repeated keys across episodes and collections before publishing the index.

        Returns:
            None: Return order does not change the maximum or create duplicate entries.
        """
        for values in ((2, 7), (7, 2), (-2, -7), (-7, -2)):
            with self.subTest(values=values):
                _, batch, memory = collection([[values[0]], [values[1]]], [True, True])
                batch["state"][1] = batch["state"][0]
                memory.update_ec(batch)
                memory.update_ec(batch)
                self.assertEqual(memory.ec_buffer.curr_capacity, 2)
                projected = key(memory, batch, 0, 0)
                self.assertIsNone(memory.peek(projected, None, False))
                memory.update_kdtree()
                self.assertEqual(memory.peek(projected, None, False), max(values))
                batch["reward"][:, 0] = 9
                memory.update_ec(batch)
                batch["reward"][:, 0] = -20
                memory.update_ec(batch)
                self.assertEqual(memory.ec_buffer.curr_capacity, 2)
                self.assertEqual(memory.peek(projected, None, False), 9)

    def test_pending_entries_follow_lru_eviction(self) -> None:
        """Discard an evicted key's pending lookup so it cannot modify a replacement row.

        Returns:
            None: Pending writes retain maxima without changing read-index visibility.
        """
        _, _, memory = collection([[1]], [True])
        store = type(memory.ec_buffer)(2, 2, "test")
        first, second, third = (
            np.array(value, dtype=np.float32) for value in ([1, 1], [2, 2], [3, 3])
        )
        store.add(first, 2)
        store.add(second, 4)
        self.assertEqual(store.peek(first, 7, True), 7)
        store.add(third, 10)
        self.assertIsNone(store.peek(second, 100, True))
        self.assertEqual(store.peek(third, 1, True), 10)
        self.assertIsNone(store.peek(third, None, False))
        store.update_kdtree()
        self.assertEqual(store.peek(first, None, False), 7)
        self.assertEqual(store.peek(third, None, False), 10)
        self.assertIsNone(store.peek(second, None, False))
        # New entries must also be coalesced while an older read tree exists.
        store.add(second, 12)
        self.assertEqual(store.peek(second, 20, True), 20)
        self.assertIsNone(store.peek(first, 100, True))
        store.update_kdtree()
        self.assertEqual(store.peek(second, None, False), 20)
        self.assertEqual(store.peek(third, None, False), 10)

    def test_empty_collection_and_observation_only_rows_add_nothing(self) -> None:
        """Permit an index refresh when collection has not produced any transition.

        Returns:
            None: Neither an initial observation nor unfilled storage becomes a memory entry.
        """
        for filled in (False, True):
            with self.subTest(filled=filled):
                _, batch, memory = collection([[], []], [False, False], 4)
                if not filled:
                    batch["filled"].zero_()
                memory.update_ec(batch)
                memory.update_kdtree()
                self.assertEqual(memory.ec_buffer.curr_capacity, 0)
                self.assertIsNone(memory.peek(np.zeros(3), None, False))

    def test_raw_image_projection_is_fixed_and_detached(self) -> None:
        """Flatten raw states consistently while keeping memory outside autograd.

        Returns:
            None: Both image episodes are retrievable and the projection is unchanged.
        """
        _, batch, memory = collection([[2], [8]], [True, True], state_shape=(2, 3, 4))
        projection = memory.random_projection.copy()
        batch["state"].requires_grad_()
        memory.update_ec(batch)
        memory.update_kdtree()
        np.testing.assert_array_equal(memory.random_projection, projection)
        for row, expected in enumerate((2, 8)):
            self.assertEqual(memory.peek(key(memory, batch, row, 0), None, False), expected)
        self.assertIsNone(batch["state"].grad)

    def test_numpy_snapshot_replaces_pending_entries(self) -> None:
        """Restore returns and discount weights without keeping stale pending row indices.

        Returns:
            None: Loaded entries remain queryable and accept maximum-return updates.
        """
        _, _, memory = collection([[1]], [True])
        store = memory.ec_buffer
        store.add(np.array([1, 2, 3]), 100)
        with tempfile.TemporaryDirectory() as directory:
            store.bufpath = directory
            np.save(Path(directory) / "states_0.npy", np.array([[4, 5, 6]], dtype=np.float32))
            np.save(Path(directory) / "q_values_decay_0.npy", np.array([7.0]))
            np.save(Path(directory) / "lru_0.npy", np.array([0.0]))
            np.save(Path(directory) / "discount_mass_0.npy", np.array([1.5]))
            store.load(0)
            self.assertEqual(store.discount_mass[0], 1.5)
        self.assertEqual(store.peek(np.array([4, 5, 6]), None, False), 7)
        self.assertIsNone(store.peek(np.array([1, 2, 3]), 1000, True))
        self.assertEqual(store.peek(np.array([4, 5, 6]), 9, True), 9)

    def test_learner_uses_memory_after_truncation_but_not_true_termination(self) -> None:
        """Train a real value model with identical memory values at both kinds of ending.

        Returns:
            None: Terminal targets equal reward, truncated targets include known future
            memory, final observation slots are excluded, and parameters actually change.
        """
        for mixer in ("qplex", "qplex_qatten"):
            with self.subTest(mixer=mixer):
                seed_everything()
                args = config(
                    "emc", batch_size=2, mixer=mixer, gamma=0.5, standardise_rewards=False
                )
                scheme, groups, batch, _ = make_data(args, count=2)
                _, learner, _ = make_learner(args, scheme, groups)
                batch["filled"].zero_()
                batch["filled"][:, :2] = 1
                batch["terminated"].zero_()
                batch["terminated"][0, 0] = 1
                batch["reward"][:] = 1000
                batch["reward"][:, 0] = 2
                memory = EpisodicMemoryBuffer(args, scheme)
                for row in range(2):
                    memory.ec_buffer.add(key(memory, batch, row, 1), 10)
                memory.update_kdtree()
                before = [parameter.detach().clone() for parameter in learner.params]
                priorities = learner.sub_train(
                    batch,
                    20,
                    1,
                    learner.mac,
                    learner.mixer,
                    learner.optimiser,
                    learner.params,
                    intrinsic_rewards=torch.zeros(2, batch.max_seq_length - 1, 1),
                    ec_buffer=memory,
                    per_weights=np.ones(2),
                )
                # Each of the two transitions contributes one joint value.
                self.assertAlmostEqual(learner.logger.stats["e_m Q mean"], (2 + 7) / 2)
                self.assertEqual(memory.hit_probability(), 1.0)
                self.assertEqual(memory.qec_found, 2)
                self.assertEqual(priorities.shape, (2,))
                self.assertTrue(np.isfinite(priorities).all())
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, learner.params)))
                gradients = [p.grad for p in learner.params if p.grad is not None]
                self.assertTrue(any(torch.count_nonzero(grad) for grad in gradients))
                self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))
                self.assertTrue(all(p.grad is None for p in learner.target_mac.parameters()))
                self.assertTrue(all(p.grad is None for p in learner.target_mixer.parameters()))

    def test_real_updates_and_reward_moments_ignore_unused_rewards(self) -> None:
        """Train both EMC stages on unequal episodes, changing only unused reward storage.

        Returns:
            None: Padding and a truncated final observation cannot affect losses,
            priorities, running moments, or the resulting optimizer updates.
        """
        results = []
        for unused in (0, 1000):
            seed_everything()
            args = config("emc", batch_size=2, standardise_rewards=True)
            scheme, groups, batch, _ = make_data(args, count=2)
            _, learner, _ = make_learner(args, scheme, groups)
            batch["terminated"][0].zero_()
            batch["reward"][0, 2:] = unused
            batch["reward"][1, -1] = unused
            memory = EpisodicMemoryBuffer(args, scheme)
            MEMORY_UPDATE(args, memory, batch)
            memory.update_kdtree()
            priorities = learner.train(batch, 20, 1, ec_buffer=memory, per_weights=np.ones(2))
            params = list(learner.params) + list(learner.vdn_learner.predict_params)
            results.append((
                priorities,
                [p.detach().clone() for p in params],
                learner.rew_ms.mean.clone(),
                learner.vdn_learner.rew_ms.mean.clone(),
                learner.logger.stats["loss"],
            ))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        for actual, expected in zip(results[0][1], results[1][1]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for position in (2, 3):
            torch.testing.assert_close(results[0][position], results[1][position], rtol=0, atol=0)
        self.assertEqual(results[0][4], results[1][4])


if __name__ == "__main__":
    unittest.main()
