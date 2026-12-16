from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from pymarlzooplus.components.buffers.emc_buffer import EpisodicMemoryBuffer
from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, ReplayBuffer
from pymarlzooplus.components.buffers.replay_checkpoint import (
    load_replay_buffer,
    save_replay_buffer,
)


class TestReplayCheckpoint(unittest.TestCase):
    """Round-trip real sampler state, physical slots, compact observations and EMC indices."""

    def setUp(self) -> None:
        """Create an isolated checkpoint and preserve the process's sampling streams.

        Returns:
            None. Each test receives a small batch with distinct episode IDs.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        self.args = SimpleNamespace(
            name="qmix",
            learner="q_learner",
            env="gymma",
            env_args={"key": "example"},
            gamma=0.99,
            replay_burn_in_episodes=2,
            emdqn_buffer_size=8,
            emdqn_latent_dim=2,
        )
        self.scheme = {
            "state": {"vshape": 2},
            "obs": {"vshape": 2},
            "id": {"vshape": 1, "dtype": torch.long, "episode_const": True},
        }
        self.batch = EpisodeBatch(self.scheme, {}, 5, 3)
        self.batch["id"][:, 0] = torch.arange(5)
        self.batch["obs"].copy_(torch.arange(30).reshape(5, 3, 2))
        self.batch["state"].copy_(self.batch["obs"] + 20)
        self.batch["filled"].fill_(1)

    def test_partial_uniform_storage_and_empty_checkpoint(self) -> None:
        """Only occupied rows should reach disk, including after PPO clears replay.

        Returns:
            None. Verify identical samples, restored burn-in and the next insertion.
        """
        first = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
        self.assertFalse(load_replay_buffer(self.directory, first, self.args))
        first.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, first, self.args)
        with np.load(Path(self.directory) / "replay_buffer.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["transition.obs.0"].size, self.batch["obs"].numel())
        sample = first.sample(3)
        restored = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
        self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
        self.assertEqual((restored.buffer_index, restored.episodes_in_buffer), (5, 5))
        self.assertTrue(torch.equal(restored.sample(3)["id"], sample["id"]))
        self.assertTrue(torch.equal(restored["state"][:5], self.batch["state"]))
        restored.insert_episode_batch(self.batch[:1])
        self.assertEqual(restored["id"][5].item(), 0)
        restored.clear()
        save_replay_buffer(self.directory, restored, self.args)
        empty = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
        self.assertTrue(load_replay_buffer(self.directory, empty, self.args))
        self.assertFalse(empty.can_sample(1))
        self.assertEqual(empty.buffer_index, 0)
        self.assertFalse(empty["filled"].any())

    def test_on_policy_resume_excludes_unverified_legacy_rollouts(self) -> None:
        """Keep same-policy partial collections and reject stale historical episodes.

        Returns:
            None. Before the fix a HAPPO checkpoint could include prior policy versions.
            The same unmarked format remains valid for learners that already cleared replay.
        """
        cases = (("happo_learner", False), ("ppo_learner", True), ("q_learner", True))
        for learner, expected in cases:
            with self.subTest(learner=learner):
                self.args.learner = learner
                first = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
                first.insert_episode_batch(self.batch[:1])
                save_replay_buffer(self.directory, first, self.args)
                restored = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
                self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
                self.assertEqual(restored.episodes_in_buffer, 1)
                path = Path(self.directory) / "replay_buffer.npz"
                with np.load(path, allow_pickle=False) as archive:
                    contents = dict(archive)
                metadata = json.loads(contents["metadata"].item())
                del metadata["on_policy"]
                contents["metadata"] = np.asarray(json.dumps(metadata))
                np.savez(path, **contents)
                legacy = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
                self.assertEqual(load_replay_buffer(self.directory, legacy, self.args), expected)
                self.assertEqual(legacy.episodes_in_buffer, int(expected))

    def test_prioritized_wraparound_and_sampling(self) -> None:
        """Check non-power-of-two rings with nonuniform and uniform PER sampling.

        Returns:
            None. Compare sampled indices, importance weights and the next overwrite.
        """
        for alpha in (0.0, 0.6):
            with self.subTest(alpha=alpha):
                first = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, alpha)
                first.insert_episode_batch(self.batch)
                first.update_priority([0], [100.0])
                first.update_priority([0, 1, 2], [1.0, 2.0, 5.0])
                save_replay_buffer(self.directory, first, self.args)
                expected, sample, weights = first.sample(2, beta=0.7)
                restored = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, alpha)
                self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
                actual, batch, actual_weights = restored.sample(2, beta=0.7)
                self.assertEqual(actual, expected)
                np.testing.assert_array_equal(weights, actual_weights)
                self.assertTrue(torch.equal(batch["id"], sample["id"]))
                self.assertEqual(restored.buffer_index, 2)
                self.assertEqual(restored.proportional.tree.cursor, 2)
                self.assertEqual(restored.proportional.max_priority, 100.0)
                self.assertEqual(restored.proportional.tree.tree, first.proportional.tree.tree)
                self.assertEqual(
                    restored.proportional.tree.minimum, first.proportional.tree.minimum
                )
                restored.insert_episode_batch(self.batch[:1])
                self.assertEqual(restored["id"].flatten().tolist(), [3, 4, 0])
                self.assertEqual(restored.proportional.tree.get_val(2), 100.0**alpha)

    def test_compact_state_alias_and_device_portability(self) -> None:
        """Preserve uint8 image storage across devices without saving state twice.

        Returns:
            None. When CUDA is available the source lives on GPU and reloads on CPU.
        """
        scheme = dict(self.scheme, obs={"vshape": 2, "compact_pixels": True})
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        first = ReplayBuffer(scheme, {}, self.args, 5, 3, device=device)
        first.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, first, self.args)
        with np.load(Path(self.directory) / "replay_buffer.npz", allow_pickle=False) as archive:
            self.assertNotIn("transition.state.0", archive)
            self.assertEqual(archive["transition.obs.0"].dtype, np.uint8)
        restored = ReplayBuffer(scheme, {}, self.args, 5, 3)
        load_replay_buffer(self.directory, restored, self.args)
        self.assertIs(restored["state"], restored["obs"])
        self.assertTrue(torch.equal(restored["obs"].float(), self.batch["obs"]))

    def test_emc_rebuilds_index_and_restores_discount_mass(self) -> None:
        """Recover the nearest-neighbor memory without serializing a library-specific tree.

        Returns:
            None. A stored key is searchable on the first resumed update.
        """
        self.args.name = "emc"
        first = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
        memory = EpisodicMemoryBuffer(self.args, self.scheme)
        key = np.array([3.0, 4.0], dtype=np.float32)
        memory.ec_buffer.add(key, 11.0, 2.0)
        memory.lookup_count = 9
        save_replay_buffer(self.directory, first, self.args, memory)
        recovered = EpisodicMemoryBuffer(self.args, self.scheme)
        restored = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
        load_replay_buffer(self.directory, restored, self.args, recovered)
        self.assertEqual(recovered.lookup_count, 9)
        self.assertEqual(recovered.ec_buffer.tm, memory.ec_buffer.tm)
        self.assertEqual(recovered.ec_buffer.discount_mass[0], 2.0)
        self.assertEqual(recovered.ec_buffer.peek(key, None, False), 11.0)

    def test_incompatible_and_interrupted_checkpoints(self) -> None:
        """Reject a changed environment, layout or sampler and preserve a previous good file.

        Returns:
            None. A failed write leaves no partial archive or staging directory.
        """
        first = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
        first.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, first, self.args)
        for incompatible in (
            ReplayBuffer(self.scheme, {}, self.args, 6, 3),
            ReplayBuffer(self.scheme, {}, self.args, 7, 4),
            PrioritizedReplayBuffer(self.scheme, {}, 7, 3, 0.6),
        ):
            with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                load_replay_buffer(self.directory, incompatible, self.args)
        restored = ReplayBuffer(self.scheme, {}, self.args, 7, 3)
        with mock.patch.dict(self.args.env_args, key="other"):
            with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                load_replay_buffer(self.directory, restored, self.args)
        with mock.patch.object(np, "save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                save_replay_buffer(self.directory, first, self.args)
        self.assertEqual(len(list(Path(self.directory).iterdir())), 1)
        self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
        self.assertEqual(restored.episodes_in_buffer, 5)


if __name__ == "__main__":
    unittest.main()
