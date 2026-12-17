from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch

from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, ReplayBuffer
from pymarlzooplus.components.buffers.replay_checkpoint import (
    load_replay_buffer,
    save_replay_buffer,
)
from pymarlzooplus.components.buffers.replay_storage import replay_scheme
from pymarlzooplus.utils.image_encoder_utils import restore_image_border
from pymarlzooplus.utils.training_utils import build_episode_scheme


class TestReplayStorage(unittest.TestCase):
    """Check compact and external storage using real uniform and priority samplers."""

    def setUp(self) -> None:
        """Create a private parent directory and isolate both sampling streams."""
        parent = tempfile.TemporaryDirectory()
        self.addCleanup(parent.cleanup)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.root = Path(parent.name)
        self.args = SimpleNamespace(
            name="qmix",
            learner="q_learner",
            env="pettingzoo",
            env_args={"key": "fixture"},
            gamma=0.99,
            episode_limit=3,
            n_agents=2,
            n_actions=3,
            batch_size=2,
            batch_size_run=1,
            buffer_size=3,
            replay_burn_in_episodes=0,
            has_explorer=False,
            extra_in_buffer=[],
            replay_storage_path=parent.name,
            replay_storage="disk",
            replay_compression="zlib",
            image_memory_limit_mib=8,
            image_disk_limit_mib=4,
            replay_cache_size_mib=1,
            replay_prefetch=True,
        )
        self.groups = {"agents": 2}

    def _batch(self, layout: str = "pixels") -> Tuple[Dict[str, Any], EpisodeBatch]:
        """Build distinct filled episodes, including an early terminal successor.

        Args:
            layout: Raw images, frozen features or independent vector states.

        Returns:
            Logical scheme and a three-row rollout with one short episode.
        """
        pixels = layout == "pixels"
        info = {
            "obs_shape": (3, 10, 11) if pixels else 5,
            "state_shape": (2, 3, 10, 11) if pixels else 10,
            "image_content_shape": (7, 6),
            "n_actions": 3,
        }
        if layout != "vector":
            info["image_layout"] = layout
        scheme, groups, _ = build_episode_scheme(self.args, info)
        batch = EpisodeBatch(scheme, groups, 3, 4)
        values = torch.arange(batch["obs"].numel()).reshape_as(batch["obs"]) % 251
        batch["obs"].copy_(values)
        if layout == "vector":
            batch["state"].fill_(72)
        batch["filled"].fill_(1)
        batch["filled"][1, 2:] = 0
        batch["obs"][1, 2:] = 0
        batch["state"][1, 2:] = 0
        batch["terminated"][1, 0] = 1
        return scheme, batch

    def _buffer(
        self, scheme: Dict[str, Any], prioritized: bool = False
    ) -> Union[ReplayBuffer, PrioritizedReplayBuffer]:
        """Allocate one ring and close it even when a test fails.

        Args:
            scheme: Logical runner fields before planning storage.
            prioritized: Select the real proportional sampler.

        Returns:
            A replay instance with the current storage settings.
        """
        planned = replay_scheme(self.args, scheme, on_policy=False, direct=False)
        if prioritized:
            buffer = PrioritizedReplayBuffer(planned, self.groups, 3, 4, alpha=0.6)
        else:
            buffer = ReplayBuffer(planned, self.groups, self.args, 3, 4)
        self.addCleanup(buffer.close)
        return buffer

    def test_padding_bootstrap_and_feature_views(self) -> None:
        """Preserve odd borders and the flattening order through slices and device moves."""
        _, batch = self._batch()
        image = torch.full((2, 3, 7, 6), 255, dtype=torch.uint8)
        full = torch.nn.functional.pad(image, (2, 3, 1, 2))
        batch.update({"state": [None], "obs": [full.numpy()]}, bs=1, ts=1)
        self.assertIs(batch["obs"], batch["state"])
        self.assertEqual(batch["obs"].dtype, torch.uint8)
        self.assertTrue(torch.equal(restore_image_border(batch["obs"][1, 1], (10, 11)), full))
        scheme, features = self._batch("features")
        self.args.replay_storage = "ram"
        self.args.replay_compression = "none"
        replay = self._buffer(scheme)
        replay.insert_episode_batch(features)
        for data in (features, replay, replay[[2, 0], :3], replay.sample(2)):
            data.to("cpu")
            self.assertEqual(data["obs"].data_ptr(), data["state"].data_ptr())
            self.assertTrue(torch.equal(data["state"], data["obs"].flatten(2)))
        _, ordinary = self._batch("vector")
        self.assertNotEqual(ordinary["obs"].data_ptr(), ordinary["state"].data_ptr())

    def test_disk_order_cache_invalidation_and_cleanup(self) -> None:
        """Check duplicate draws, partial time slices and overwrites in the physical ring."""
        sentinel = self.root / "unrelated"
        sentinel.touch()
        for layout in ("pixels", "features", "vector"):
            with self.subTest(layout=layout):
                scheme, batch = self._batch(layout)
                replay = self._buffer(scheme)
                self.assertEqual(replay.data.transition_data["obs"].numel(), 0)
                replay.insert_episode_batch(batch)
                selected = replay[[2, 1, 1, 0], 1:4]
                for field in ("state", "obs", "filled", "terminated"):
                    torch.testing.assert_close(selected[field], batch[field][[2, 1, 1, 0], 1:])
                self.assertGreater(replay.store.cached, 0)
                self.assertLessEqual(replay.store.cached, 1024**2)
                replay.insert_episode_batch(batch[1:])
                torch.testing.assert_close(replay[:2]["obs"], batch["obs"][1:])
                self.assertEqual(replay.buffer_index, 2)
                replay.close()
                replay.close()
                self.assertEqual(list(self.root.iterdir()), [sentinel])

    def test_priorities_and_checkpoint_portability(self) -> None:
        """Resume from temporary storage into compressed and dense RAM and back."""
        for layout in ("features", "pixels", "vector"):
            for prioritized in (True, False):
                with self.subTest(layout=layout, prioritized=prioritized):
                    scheme, batch = self._batch(layout)
                    self.args.replay_storage = "disk"
                    self.args.replay_compression = "zlib"
                    replay = self._buffer(scheme, prioritized)
                    replay.insert_episode_batch(batch)
                    replay.insert_episode_batch(batch[1:])
                    if prioritized:
                        replay.update_priority([0, 1, 2], [1.0, 4.0, 9.0])
                    for storage, codec in (("ram", "none"), ("disk", "none"), ("ram", "auto")):
                        save_replay_buffer(str(self.root), replay, self.args)
                        expected = replay.sample(2, beta=0.7) if prioritized else replay.sample(2)
                        replay.close()
                        self.args.replay_storage = storage
                        self.args.replay_compression = codec
                        replay = self._buffer(scheme, prioritized)
                        self.assertTrue(load_replay_buffer(str(self.root), replay, self.args))
                        self.assertEqual(replay.buffer_index, 2)
                        actual = replay.sample(2, beta=0.7) if prioritized else replay.sample(2)
                        if prioritized:
                            np.testing.assert_array_equal(actual[0], expected[0])
                            np.testing.assert_array_equal(actual[2], expected[2])
                            expected, actual = expected[1], actual[1]
                        for key in ("obs", "state", "filled", "terminated"):
                            torch.testing.assert_close(actual[key], expected[key])
                        if layout == "features":
                            self.assertEqual(actual["obs"].data_ptr(), actual["state"].data_ptr())

    def test_previous_image_checkpoints(self) -> None:
        """Read square uint8 stacks and older frozen checkpoints with a second state copy."""
        for layout in ("features", "pixels"):
            with self.subTest(layout=layout):
                scheme, batch = self._batch(layout)
                old = dict(scheme)
                old["obs"] = {"vshape": scheme["obs"]["vshape"], "group": "agents"}
                if layout == "pixels":
                    old["obs"]["compact_pixels"] = True
                legacy = ReplayBuffer(old, self.groups, self.args, 3, 4)
                fields = dict(batch.data.transition_data)
                if layout == "pixels":
                    fields["obs"] = restore_image_border(batch["obs"], (10, 11))
                    fields["state"] = fields["obs"]
                legacy.update(fields, mark_filled=False)
                legacy.episodes_in_buffer = 3
                save_replay_buffer(str(self.root), legacy, self.args)
                target = self._buffer(scheme)
                self.assertTrue(load_replay_buffer(str(self.root), target, self.args))
                for field in ("state", "obs", "filled"):
                    torch.testing.assert_close(target[:][field], batch[field])

    def test_resource_limits_and_short_records(self) -> None:
        """Reject invalid budgets and overflows without silently evicting valid slots."""
        scheme, batch = self._batch()
        with self.assertRaisesRegex(ValueError, "off-policy"):
            replay_scheme(self.args, scheme, True, False)
        self.args.image_memory_limit_mib = 1
        with self.assertRaisesRegex(ValueError, "image_memory_limit_mib"):
            self._buffer(scheme)
        self.args.replay_cache_size_mib = 0
        self.args.replay_prefetch = False
        self.args.replay_compression = "none"
        self.args.image_disk_limit_mib = 1
        replay = self._buffer(scheme)
        replay.insert_episode_batch(batch)
        self.assertEqual(replay.store.used, 10 * 2 * 3 * 7 * 6 + 3)
        before = replay.store.used
        with self.assertRaisesRegex(ValueError, "image_disk_limit_mib"):
            replay.store.write("obs", 0, torch.zeros(1024**2, dtype=torch.uint8))
        self.assertEqual(replay.store.used, before)
        torch.testing.assert_close(replay[:]["obs"], batch["obs"])
        self.assertEqual(replay.store.cached, 0)
        self.args.replay_storage = "ram"
        self.args.replay_compression = "zlib"
        compact = self._buffer(scheme)
        noise = np.random.default_rng(42).integers(256, size=1024**2, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "image_memory_limit_mib"):
            compact.store.write("obs", 0, torch.from_numpy(noise))
