from __future__ import annotations

import random
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple, Union
from unittest import mock
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, ReplayBuffer
from pymarlzooplus.components.buffers.replay_budget import check_evaluation_memory
from pymarlzooplus.components.buffers.replay_checkpoint import (
    load_replay_buffer,
    save_replay_buffer,
)
from pymarlzooplus.components.buffers.replay_storage import replay_scheme
from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.utils.learning.training_utils import build_episode_scheme
from pymarlzooplus.utils.media.image_encoder_utils import restore_image_border
from pymarlzooplus.utils.media.recording import save_trajectories
from pymarlzooplus.utils.torch_utils import to_cuda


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
            device="cpu",
            device_cnn_modules="cpu",
            buffer_cpu_only=True,
            prioritized_buffer=False,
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
            save_replay=False,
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
        self.args.prioritized_buffer = prioritized
        planned = replay_scheme(self.args, scheme, on_policy=False, direct=False)
        if prioritized:
            buffer = PrioritizedReplayBuffer(planned, self.groups, 3, 4, alpha=0.6)
        else:
            buffer = ReplayBuffer(planned, self.groups, 3, 4)
        self.addCleanup(buffer.close)
        return buffer

    def test_numpy_environment_widths_allocate_vector_replay(self) -> None:
        """Pass simulator integer metadata through real rollout and replay storage.

        Returns:
            None. Scalar widths become Python integers before batch allocation.
            The independent state and grouped observations survive a replay round trip.
        """
        env = MultiAgentEnv()
        env.n_agents = np.int32(2)
        env.episode_limit = np.uint32(3)
        with mock.patch.multiple(
            env,
            get_obs_size=mock.Mock(return_value=np.int64(5)),
            get_state_size=mock.Mock(return_value=np.int32(7)),
            get_total_actions=mock.Mock(return_value=np.int64(3)),
        ):
            info = env.get_env_info()
        for field in ("n_agents", "n_actions", "obs_shape", "state_shape", "episode_limit"):
            self.assertIs(type(info[field]), int, field)
        scheme, groups, preprocess = build_episode_scheme(self.args, info)
        steps = info["episode_limit"] + 1
        batch = EpisodeBatch(scheme, groups, 1, steps, preprocess=preprocess)
        replay = ReplayBuffer(scheme, groups, 1, steps, preprocess=preprocess)
        self.addCleanup(replay.close)
        obs = torch.arange(40, dtype=torch.float32).reshape(1, 4, 2, 5)
        state = torch.arange(28, dtype=torch.float32).reshape(1, 4, 7)
        batch.update({"obs": obs, "state": state})
        replay.insert_episode_batch(batch)
        sampled = replay.sample(1)
        torch.testing.assert_close(sampled["obs"], obs)
        torch.testing.assert_close(sampled["state"], state)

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

    def test_dense_replay_writes_pixels_without_staging_rollouts(self) -> None:
        """Insert compact pixels into CPU replay, including both sides of a ring wrap.

        Returns:
            None. Check the transfer path even on CPU, where moving to the same
            device would otherwise hide the extra allocation made for CUDA input.
        """
        self.args.replay_storage = "ram"
        self.args.replay_compression = "none"
        scheme, batch = self._batch()
        if torch.cuda.is_available():
            batch.to("cuda")

        for prioritized in (False, True):
            with self.subTest(prioritized=prioritized):
                replay = self._buffer(scheme, prioritized)
                # Start the full rollout at slot one. Rows zero and one fit at
                # the end of the ring and row two overwrites the first slot.
                with mock.patch(
                    "pymarlzooplus.components.buffers.regular_buffer.to_cuda",
                    wraps=to_cuda,
                ) as transfer:
                    replay.insert_episode_batch(batch[:1])
                    replay.insert_episode_batch(batch)

                staged = [call.args[0].ndim for call in transfer.call_args_list]
                self.assertNotIn(batch["obs"].ndim, staged)
                self.assertEqual(replay.buffer_index, 1)
                self.assertIs(replay["obs"], replay["state"])
                for field in ("obs", "filled", "terminated"):
                    torch.testing.assert_close(replay[field], batch[field][[2, 0, 1]].cpu())
                if prioritized:
                    self.assertEqual(replay.proportional.tree.cursor, replay.buffer_index)

    def test_indexed_pixel_updates_preserve_worker_order(self) -> None:
        """Crop padded frames on the host before updating selected parallel workers.

        Returns:
            None. Only the two active workers receive new pixels at this timestep.
        """
        _, batch = self._batch()
        frames = batch["obs"][:2, 0].clone()
        padded = torch.nn.functional.pad(frames, (2, 3, 1, 2))
        expected = batch["obs"].clone()
        expected[[2, 0], 1] = frames
        if torch.cuda.is_available():
            batch.to("cuda")
        batch.update({"obs": list(padded.numpy())}, bs=[2, 0], ts=1)
        torch.testing.assert_close(batch["obs"].cpu(), expected)
        self.assertIs(batch["obs"], batch["state"])

    def test_byte_masks_keep_replay_fields_aligned(self) -> None:
        """Check that the same episode rows supply all dense and external fields.

        Returns:
            None. A legacy byte mask selects the same rows as a boolean mask,
            even when all entries are true and the wrong row count would go
            unnoticed. Integer index vectors still support duplicate draws.
        """
        for layout in ("pixels", "features", "vector"):
            scheme, batch = self._batch(layout)
            batch["reward"][:, 0, 0] = torch.tensor([5, 6, 7])
            for storage in ("ram", "disk"):
                self.args.replay_storage = storage
                replay = self._buffer(scheme)
                replay.insert_episode_batch(batch)
                for flags in ([1, 0, 1], [1, 1, 1], [0, 0, 0]):
                    mask = np.array(flags, dtype=np.uint8)
                    rows = np.flatnonzero(mask)
                    expected = batch[rows, :3]
                    for selector in (mask, torch.from_numpy(mask)):
                        with self.subTest(layout=layout, storage=storage, selector=selector):
                            actual = replay[selector, :3]
                            self.assertEqual(actual.batch_size, len(rows))
                            for field in ("obs", "state", "reward", "filled"):
                                torch.testing.assert_close(actual[field], expected[field])
                duplicate = replay[[1, 0, 1]]
                torch.testing.assert_close(duplicate["obs"], batch["obs"][[1, 0, 1]])
                torch.testing.assert_close(duplicate["reward"], batch["reward"][[1, 0, 1]])
                replay.close()

    def test_external_lookup_only_resolves_requested_slots(self) -> None:
        """Check sparse selection on a ring with independently stored observations and states.

        Returns:
            None. Every field uses the same slot order, including negative
            indices, masks, stepped slices and duplicate draws. A small read
            never builds a NumPy index vector as long as the entire ring.
        """
        scheme, batch = self._batch("vector")
        # Distinguish state rows independently of the observations.
        batch["state"][:, 0, 0] = torch.tensor([1.0, 2.0, 3.0])
        replay = self._buffer(scheme)
        replay.insert_episode_batch(batch)
        selectors = (
            slice(0, None, 2),
            torch.tensor([-1, 0, -1]),
            np.array([1, 0], dtype=np.int32),
            np.array([False, True, True]),
            [],
        )
        for rows in selectors:
            with self.subTest(rows=rows):
                expected = batch[rows, :2]
                with mock.patch.object(np, "arange", wraps=np.arange) as arange:
                    actual = replay[rows, :2]
                arange.assert_not_called()
                for field in ("obs", "state", "filled"):
                    torch.testing.assert_close(actual[field], expected[field])

        for invalid in ([3], [-4], [True], torch.tensor([False, True])):
            with self.subTest(invalid=invalid), self.assertRaises(IndexError):
                replay[invalid]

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

    def test_compressed_decode_working_memory(self) -> None:
        """Measure temporary bytes while decoding several nearly full zlib records.

        Returns:
            None. Python's allocator sees the encoded and decoded bytes but not
            the destination tensor, which the planner charges as a separate sample.
            Repeated slots and early termination must preserve order and padding.
        """
        info = {
            "obs_shape": (3, 384, 384),
            "state_shape": (2, 3, 384, 384),
            "image_content_shape": (384, 384),
            "image_layout": "pixels",
            "n_actions": 3,
        }
        scheme, groups, _ = build_episode_scheme(self.args, info)
        batch = EpisodeBatch(scheme, groups, 3, 4)
        pixels = batch["obs"]
        # A small constant patch makes zlib worthwhile while keeping the encoded
        # bytes close to the raw size. Solid-color images hide extra input copies.
        noise = np.random.default_rng(42).integers(256, size=pixels.shape, dtype=np.uint8)
        pixels.copy_(torch.from_numpy(noise))
        pixels[..., :40, :] = 0
        pixels[1, 2:] = 0
        batch["filled"].fill_(1)
        batch["filled"][1, 2:] = 0
        self.args.image_memory_limit_mib = 96
        self.args.image_disk_limit_mib = 32
        self.args.replay_cache_size_mib = 0
        draws = [2, 0, 2, 1]
        episode = pixels[0].numel()
        for storage, prefetch in (("ram", False), ("disk", False), ("disk", True)):
            with self.subTest(storage=storage, prefetch=prefetch):
                self.args.replay_storage = storage
                self.args.replay_prefetch = prefetch
                replay = self._buffer(scheme)
                replay.insert_episode_batch(batch)
                self.assertLess(replay.store.used, 2.5 * episode)
                # Respect an existing tracer, including its high-water mark.
                tracing = tracemalloc.is_tracing()
                if not tracing:
                    tracemalloc.start()
                try:
                    before = tracemalloc.get_traced_memory()[1]
                    sample = replay[draws]
                    peak = tracemalloc.get_traced_memory()[1] - before
                finally:
                    if not tracing:
                        tracemalloc.stop()
                # Allow small codec, thread and Python object overhead. A single
                # extra frame already costs substantially more than this slack.
                self.assertLessEqual(peak, episode * (3 + int(prefetch)) + 256 * 1024)
                torch.testing.assert_close(sample["obs"], pixels[draws])
                sample["obs"][0].zero_()
                torch.testing.assert_close(sample["obs"][2], pixels[2])
                torch.testing.assert_close(replay[2]["obs"][0], pixels[2])
                replay.close()

    def test_decode_checks_the_recorded_prefix(self) -> None:
        """Distinguish a valid short episode from a truncated decoded payload.

        Returns:
            None. A mismatch fails before zero padding can turn missing frames
            into valid-looking observations. The stored data stays readable.
        """
        scheme, batch = self._batch()
        self.args.replay_storage = "ram"
        replay = self._buffer(scheme)
        replay.insert_episode_batch(batch)
        records = replay.store._records
        # Both records decode cleanly, but slot 1 ends two frames earlier.
        with mock.patch.dict(records, {("obs", 0): records["obs", 1]}):
            with self.assertRaisesRegex(ValueError, "record length"):
                replay[0]
        torch.testing.assert_close(replay[[0, 1], 1:]["obs"], batch["obs"][:2, 1:])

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

    def test_updet_boxes_follow_image_storage_and_checkpoint_order(self) -> None:
        """Charge and restore visual boxes with their own frame across disk and RAM replay."""
        self.args.name = "updet"
        self.args.env_args["key"] = "cooperative_pong_v5"
        scheme, original = self._batch("features")
        scheme["updet_boxes"] = {"group": "agents", "vshape": (3, 5), "dtype": torch.uint8}
        batch = EpisodeBatch(scheme, self.groups, 3, 4)
        batch["obs"].copy_(original["obs"])
        batch["filled"].copy_(original["filled"])
        boxes = batch["updet_boxes"]
        boxes.copy_(torch.arange(boxes.numel()).reshape_as(boxes))
        boxes[1, 2:] = 0
        disk = self._buffer(scheme, prioritized=True)
        self.assertEqual(disk.stored_fields, ("obs", "updet_boxes"))
        self.assertEqual(disk.store.options.episode, 4 * 2 * (5 * 4 + 3 * 5) + 2)
        disk.insert_episode_batch(batch)
        for selector in ("updet_boxes", ("actions", "updet_boxes")):
            with self.subTest(selector=selector), self.assertRaisesRegex(ValueError, "episodes"):
                disk[selector]
        save_replay_buffer(str(self.root), disk, self.args)
        self.args.replay_storage = "ram"
        self.args.replay_compression = "none"
        dense = self._buffer(scheme, prioritized=True)
        self.assertTrue(load_replay_buffer(str(self.root), dense, self.args))
        for replay in (disk, dense):
            sampled = replay[[2, 1, 0]]
            torch.testing.assert_close(sampled["obs"], batch["obs"].flip(0))
            torch.testing.assert_close(sampled["updet_boxes"], boxes.flip(0))

    def test_rejects_obsolete_image_layouts(self) -> None:
        """Reject padded pixel storage and duplicated frozen feature states.

        Returns:
            None: Loading fails before changing the destination replay.
        """
        for layout in ("features", "pixels"):
            with self.subTest(layout=layout):
                scheme, _ = self._batch(layout)
                old = dict(scheme)
                old["obs"] = scheme["obs"].copy()
                if layout == "pixels":
                    # Original checkpoints retained the full square border.
                    del old["obs"]["storage_shape"]
                else:
                    # Frozen feature checkpoints used to save a second state tensor.
                    del old["obs"]["image_layout"]
                source = ReplayBuffer(old, self.groups, 3, 4)
                source.episodes_in_buffer = 3
                save_replay_buffer(str(self.root), source, self.args)
                target = self._buffer(scheme)
                with self.assertRaisesRegex(ValueError, "tensor layout"):
                    load_replay_buffer(str(self.root), target, self.args)
                self.assertEqual(target.episodes_in_buffer, 0)

    def _transformer_scheme(self, learner: str) -> Dict[str, Any]:
        """Set up two direct rollouts of four team observations each.

        Args:
            learner: MAT-Dec or CommFormer's learner registry key.

        Returns:
            An image scheme with 48 KiB per agent frame and a shared state view.
        """
        args = self.args
        args.learner = learner
        args.batch_size_run = args.batch_size = 2
        args.replay_storage = "ram"
        args.replay_compression = "none"
        args.ppo_num_minibatches = 1
        args.cnn_microbatch_size = 0
        args.critic_target_mode = "gae"
        args.bilevel_rollout_mode = "shared"
        args.image_memory_limit_mib = 1
        info = {
            "image_layout": "pixels",
            "obs_shape": (3, 128, 128),
            "state_shape": (2, 3, 128, 128),
            "n_actions": 3,
        }
        scheme, _, _ = build_episode_scheme(args, info)
        return scheme

    def test_direct_rollout_accounts_for_prepared_images(self) -> None:
        """Charge dense rows once, plus the largest shuffled team partition if used."""
        args = self.args
        for learner in ("mat_learner", "commformer_learner"):
            with self.subTest(learner=learner):
                scheme = self._transformer_scheme(learner)
                # The rollout uses 768 KiB. Six team decisions add 576 KiB.
                with self.assertRaisesRegex(ValueError, "1.31 MiB required"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)
                args.image_memory_limit_mib = 2
                replay_scheme(args, scheme, on_policy=True, direct=True)
                args.image_memory_limit_mib = 1
                args.ppo_num_minibatches = 4
                # The largest of four partitions holds two teams, or 192 KiB.
                with self.assertRaisesRegex(ValueError, "1.50 MiB required"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)

                # Frozen features are dense even with a positive pixel limit.
                args.cnn_microbatch_size = 1
                info = {
                    "image_layout": "features",
                    "obs_shape": 12288,
                    "state_shape": 24576,
                    "n_actions": 3,
                }
                features, _, _ = build_episode_scheme(args, info)
                with self.assertRaisesRegex(ValueError, "1.50 MiB required"):
                    replay_scheme(args, features, on_policy=True, direct=True)

    def test_transformer_budget_limits_gathered_frames_and_rechecks_suggestions(self) -> None:
        """Apply one frame cap across episodes and split only whole team decisions."""
        args = self.args
        for learner in ("mat_learner", "commformer_learner"):
            with self.subTest(learner=learner):
                scheme = self._transformer_scheme(learner)
                # Five individual frames fit beside the rollout. Six exceed 1 MiB.
                args.cnn_microbatch_size = 5
                replay_scheme(args, scheme, on_policy=True, direct=True)
                args.cnn_microbatch_size = 6
                with self.assertRaisesRegex(ValueError, "1.03 MiB required"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)

                # A nonbinding cap leaves the largest shuffled partition as the bound.
                # Going from three to two episodes reduces it from three to two teams.
                args.ppo_num_minibatches = 4
                args.cnn_microbatch_size = 64
                args.batch_size_run = args.batch_size = 3
                with self.assertRaisesRegex(ValueError, "batch_size=2 and batch_size_run=2"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)
                args.batch_size_run = args.batch_size = 2
                replay_scheme(args, scheme, on_policy=True, direct=True)

    def test_commformer_budget_respects_separate_optimizer_groups(self) -> None:
        """Bound each shuffle by the larger group only when every update splits."""
        args = self.args
        scheme = self._transformer_scheme("commformer_learner")
        args.bilevel_rollout_mode = "separate"
        args.graph_training_fraction = 0.25
        args.use_decentralized_actor = args.use_bilevel = True
        args.freeze_communication_graph = False
        args.ppo_epochs = 5
        args.ppo_num_minibatches = 2
        args.cnn_microbatch_size = 64
        # Each group has one episode. Its larger minibatch uses four frames.
        replay_scheme(args, scheme, on_policy=True, direct=True)
        # With no edge epoch the model can use all six frames per minibatch.
        for settings in (
            {"freeze_communication_graph": True},
            {"use_bilevel": False},
            {"use_decentralized_actor": False},
            {"ppo_epochs": 4},
        ):
            with self.subTest(settings=settings), mock.patch.multiple(args, **settings):
                with self.assertRaisesRegex(ValueError, "1.03 MiB required"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)
        args.cnn_microbatch_size = 0
        # Both dense groups stay live, plus one four-frame shuffle. The learner
        # cannot divide one episode between the model and graph optimizers.
        with self.assertRaisesRegex(ValueError, "1.50 MiB required") as caught:
            replay_scheme(args, scheme, on_policy=True, direct=True)
        self.assertNotIn("batch_size=1 and batch_size_run=1", str(caught.exception))

    def test_commformer_budget_includes_unsplit_td_successors(self) -> None:
        """Allow all time-limit bootstraps before PPO, without adding both peaks."""
        args = self.args
        scheme = self._transformer_scheme("commformer_learner")
        args.ppo_num_minibatches = 4
        args.cnn_microbatch_size = 64
        replay_scheme(args, scheme, on_policy=True, direct=True)
        args.critic_target_mode = "td_target"
        # All twelve frames can bootstrap, including both final successor teams.
        with self.assertRaisesRegex(ValueError, "1.31 MiB required"):
            replay_scheme(args, scheme, on_policy=True, direct=True)
        args.cnn_microbatch_size = 5
        replay_scheme(args, scheme, on_policy=True, direct=True)
        args.cnn_microbatch_size = 8
        args.gamma = 0.0
        replay_scheme(args, scheme, on_policy=True, direct=True)

        # With small crops and many partitions, a dense TD call (four restored
        # frames) can cost more than dense PPO (a single team per minibatch).
        args.gamma = 0.99
        args.cnn_microbatch_size = 0
        args.ppo_num_minibatches = 8
        scheme["obs"]["storage_shape"] = (3, 8, 128)
        # The rollout uses 48 KiB. TD gathers 12 KiB and restores 192 KiB.
        host = SimpleNamespace(available=252 * 1024)
        with mock.patch("psutil.virtual_memory", return_value=host):
            replay_scheme(args, scheme, on_policy=True, direct=True)
            host.available -= 1
            with self.assertRaisesRegex(ValueError, "Host RAM"):
                replay_scheme(args, scheme, on_policy=True, direct=True)

    def test_transformer_budget_places_compact_and_restored_frames(self) -> None:
        """Keep replay crops on the learner and count restored borders on the CNN device."""
        args = self.args
        scheme = self._transformer_scheme("mat_learner")
        scheme["obs"]["storage_shape"] = (3, 64, 128)
        args.cnn_microbatch_size = 4
        # The rollout needs 384 KiB and one gather needs 96 KiB. The CNN also
        # restores 192 KiB of pixels. CUDA reserves a minimum 192 KiB float input.
        args.device_cnn_modules = "cuda"
        host = SimpleNamespace(available=480 * 1024)
        with mock.patch("psutil.virtual_memory", return_value=host):
            with mock.patch("torch.cuda.mem_get_info", return_value=(480 * 1024, 2**30)):
                replay_scheme(args, scheme, on_policy=True, direct=True)
            with mock.patch("torch.cuda.mem_get_info", return_value=(480 * 1024 - 1, 2**30)):
                with self.assertRaisesRegex(ValueError, "VRAM on cuda"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)
            args.device = "cuda"
            with mock.patch("torch.cuda.mem_get_info", return_value=(864 * 1024, 2**30)):
                replay_scheme(args, scheme, on_policy=True, direct=True)
                args.cnn_microbatch_size = 5
                with self.assertRaisesRegex(ValueError, "VRAM on cuda"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)

    def test_transformer_budget_preserves_sampling_and_codec_reserves(self) -> None:
        """Deduct the bounded frame gather from compressed RAM payload capacity."""
        args = self.args
        scheme = self._transformer_scheme("commformer_learner")
        args.replay_compression = "zlib"
        args.image_memory_limit_mib = 4
        args.cnn_microbatch_size = 2
        options = replay_scheme(args, scheme, on_policy=True, direct=False)["obs"]["replay_store"]
        # Three codec episodes, two sampled episodes and two private frames.
        self.assertEqual(options.reserve, (5 * 384 + 2 * 48) * 1024)
        self.assertEqual(options.limit, 4 * 1024**2 - options.reserve - 768 * 1024)

    def _happo_scheme(self, height: int) -> Dict[str, Any]:
        """Build a direct HAPPO rollout with a padded final recurrent position.

        Args:
            height: Rows stored per frame before restoring the 128-row CNN input.

        Returns:
            The shared observation and state scheme for two agents and three decisions.
        """
        args = self.args
        args.learner = "happo_learner"
        args.use_rnn = True
        args.data_chunk_length = 4
        args.ppo_num_minibatches = 1
        args.cnn_microbatch_size = 0
        args.batch_size_run = args.batch_size = 2
        args.replay_storage = "ram"
        args.replay_compression = "none"
        args.image_memory_limit_mib = 1
        info = {
            "image_layout": "pixels",
            "image_content_shape": (height, 128),
            "obs_shape": (3, 128, 128),
            "state_shape": (2, 3, 128, 128),
            "n_actions": 3,
        }
        scheme, _, _ = build_episode_scheme(args, info)
        return scheme

    def test_happo_image_budget_tracks_the_largest_live_gather(self) -> None:
        """Charge one shared joint minibatch or a bounded number of agent frames.

        Returns:
            None. Check padding, split minibatches, full actor evaluation, and the
            same storage constraint on a simulated CUDA device.
        """
        args = self.args
        scheme = self._happo_scheme(128)
        # Sixteen rollout frames take 768 KiB. Each frame costs another 48 KiB.
        # With three transitions per episode the last position in each chunk is padding.
        with self.assertRaisesRegex(ValueError, "1.50 MiB required"):
            replay_scheme(args, scheme, on_policy=True, direct=True)
        args.ppo_num_minibatches = 2
        with self.assertRaisesRegex(ValueError, "1.12 MiB required"):
            replay_scheme(args, scheme, on_policy=True, direct=True)
        args.use_rnn = False
        args.ppo_num_minibatches = 6
        # Each minibatch now has two frames, but the actor evaluates all six steps.
        with self.assertRaisesRegex(ValueError, "1.03 MiB required"):
            replay_scheme(args, scheme, on_policy=True, direct=True)
        args.cnn_microbatch_size = 5
        replay_scheme(args, scheme, on_policy=True, direct=True)
        args.device = args.device_cnn_modules = "cuda"
        args.image_memory_limit_mib = 2
        with mock.patch("torch.cuda.mem_get_info", return_value=(1152 * 1024, 2**30)):
            # The GPU check also reserves one 192 KiB floating-point input frame.
            with self.assertRaisesRegex(ValueError, "VRAM on cuda"):
                replay_scheme(args, scheme, on_policy=True, direct=True)
            args.cnn_microbatch_size = 4
            replay_scheme(args, scheme, on_policy=True, direct=True)

    def test_happo_budget_counts_restored_frames_and_rechecks_suggestions(self) -> None:
        """Recompute the live crop and full frame counts for each proposed batch."""
        args = self.args
        scheme = self._happo_scheme(64)
        args.batch_size_run = args.batch_size = 3
        args.ppo_num_minibatches = 2
        # Three episodes cost 576 KiB. The larger partition has two chunks,
        # including their padded tails, so 16 frames each need 24 + 48 KiB.
        with self.assertRaisesRegex(ValueError, "1.69 MiB required") as caught:
            replay_scheme(args, scheme, on_policy=True, direct=True)
        self.assertIn("batch_size=2 and batch_size_run=2", str(caught.exception))
        self.assertIn("image_memory_limit_mib=2", str(caught.exception))
        args.batch_size_run = args.batch_size = 2
        replay_scheme(args, scheme, on_policy=True, direct=True)

        # One partition now needs both chunks. Eight indexed frames fit beside
        # the 384 KiB rollout, while a ninth would take the total to 1,032 KiB.
        args.ppo_num_minibatches = 1
        args.cnn_microbatch_size = 9
        with self.assertRaisesRegex(ValueError, "1.01 MiB required"):
            replay_scheme(args, scheme, on_policy=True, direct=True)
        args.cnn_microbatch_size = 8
        replay_scheme(args, scheme, on_policy=True, direct=True)

        # With one team per feed-forward minibatch, the six-frame actor pass
        # determines the peak. Its pixels are released before the critic runs.
        args.use_rnn = False
        args.ppo_num_minibatches = 6
        host = SimpleNamespace(available=(384 + 6 * 72) * 1024)
        with mock.patch("psutil.virtual_memory", return_value=host):
            replay_scheme(args, scheme, on_policy=True, direct=True)
            host.available -= 1
            with self.assertRaisesRegex(ValueError, "Host RAM"):
                replay_scheme(args, scheme, on_policy=True, direct=True)

    def test_happo_budget_places_cnn_copies_on_their_device(self) -> None:
        """Charge a separate CUDA CNN for transfers and borders, keeping crops on CPU."""
        args = self.args
        scheme = self._happo_scheme(64)
        args.device_cnn_modules = "cuda:1"
        args.cnn_microbatch_size = 4
        # CPU holds 384 KiB of rollout plus 96 KiB of crops. CUDA holds 96 KiB
        # of transferred crops, 192 KiB of padded pixels and one 192 KiB float input.
        host = SimpleNamespace(available=480 * 1024)
        with mock.patch("psutil.virtual_memory", return_value=host):
            with mock.patch("torch.cuda.mem_get_info", return_value=(480 * 1024, 2**30)):
                replay_scheme(args, scheme, on_policy=True, direct=True)
            with mock.patch("torch.cuda.mem_get_info", return_value=(480 * 1024 - 1, 2**30)):
                with self.assertRaisesRegex(ValueError, "VRAM on cuda:1"):
                    replay_scheme(args, scheme, on_policy=True, direct=True)

        # The configured image limit covers both copies. A CUDA learner already
        # owns the crops, so it only needs space for the restored pixels.
        args.cnn_microbatch_size = 7
        with mock.patch("torch.cuda.mem_get_info", return_value=(2**30, 2**30)):
            with self.assertRaisesRegex(ValueError, "1.03 MiB required"):
                replay_scheme(args, scheme, on_policy=True, direct=True)
            args.device = args.device_cnn_modules
            replay_scheme(args, scheme, on_policy=True, direct=True)

    def test_actual_ram_and_configured_limit(self) -> None:
        """Recheck the suggested maximum against both bounds without allocating the ring."""
        args = self.args
        args.replay_storage = "ram"
        args.replay_compression = "none"
        args.n_agents = 4
        args.episode_limit = 125
        args.buffer_size = 5000
        args.batch_size = 32
        args.image_memory_limit_mib = 8192
        info = {
            "image_layout": "pixels",
            "image_content_shape": (224, 59),
            "obs_shape": (3, 224, 224),
            "state_shape": (4, 3, 224, 224),
            "n_actions": 3,
        }
        scheme, _, _ = build_episode_scheme(args, info)
        for available, maximum in ((16384, 396), (4096, 181)):
            with self.subTest(available=available), mock.patch(
                "psutil.virtual_memory", return_value=SimpleNamespace(available=available * 1024**2)
            ):
                with self.assertRaisesRegex(ValueError, f"buffer_size={maximum}\\b") as caught:
                    replay_scheme(args, scheme, False, False)
                self.assertIn("image_memory_limit_mib=8192", str(caught.exception))
                self.assertIn("Host RAM", str(caught.exception))
                self.assertNotIn("image_memory_limit_mib=95914", str(caught.exception))
                self.assertEqual(args.buffer_size, 5000)
                args.buffer_size = maximum
                replay_scheme(args, scheme, False, False)
                args.buffer_size += 1
                with self.assertRaises(ValueError):
                    replay_scheme(args, scheme, False, False)
                args.buffer_size = 5000

    def test_image_trajectory_streams_each_plane_once(self) -> None:
        """Check the compressed image members against the original dense values.

        Returns:
            None. Unequal episode lengths include the bootstrap frame. Pixel
            conversion sees one channel at a time and never revisits it for state.
        """
        self.args.results_path = str(self.root)
        self.args.env_args["seed"] = 17
        _, batch = self._batch()
        original = batch["obs"].clone()
        with mock.patch(
            "pymarlzooplus.utils.media.image_encoder_utils.restore_image_border",
            wraps=restore_image_border,
        ) as restore:
            save_trajectories(self.args, batch, 3, 42, [12, 14, 16])
        self.assertEqual(restore.call_count, (4 + 2 + 4) * 2 * 3)
        for call in restore.call_args_list:
            self.assertEqual(tuple(call.args[0].shape), (7, 6))
        torch.testing.assert_close(batch["obs"], original)
        for index, count in enumerate((4, 2, 4)):
            path = self.root / "replays" / f"episode_{index + 3:06d}.npz"
            expected = restore_image_border(original[index, :count], (10, 11)).float().numpy()
            with ZipFile(path) as archive:
                self.assertTrue(
                    all(info.compress_type == ZIP_DEFLATED for info in archive.infolist())
                )
            with np.load(path, allow_pickle=False) as data:
                for field in ("obs", "state"):
                    self.assertEqual(data[field].dtype, np.float32)
                    np.testing.assert_array_equal(data[field], expected)
                self.assertEqual(len(data["actions"]), count - 1)
                self.assertEqual(len(data["avail_actions"]), count)
                self.assertEqual(data["truncated"][-1].item(), index != 1)
                self.assertEqual(data["worker_seed"], 12 + 2 * index)
                self.assertEqual(data["checkpoint_step"], 42)

    def test_feature_trajectory_preserves_flattened_state_and_atomic_writes(self) -> None:
        """Keep distinct feature shapes and publish only complete trajectories.

        Returns:
            None. Interrupting the state write preserves an existing episode and
            releases the staged file, including its partially appended ZIP member.
        """
        self.args.results_path = str(self.root)
        self.args.env_args["seed"] = 19
        _, batch = self._batch("features")
        save_trajectories(self.args, batch, 1, 21, [3, 4, 5])
        directory = self.root / "replays"
        path = directory / "episode_000002.npz"
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["obs"], batch["obs"][1, :2].numpy())
            np.testing.assert_array_equal(data["state"], batch["state"][1, :2].numpy())
        before = {item.name: item.read_bytes() for item in directory.iterdir()}
        with mock.patch("shutil.copyfileobj", side_effect=OSError("interrupted state write")):
            with self.assertRaisesRegex(OSError, "interrupted state write"):
                save_trajectories(self.args, batch, 1, 22, [3, 4, 5])
        self.assertEqual({item.name: item.read_bytes() for item in directory.iterdir()}, before)

    def test_trajectory_workspace_is_shared_across_workers(self) -> None:
        """Reserve export buffers on the host only when trajectory writing is requested.

        Returns:
            None. Check the exact host boundary for compact CUDA frames and the
            combined image limit for CPU rollouts and sequential worker exports.
        """
        args = self.args
        args.batch_size_run = 2
        args.image_memory_limit_mib = 1
        info = {
            "image_layout": "pixels",
            "obs_shape": (3, 224, 224),
            "image_content_shape": (224, 90),
            "state_shape": (2, 3, 224, 224),
            "n_actions": 3,
        }
        scheme, _, _ = build_episode_scheme(args, info)
        # Two compact rollouts fit in 1 MiB. The additional padded byte plane
        # and its FP32 conversion put them over the limit during export.
        check_evaluation_memory(args, scheme)
        args.save_replay = True
        with self.assertRaisesRegex(ValueError, "batch_size_run=1") as caught:
            check_evaluation_memory(args, scheme)
        self.assertIn("image_memory_limit_mib=2", str(caught.exception))
        args.image_memory_limit_mib = 2
        args.device = args.device_cnn_modules = "cuda:1"
        host = SimpleNamespace(available=224 * 224 * 5 + 3 * 224 * 90)
        vram = 2 * 4 * 2 * 3 * 224 * 90 + 3 * 224 * 224 * 4
        with mock.patch("psutil.virtual_memory", return_value=host), mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(vram, vram)
        ):
            check_evaluation_memory(args, scheme)
            host.available -= 1
            with self.assertRaisesRegex(ValueError, "Host RAM") as caught:
                check_evaluation_memory(args, scheme)
            self.assertNotIn("batch_size_run=1", str(caught.exception))
            args.save_replay = False
            check_evaluation_memory(args, scheme)

    def test_evaluation_budgets_only_simultaneous_observations(self) -> None:
        """Check frozen feature sharing, exact limits and feasible worker reductions.

        Returns:
            None. Four workers fit in 2 MiB even with large training and cache
            settings. A tighter host limit constrains the suggestion independently.
        """
        args = self.args
        args.learner = "happo_learner"
        args.batch_size_run = 4
        args.test_nepisode = 100
        args.buffer_size = args.batch_size = args.replay_burn_in_episodes = 512
        args.replay_cache_size_mib = 256
        args.image_memory_limit_mib = 2
        scheme, _ = self._batch("features")
        # Four time positions, two agents and 16,384 float32 features per agent.
        scheme["obs"]["vshape"] = 16384
        scheme["state"]["vshape"] = 32768
        check_evaluation_memory(args, scheme)

        args.image_memory_limit_mib = 1
        with self.assertRaisesRegex(ValueError, "batch_size_run=2") as caught:
            check_evaluation_memory(args, scheme)
        self.assertIn("image_memory_limit_mib=2", str(caught.exception))
        with mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(available=524288)):
            with self.assertRaisesRegex(ValueError, "batch_size_run=1") as caught:
                check_evaluation_memory(args, scheme)
            self.assertNotIn("image_memory_limit_mib=2", str(caught.exception))
            self.assertNotIn("batch_size=", str(caught.exception))
        self.assertEqual(args.batch_size_run, 4)
        args.batch_size_run = 2
        check_evaluation_memory(args, scheme)
        args.image_memory_limit_mib = 0
        with self.assertRaisesRegex(ValueError, "image_memory_limit_mib"):
            check_evaluation_memory(args, scheme)
        # Ordinary vector environments have no image budget.
        vectors, _ = self._batch("vector")
        check_evaluation_memory(args, vectors)

    def test_evaluation_budget_uses_rollout_device_and_compact_frames(self) -> None:
        """Charge raw images, object boxes and the minimum CUDA input on their devices.

        Returns:
            None. The CUDA learner stores the rollout once. A CPU learner with a
            CUDA encoder keeps only the encoder input reserve on that device.
        """
        args = self.args
        scheme, batch = self._batch()
        scheme["updet_boxes"] = {"vshape": (3, 5), "group": "agents", "dtype": torch.uint8}
        episode = batch["obs"][0].numel() + 4 * 2 * 3 * 5
        frame = 3 * 10 * 11 * 4
        args.device = args.device_cnn_modules = "cuda:1"
        with mock.patch.object(torch.cuda, "mem_get_info") as free:
            free.return_value = (episode + frame, 8192)
            check_evaluation_memory(args, scheme)
            free.assert_called_once_with(torch.device("cuda:1"))
            free.return_value = (episode + frame - 1, 8192)
            with self.assertRaisesRegex(ValueError, "VRAM on cuda:1") as caught:
                check_evaluation_memory(args, scheme)
            self.assertNotIn("batch_size_run=0", str(caught.exception))
            args.device = "cpu"
            free.return_value = (frame, 8192)
            check_evaluation_memory(args, scheme)
            free.return_value = (frame - 1, 8192)
            with self.assertRaisesRegex(ValueError, "VRAM on cuda:1"):
                check_evaluation_memory(args, scheme)

    def test_feature_budget_and_direct_batches(self) -> None:
        """Charge frozen features once and preserve aligned on-policy collection widths."""
        args = self.args
        args.replay_storage = "ram"
        args.replay_compression = "auto"
        args.image_memory_limit_mib = 1
        args.batch_size_run = args.batch_size = args.buffer_size = 4
        scheme, _ = self._batch("features")
        # Each episode has 0.5 MiB of features. Its state is a view.
        scheme["obs"]["vshape"] = 16384
        scheme["state"]["vshape"] = 32768
        with self.assertRaisesRegex(ValueError, "batch_size=2 and batch_size_run=2") as caught:
            replay_scheme(args, scheme, True, True)
        self.assertNotIn("replay_storage=disk", str(caught.exception))
        args.batch_size_run = args.batch_size = 2
        replay_scheme(args, scheme, True, True)
        with self.assertRaisesRegex(ValueError, "image_memory_limit_mib=1"):
            replay_scheme(args, scheme, False, False)
        # Ordinary vector environments do not inherit an image-only budget.
        scheme, _ = self._batch("vector")
        scheme["obs"]["vshape"] = 16384
        replay_scheme(args, scheme, False, False)

    def test_cuda_transfer_and_batch_recommendation(self) -> None:
        """Budget the learner's CUDA sample separately from CPU replay, using its device."""
        args = self.args
        args.device = args.device_cnn_modules = "cuda:1"
        args.replay_storage = "ram"
        args.replay_compression = "none"
        args.batch_size = args.buffer_size = 4
        scheme, _ = self._batch("features")
        scheme["obs"]["vshape"] = 16384
        scheme["state"]["vshape"] = 32768
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(1572864, 8388608)) as free:
            with self.assertRaisesRegex(ValueError, "batch_size=2") as caught:
                replay_scheme(args, scheme, False, False)
            self.assertIn("cuda:1", str(caught.exception))
            self.assertNotIn("- buffer_size=", str(caught.exception))
            free.assert_called_once_with(torch.device("cuda:1"))
            args.batch_size = 2
            replay_scheme(args, scheme, False, False)

    def test_combined_budget_counts_cpu_and_cuda_samples_during_transfer(self) -> None:
        """Check the combined limit independently of the physical device limits.

        Returns:
            None. A half-MiB feature episode contributes once per live copy.
            Each proposed reduction must work when passed back to the planner.
        """
        args = self.args
        args.replay_storage = "ram"
        args.replay_compression = "auto"
        args.buffer_size = 5
        args.image_memory_limit_mib = 4
        scheme, _ = self._batch("features")
        scheme["obs"]["vshape"] = 16384
        scheme["state"]["vshape"] = 32768
        # Five stored episodes, one rollout and one two-episode sample fit exactly
        # on a single device. Moving that sample needs another MiB temporarily.
        replay_scheme(args, scheme, False, False)
        args.device = args.device_cnn_modules = "cuda:1"
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(4 * 1024**2, 2**30)):
            args.buffer_cpu_only = False
            replay_scheme(args, scheme, False, False)
            args.buffer_cpu_only = True
            with self.assertRaisesRegex(ValueError, r"5\.00 MiB required") as caught:
                replay_scheme(args, scheme, False, False)
            message = str(caught.exception)
            self.assertIn("Host RAM: 3.50 MiB required", message)
            self.assertIn("VRAM on cuda:1 (minimum): 1.50 MiB required", message)
            self.assertIn("image_memory_limit_mib=5", message)
            self.assertIn("  - batch_size=1", message)
            self.assertIn("  - buffer_size=3", message)
            args.batch_size = 1
            replay_scheme(args, scheme, False, False)
            args.batch_size = 2
            args.buffer_size = 3
            replay_scheme(args, scheme, False, False)

    def test_full_ring_view_on_the_learner_device(self) -> None:
        """Charge a dense uniform ring once on CPU and on the learner's CUDA device.

        Returns:
            None. Check the exact storage boundary and the suggested capacity.
            A smaller sample and a prioritized draw must still allocate copies.
        """
        args = self.args
        args.replay_storage = "ram"
        args.replay_compression = "none"
        args.batch_size = args.buffer_size = 3
        args.image_memory_limit_mib = 2
        scheme, _ = self._batch("features")
        scheme["obs"]["vshape"] = 16384
        scheme["state"]["vshape"] = 32768
        # Four frames per episode and two agents give 512 KiB per episode.
        # One rollout and the three replay slots use exactly 2 MiB.
        limit = 2 * 1024**2
        for device in ("cpu", "cuda:1"):
            args.device = args.device_cnn_modules = device
            args.buffer_cpu_only = device == "cpu"
            host = SimpleNamespace(available=limit if device == "cpu" else 0)
            memory = mock.patch("psutil.virtual_memory", return_value=host)
            gpu = mock.patch.object(torch.cuda, "mem_get_info", return_value=(limit, limit))
            with self.subTest(device=device), memory, gpu as free:
                replay_scheme(args, scheme, False, False)
                for settings, message in (
                    ({"buffer_size": 4}, "  - buffer_size=3"),
                    ({"batch_size": 2}, r"3\.00 MiB required"),
                    ({"prioritized_buffer": True}, r"3\.50 MiB required"),
                ):
                    with mock.patch.multiple(args, **settings), self.assertRaisesRegex(
                        ValueError,
                        message,
                    ):
                        replay_scheme(args, scheme, False, False)

                # Exceed only the physical limit on the device holding the ring.
                if device == "cpu":
                    host.available -= 1
                resource = "Host RAM" if device == "cpu" else "VRAM on cuda:1"
                free.return_value = (limit - 1, limit)
                with self.assertRaisesRegex(ValueError, resource):
                    replay_scheme(args, scheme, False, False)

    def test_uniform_full_ring_transfer_reuses_host_storage(self) -> None:
        """Distinguish a dense uniform slice from a prioritized gather.

        Returns:
            None. Shrinking the ring to the sample size removes the host copy
            only for the uniform sampler. Its CUDA destination still needs space.
        """
        args = self.args
        args.replay_storage = "ram"
        args.replay_compression = "none"
        args.batch_size = 3
        args.image_memory_limit_mib = 4
        scheme, batch = self._batch("features")
        for prioritized in (False, True):
            replay = self._buffer(scheme, prioritized)
            replay.insert_episode_batch(batch)
            sample = replay.sample(3)[1] if prioritized else replay.sample(3)
            self.assertEqual(sample["obs"].data_ptr() == replay["obs"].data_ptr(), not prioritized)

        scheme["obs"]["vshape"] = 16384
        scheme["state"]["vshape"] = 32768
        args.device = args.device_cnn_modules = "cuda"
        args.prioritized_buffer = False
        args.buffer_size = 4
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(2 * 1024**2, 2**30)):
            with self.assertRaisesRegex(ValueError, "  - buffer_size=3") as caught:
                replay_scheme(args, scheme, False, False)
            self.assertNotIn("  - batch_size=2", str(caught.exception))
            args.buffer_size = args.batch_size
            host = SimpleNamespace(available=3 * 512 * 1024)
            with mock.patch("psutil.virtual_memory", return_value=host):
                replay_scheme(args, scheme, False, False)
            args.prioritized_buffer = True
            with self.assertRaisesRegex(ValueError, r"5\.00 MiB required"):
                replay_scheme(args, scheme, False, False)

    def test_compressed_replay_reserves_the_larger_of_decode_and_transfer(self) -> None:
        """Reproduce the cropped QMIX transfer peak without allocating large tensors.

        Returns:
            None. The configured limit protects both copies, including during
            batch-size search. Only the CPU sample and codec affect free host RAM.
        """
        args = self.args
        args.device = args.device_cnn_modules = "cuda"
        args.replay_storage = "ram"
        args.replay_compression = "auto"
        args.image_memory_limit_mib = 120
        args.episode_limit = 125
        args.buffer_size = 10
        args.batch_size = 8
        info = {
            "image_layout": "pixels",
            "image_content_shape": (224, 59),
            "obs_shape": (3, 224, 224),
            "state_shape": (2, 3, 224, 224),
            "n_actions": 3,
        }
        scheme, _, _ = build_episode_scheme(args, info)
        episode = 126 * 2 * 3 * 224 * 59
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(2**30, 2**30)):
            with self.assertRaisesRegex(ValueError, r"161\.98 MiB required") as caught:
                replay_scheme(args, scheme, False, False)
            message = str(caught.exception)
            self.assertIn("  - batch_size=5", message)
            self.assertIn("image_memory_limit_mib=162 (minimum for live buffers)", message)
            self.assertIn("extra room for compressed replay records", message)
            args.batch_size = 6
            with self.assertRaises(ValueError):
                replay_scheme(args, scheme, False, False)
            for batch in (5, 2):
                args.batch_size = batch
                options = replay_scheme(args, scheme, False, False)["obs"]["replay_store"]
                peak = (1 + batch + max(3, batch)) * episode
                self.assertEqual(options.limit, 120 * 1024**2 - peak)
                self.assertEqual(options.reserve, (batch + 3) * episode)
            # Disk prefetch adds a fourth decoding slot. The cache stays live.
            args.replay_storage = "disk"
            args.image_memory_limit_mib = 67
            with self.assertRaisesRegex(ValueError, "  - replay_cache_size_mib=0") as caught:
                replay_scheme(args, scheme, False, False)
            self.assertNotIn("compressed replay records", str(caught.exception))
            args.replay_cache_size_mib = 0
            replay_scheme(args, scheme, False, False)

    def test_cuda_transfer_and_ppo_preparation_do_not_overlap(self) -> None:
        """Compare the transfer peak with the subsequent PPO image workspace.

        Returns:
            None. The dense shuffle dominates with two partitions. An indexed
            CNN gather makes transfer the largest stage for the same rollout.
        """
        args = self.args
        scheme = self._transformer_scheme("mat_learner")
        args.device = args.device_cnn_modules = "cuda"
        args.replay_compression = "zlib"
        args.ppo_num_minibatches = 2
        args.buffer_size = args.batch_size = 4
        args.image_memory_limit_mib = 5
        episode = 384 * 1024
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(2**30, 2**30)):
            for cap, temporary in ((0, 36 * 48 * 1024), (2, 4 * episode)):
                args.cnn_microbatch_size = cap
                options = replay_scheme(args, scheme, True, False)["obs"]["replay_store"]
                # Two rollout episodes and four samples stay live throughout.
                self.assertEqual(options.limit, 5 * 1024**2 - 6 * episode - temporary)
                self.assertEqual(options.reserve, 7 * episode)

    def test_disk_changes_and_compression_estimate(self) -> None:
        """Check the selected volume before overwriting, including a changing space budget."""
        scheme, batch = self._batch()
        with mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=0)) as usage:
            with self.assertRaisesRegex(ValueError, "replay_storage_path"):
                self._buffer(scheme)
            self.assertEqual(usage.call_args.args[0], self.root.resolve())
        replay = self._buffer(scheme)
        batch["obs"].zero_()
        replay.insert_episode_batch(batch[:2])
        before = replay.store.used
        with mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(ValueError, "Observed compression") as caught:
                replay.insert_episode_batch(batch[2:])
            self.assertIn("Estimated", str(caught.exception))
            self.assertIn("replay_storage_path", str(caught.exception))
            self.assertEqual(replay.buffer_index, 2)
            self.assertEqual(replay.store.used, before)
            # Replacing an equally sized record requires no net growth.
            replay.store.write("obs", 0, batch["obs"][0])

    def test_live_ram_and_disk_cache_recommendations(self) -> None:
        """A reduced cache must fit, and decreased free RAM must constrain later writes."""
        scheme, batch = self._batch()
        self.args.image_memory_limit_mib = 1
        with self.assertRaisesRegex(ValueError, "replay_cache_size_mib=0"):
            self._buffer(scheme)
        self.args.replay_cache_size_mib = 0
        self._buffer(scheme)
        self.args.replay_storage = "ram"
        replay = self._buffer(scheme)
        replay.insert_episode_batch(batch[:1])
        before = replay.store.used
        with mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(available=0)):
            with self.assertRaisesRegex(ValueError, "Free host RAM") as caught:
                replay.insert_episode_batch(batch[1:2])
        self.assertNotIn("For this write alone", str(caught.exception))
        self.assertEqual(replay.store.used, before)
        torch.testing.assert_close(replay[:1]["obs"], batch["obs"][:1])

    def test_disk_capacity_respects_warmup_and_batch(self) -> None:
        """Recommend valid settings when only one complete record fits on disk."""
        scheme, batch = self._batch()
        self.args.replay_compression = "none"
        for warm_up in (0, 2):
            self.args.replay_burn_in_episodes = warm_up
            replay = self._buffer(scheme)
            replay.insert_episode_batch(batch[:1])
            with mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaises(ValueError) as caught:
                    replay.insert_episode_batch(batch[2:])
            message = str(caught.exception)
            if warm_up:
                self.assertNotIn("buffer_size=1", message)
                self.assertIn("warm-up require at least 2", message)
            else:
                self.assertIn("buffer_size=1 and batch_size=1", message)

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
