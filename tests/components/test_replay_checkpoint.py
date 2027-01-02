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
from pymarlzooplus.utils.runtime import checkpoint_rng
from tests.helpers.warning_checks import expect_warning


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
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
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

    def _uniform_buffer(self, capacity: int = 7, length: int = 3) -> ReplayBuffer:
        """Allocate uniform replay with the fixture's configured burn-in.

        Args:
            capacity: Number of episodes the ring can hold.
            length: Time positions per episode including the final observation.

        Returns:
            An empty CPU buffer for checkpoint comparisons.
        """
        return ReplayBuffer(
            self.scheme, {}, capacity, length, burn_in_period=self.args.replay_burn_in_episodes
        )

    def test_partial_uniform_storage_and_empty_checkpoint(self) -> None:
        """Only occupied rows should reach disk, including after PPO clears replay.

        Returns:
            None. Verify identical samples, restored burn-in and the next insertion.
        """
        first = self._uniform_buffer()
        with self.assertRaisesRegex(FileNotFoundError, "replay_buffer.npz"):
            load_replay_buffer(self.directory, first, self.args)
        first.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, first, self.args)
        with np.load(Path(self.directory) / "replay_buffer.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["transition.obs.0"].size, self.batch["obs"].numel())
        sample = first.sample(3)
        restored = self._uniform_buffer()
        self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
        self.assertEqual((restored.buffer_index, restored.episodes_in_buffer), (5, 5))
        self.assertTrue(torch.equal(restored.sample(3)["id"], sample["id"]))
        self.assertTrue(torch.equal(restored["state"][:5], self.batch["state"]))
        restored.insert_episode_batch(self.batch[:1])
        self.assertEqual(restored["id"][5].item(), 0)
        restored.clear()
        save_replay_buffer(self.directory, restored, self.args)
        empty = self._uniform_buffer()
        self.assertTrue(load_replay_buffer(self.directory, empty, self.args))
        self.assertFalse(empty.can_sample(1))
        self.assertEqual(empty.buffer_index, 0)
        self.assertFalse(empty["filled"].any())

    def test_replay_restores_all_training_draws(self) -> None:
        """Check sampler, policy and cached Gaussian draws for both replay modes.

        Returns:
            None. Saving consumes no draws and loading supersedes the restart seed.
        """
        for prioritized in (False, True):
            with self.subTest(prioritized=prioritized):
                cls = PrioritizedReplayBuffer if prioritized else ReplayBuffer
                options = {"alpha": 0.6} if prioritized else {}
                first = cls(self.scheme, {}, 7, 3, **options)
                first.insert_episode_batch(self.batch)
                random.seed(81)
                np.random.seed(81)
                torch.manual_seed(81)
                random.gauss(0, 1)
                np.random.normal()
                before = torch.get_rng_state()
                save_replay_buffer(self.directory, first, self.args)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                python_draw = random.gauss(0, 1)
                numpy_draw = np.random.normal()
                actions = torch.multinomial(torch.ones(8, 4), 1)
                random.seed(99)
                np.random.seed(99)
                torch.manual_seed(99)
                restored = cls(self.scheme, {}, 7, 3, **options)
                load_replay_buffer(self.directory, restored, self.args)
                self.assertEqual(random.gauss(0, 1), python_draw)
                self.assertEqual(np.random.normal(), numpy_draw)
                self.assertTrue(torch.equal(torch.multinomial(torch.ones(8, 4), 1), actions))

    def test_process_checkpoint_respects_initialized_devices(self) -> None:
        """Check lazy CUDA handling on CPU and actual device draws when available.

        Returns:
            None. No CUDA state access occurs on the CPU-only path. Initialized
            devices continue their independent sequences after a round trip.
        """
        with mock.patch.object(torch.cuda, "is_initialized", return_value=False):
            with mock.patch.object(torch.cuda, "get_rng_state_all") as capture:
                state = checkpoint_rng.capture_process_rng()
                self.assertEqual(state["cuda"], [])
                checkpoint_rng.restore_process_rng(state)
                capture.assert_not_called()
                with expect_warning(RuntimeWarning, "CUDA device count"):
                    checkpoint_rng.restore_process_rng(dict(state, cuda=["AAAA"]))
        if torch.cuda.is_available():
            devices = [f"cuda:{index}" for index in range(torch.cuda.device_count())]
            with torch.random.fork_rng():
                state = checkpoint_rng.capture_process_rng()
                self.assertEqual(len(state["cuda"]), len(devices))
                expected = [torch.rand(8, device=device) for device in devices]
                checkpoint_rng.restore_process_rng(state)
                for device, draw in zip(devices, expected):
                    self.assertTrue(torch.equal(draw, torch.rand(8, device=device)))

    def test_replay_rejects_old_or_incomplete_random_state(self) -> None:
        """Reject legacy and damaged archives without installing partial generator states.

        Returns:
            None. Missing reporting metadata, mismatched training state or
            damaged random streams cannot change the caller's next draws.
        """
        save_replay_buffer(self.directory, self._uniform_buffer(), self.args)
        path = Path(self.directory) / "replay_buffer.npz"
        with np.load(path, allow_pickle=False) as archive:
            contents = dict(archive)
        metadata = json.loads(contents["metadata"].item())
        self.assertEqual(metadata["schema"]["version"], 6)
        self.assertIsNone(metadata["reporting"])
        self.assertIsNone(metadata["evaluation"])
        rng = metadata["rng"]
        for invalid in (
            dict(metadata, schema=dict(metadata["schema"], version=2)),
            dict(metadata, schema=dict(metadata["schema"], version=3)),
            dict(metadata, schema=dict(metadata["schema"], version=4)),
            dict(metadata, schema=dict(metadata["schema"], version=5)),
            {key: value for key, value in metadata.items() if key != "reporting"},
            dict(metadata, reporting={"step": 1}),
            {key: value for key, value in metadata.items() if key != "evaluation"},
            dict(metadata, evaluation={"last_step": 1}),
            {key: value for key, value in metadata.items() if key != "rng"},
            dict(metadata, rng={key: value for key, value in rng.items() if key != "cuda"}),
            dict(metadata, rng=dict(rng, cpu="AAAA")),
            dict(metadata, rng=dict(rng, numpy=["MT19937", [], 0, 0, 0.0])),
            dict(metadata, rng=dict(rng, python=None)),
        ):
            contents["metadata"] = np.asarray(json.dumps(invalid))
            np.savez(path, **contents)
            random.seed(91)
            np.random.seed(91)
            torch.manual_seed(91)
            before = torch.get_rng_state()
            with self.assertRaisesRegex(ValueError, "replay|random|RNG"):
                load_replay_buffer(self.directory, self._uniform_buffer(), self.args)
            self.assertEqual(random.random(), random.Random(91).random())
            self.assertEqual(np.random.random(), np.random.RandomState(91).random())
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_resume_requires_policy_and_storage_metadata(self) -> None:
        """Reject unmarked rollouts for every learner, including PPO.

        Returns:
            None: A valid partial collection restores before the metadata checks.
        """
        for learner in ("happo_learner", "ppo_learner", "q_learner"):
            with self.subTest(learner=learner):
                self.args.learner = learner
                first = self._uniform_buffer()
                first.insert_episode_batch(self.batch[:1])
                save_replay_buffer(self.directory, first, self.args)
                restored = self._uniform_buffer()
                self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
                self.assertEqual(restored.episodes_in_buffer, 1)
                path = Path(self.directory) / "replay_buffer.npz"
                with np.load(path, allow_pickle=False) as archive:
                    contents = dict(archive)
                metadata = json.loads(contents["metadata"].item())
                for key in ("on_policy", "records"):
                    with self.subTest(missing=key):
                        incomplete = metadata.copy()
                        del incomplete[key]
                        contents["metadata"] = np.asarray(json.dumps(incomplete))
                        np.savez(path, **contents)
                        target = self._uniform_buffer()
                        with self.assertRaisesRegex(ValueError, key):
                            load_replay_buffer(self.directory, target, self.args)
                        self.assertEqual(target.episodes_in_buffer, 0)

    def test_invalid_ring_metadata_fails_before_insertion(self) -> None:
        """Check malformed JSON values that compare equal to integer indices.

        Returns:
            None. A bad cursor cannot be accepted at load only to crash the next
            insertion. Invalid priority masses never reach the live sampler.
        """
        first = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, 1.0)
        first.insert_episode_batch(self.batch[:1])
        save_replay_buffer(self.directory, first, self.args)
        # A numeric option specified as 1 instead of 1.0 is still the same
        # exponent. A JSON Boolean in the stored schema is never a number.
        equivalent = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, 1)
        self.assertTrue(load_replay_buffer(self.directory, equivalent, self.args))
        path = Path(self.directory) / "replay_buffer.npz"
        with np.load(path, allow_pickle=False) as archive:
            contents = dict(archive)
        metadata = json.loads(contents["metadata"].item())
        invalid = [
            {"schema": dict(metadata["schema"], version=6.0)},
            {"schema": dict(metadata["schema"], alpha=True)},
            {"maximum": True},
            {"maximum": 0.5},
            {"maximum": None},
        ]
        for field in ("size", "cursor"):
            invalid.extend({field: value} for value in (True, 1.0, None))
        for change in invalid:
            with self.subTest(change=change):
                contents["metadata"] = np.asarray(json.dumps(dict(metadata, **change)))
                np.savez(path, **contents)
                target = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, 1.0)
                with self.assertRaisesRegex(ValueError, "replay"):
                    load_replay_buffer(self.directory, target, self.args)
                self.assertEqual(target.episodes_in_buffer, 0)
                self.assertEqual(target.proportional.tree.filled_size(), 0)
        contents["metadata"] = np.asarray(json.dumps(metadata))
        for weight in (True, "1.0", 2.0):
            with self.subTest(weight=weight):
                contents["priorities"] = np.asarray([weight])
                np.savez(path, **contents)
                target = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, 1.0)
                with self.assertRaisesRegex(ValueError, "replay priorities"):
                    load_replay_buffer(self.directory, target, self.args)

        full = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, 1.0)
        full.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, full, self.args)
        with np.load(path, allow_pickle=False) as archive:
            contents = dict(archive)
        metadata = json.loads(contents["metadata"].item())
        contents["metadata"] = np.asarray(json.dumps(dict(metadata, maximum=1e308)))
        contents["priorities"] = np.full(3, 1e308)
        np.savez(path, **contents)
        target = PrioritizedReplayBuffer(self.scheme, {}, 3, 3, 1.0)
        with self.assertRaisesRegex(ValueError, "total mass"):
            load_replay_buffer(self.directory, target, self.args)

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
        scheme = dict(
            self.scheme,
            obs={"vshape": 2, "image_layout": "pixels", "dtype": torch.uint8},
            state={"vshape": 2, "dtype": torch.uint8},
        )
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        first = ReplayBuffer(scheme, {}, 5, 3, device=device)
        first.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, first, self.args)
        with np.load(Path(self.directory) / "replay_buffer.npz", allow_pickle=False) as archive:
            self.assertNotIn("transition.state.0", archive)
            self.assertEqual(archive["transition.obs.0"].dtype, np.uint8)
        restored = ReplayBuffer(scheme, {}, 5, 3)
        load_replay_buffer(self.directory, restored, self.args)
        self.assertIs(restored["state"], restored["obs"])
        self.assertEqual(restored["obs"].dtype, torch.uint8)
        torch.testing.assert_close(restored["obs"], self.batch["obs"].to(torch.uint8))

    def test_emc_rebuilds_index_and_restores_discount_mass(self) -> None:
        """Preserve deferred lookup visibility without serializing a library-specific tree.

        Returns:
            None. A pending key becomes searchable only after the scheduled refresh.
        """
        self.args.name = "emc"
        first = self._uniform_buffer()
        memory = EpisodicMemoryBuffer(self.args, self.scheme)
        key = np.array([3.0, 4.0], dtype=np.float32)
        memory.ec_buffer.add(key, 11.0, 2.0)
        memory.lookup_count = 9
        self.assertIsNone(memory.ec_buffer.peek(key, None, False))
        save_replay_buffer(self.directory, first, self.args, memory)
        recovered = EpisodicMemoryBuffer(self.args, self.scheme)
        pending = np.array([1.0, 2.0], dtype=np.float32)
        recovered.ec_buffer.add(pending, 100.0)
        restored = self._uniform_buffer()
        load_replay_buffer(self.directory, restored, self.args, recovered)
        self.assertEqual(recovered.lookup_count, 9)
        self.assertEqual(recovered.ec_buffer.tm, memory.ec_buffer.tm)
        self.assertEqual(recovered.ec_buffer.discount_mass[0], 2.0)
        self.assertIsNone(recovered.ec_buffer.peek(key, None, False))
        self.assertIsNone(recovered.ec_buffer.peek(pending, 1000.0, True))
        self.assertEqual(recovered.ec_buffer.peek(key, 10.0, True), 11.0)
        self.assertEqual(recovered.ec_buffer.curr_capacity, 1)
        recovered.update_kdtree()
        self.assertEqual(recovered.ec_buffer.peek(key, None, False), 11.0)
        self.assertEqual(recovered.ec_buffer.peek(key, 13.0, True), 13.0)
        self.assertEqual(recovered.ec_buffer.peek(key, None, False), 13.0)

    def test_emc_interrupted_refresh_after_eviction(self) -> None:
        """Keep published keys and pending replacements distinct in a full memory.

        Returns:
            None. Both copies see identical hits, recency and subsequent eviction.
        """
        self.args.name = "emc"
        self.args.emdqn_buffer_size = 3
        replay = self._uniform_buffer()
        original = EpisodicMemoryBuffer(self.args, self.scheme)
        keys = np.arange(10, dtype=np.float32).reshape(5, 2)
        original.ec_buffer.add(keys[0], 1)
        original.ec_buffer.add(keys[1], 2)
        original.update_kdtree()
        original.ec_buffer.add(keys[2], 3)
        original.ec_buffer.add(keys[3], 4)
        save_replay_buffer(self.directory, replay, self.args, original)
        restored = EpisodicMemoryBuffer(self.args, self.scheme)
        load_replay_buffer(self.directory, self._uniform_buffer(), self.args, restored)
        for memory in (original, restored):
            table = memory.ec_buffer
            self.assertEqual(
                [table.peek(key, None, False) for key in keys[:4]], [None, 2, None, None]
            )
            self.assertEqual(table.peek(keys[3], 7, True), 7)
            table.add(keys[4], 5)
            memory.update_kdtree()
            self.assertEqual(
                [table.peek(key, None, False) for key in keys], [None, 2, None, 7, 5]
            )
        np.testing.assert_array_equal(original.ec_buffer.lru, restored.ec_buffer.lru)

    def test_emc_rejects_inconsistent_index_metadata(self) -> None:
        """Corrupt the pending mask of a key that has never been indexed.

        Returns:
            None. Loading fails before replay can be sampled.
        """
        self.args.name = "emc"
        memory = EpisodicMemoryBuffer(self.args, self.scheme)
        memory.ec_buffer.add(np.array([1.0, 2.0], dtype=np.float32), 1.0)
        save_replay_buffer(self.directory, self._uniform_buffer(), self.args, memory)
        path = Path(self.directory) / "replay_buffer.npz"
        with np.load(path, allow_pickle=False) as archive:
            contents = dict(archive)
        contents["emc.pending"][0] = False
        np.savez(path, **contents)
        target = self._uniform_buffer()
        with self.assertRaisesRegex(ValueError, "EMC checkpoint index"):
            load_replay_buffer(self.directory, target, self.args, memory)
        self.assertEqual(target.episodes_in_buffer, 0)

    def test_replay_rejects_same_shape_changes_in_meaning(self) -> None:
        """Reject conflicting learner, EOI, reward, request and observation settings.

        Returns:
            None. Execution options and an explicit default for native
            coordinates permit a resume. A change of coordinate units fails.
        """
        self.args.name = "eoi"
        self.args.eoi_mode = "exploration"
        self.args.env_args.update(
            key="rware:rware-tiny-2ag-hard-v1",
            msg_bits=1,
            rware_request_replacement="off_goal",
            reward_type="shaped",
            partial_observation=False,
            reward_scalarisation="sum",
        )
        replay = self._uniform_buffer()
        replay.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, replay, self.args)
        self.args.env_args.update(
            seed=45,
            render=True,
            image_encoder_use_cuda=False,
            normalised_coordinates=False,
        )
        self.assertTrue(load_replay_buffer(self.directory, self._uniform_buffer(), self.args))
        for field, value in (("learner", "maven_learner"), ("eoi_mode", "reward_shaping")):
            with self.subTest(field=field), mock.patch.object(self.args, field, value):
                with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                    load_replay_buffer(self.directory, self._uniform_buffer(), self.args)
        for change in (
            {"reward_type": "sparse"},
            {"partial_observation": True},
            {"normalised_coordinates": True},
            {"reward_scalarisation": "mean"},
            {"msg_bits": 2},
            {"rware_request_replacement": "original"},
        ):
            with self.subTest(change=change), mock.patch.dict(self.args.env_args, change):
                with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                    load_replay_buffer(self.directory, self._uniform_buffer(), self.args)

    def test_mpe_team_score_replay_requires_scalar_units(self) -> None:
        """Apply the effective reward scale when a scenario overrides a registered ID.

        Returns:
            None. Current scalar rewards load under either reduction. Former
            multiplied rewards are rejected before inserting any episode.
        """
        replay = self._uniform_buffer()
        replay.insert_episode_batch(self.batch)
        path = Path(self.directory) / "replay_buffer.npz"
        for scenario, options in (
            ("simple_doublespread", {"N": 4}),
            ("simple_speaker_listener", {}),
            ("climbing_spread", {}),
            ("simple_spread", {"n_agents_landmarks": 5}),
            ("simple_reference", {}),
        ):
            with self.subTest(scenario=scenario):
                self.args.env_args = dict(
                    key="mpe:CooperativePredatorPrey-v0",
                    scenario_name=scenario,
                    world_options=options,
                    reward_scalarisation="mean",
                )
                save_replay_buffer(self.directory, replay, self.args)
                self.args.env_args["reward_scalarisation"] = "sum"
                restored = self._uniform_buffer()
                self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
                with np.load(path, allow_pickle=False) as archive:
                    contents = dict(archive)
                metadata = json.loads(contents["metadata"].item())
                for old_mode in ("sum", "mean"):
                    metadata["schema"]["environment"]["reward_scalarisation"] = old_mode
                    contents["metadata"] = np.asarray(json.dumps(metadata))
                    np.savez(path, **contents)
                    target = self._uniform_buffer()
                    with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                        load_replay_buffer(self.directory, target, self.args)
                    self.assertEqual(target.episodes_in_buffer, 0)

    def test_shared_team_score_replay_rejects_doubled_rewards(self) -> None:
        """Keep multiplied scores, repeated penalties and missed deliveries out of replay.

        Returns:
            None. Current replay restores the episode. Removing a reward or
            movement marker recreates an old schema and fails before insertion.
            Space Invaders still accepts its original schema.
        """
        replay = self._uniform_buffer()
        replay.insert_episode_batch(self.batch)
        path = Path(self.directory) / "replay_buffer.npz"
        for env, key in (
            ("capturetarget", "CaptureTarget-6x6-1t-2a-v0"),
            ("boxpushing", "BoxPushing-6x6-2a-v0"),
            ("pettingzoo", "pistonball_v6"),
            ("pettingzoo", "cooperative_pong_v5"),
            ("pettingzoo", "entombed_cooperative_v3"),
            ("pettingzoo", "space_invaders_v2"),
        ):
            with self.subTest(key=key):
                self.args.env = env
                self.args.env_args = {"key": key}
                save_replay_buffer(self.directory, replay, self.args)
                restored = self._uniform_buffer()
                self.assertTrue(load_replay_buffer(self.directory, restored, self.args))
                self.assertEqual(restored.episodes_in_buffer, replay.episodes_in_buffer)
                with np.load(path, allow_pickle=False) as archive:
                    contents = dict(archive)
                metadata = json.loads(contents["metadata"].item())
                settings = metadata["schema"]["environment"]
                if key == "space_invaders_v2":
                    self.assertNotIn("reward_scalarisation", settings)
                    continue
                markers = {"reward_scalarisation": "team_score"}
                if env == "boxpushing":
                    markers["collision_rule"] = "one_penalty_per_agent"
                    markers["delivery_rule"] = "stop_at_goal"
                for field, value in markers.items():
                    self.assertEqual(settings.pop(field), value)
                    contents["metadata"] = np.asarray(json.dumps(metadata))
                    np.savez(path, **contents)
                    target = self._uniform_buffer()
                    with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                        load_replay_buffer(self.directory, target, self.args)
                    self.assertEqual(target.episodes_in_buffer, 0)
                    settings[field] = value

    def test_multi_speaker_listener_replay_uses_the_effective_pair_reduction(self) -> None:
        """Honor a scenario override and reject rewards from a different scale.

        Returns:
            None. Only the matching reduction loads the stored episode.
            A previous per-agent sum fails before any replay insertion.
        """
        self.args.env_args = dict(
            key="mpe:SimpleSpread-3-v0",
            scenario_name="multi_speaker_listener",
            reward_scalarisation="sum",
        )
        replay = self._uniform_buffer()
        replay.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, replay, self.args)
        self.assertTrue(load_replay_buffer(self.directory, self._uniform_buffer(), self.args))
        path = Path(self.directory) / "replay_buffer.npz"
        with np.load(path, allow_pickle=False) as archive:
            contents = dict(archive)
        metadata = json.loads(contents["metadata"].item())
        target = self._uniform_buffer()
        with mock.patch.dict(self.args.env_args, reward_scalarisation="mean"):
            with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                load_replay_buffer(self.directory, target, self.args)
        self.assertEqual(target.episodes_in_buffer, 0)

        metadata["schema"]["environment"]["reward_scalarisation"] = "sum"
        contents["metadata"] = np.asarray(json.dumps(metadata))
        np.savez(path, **contents)
        with self.assertRaisesRegex(ValueError, "Incompatible replay"):
            load_replay_buffer(self.directory, target, self.args)
        self.assertEqual(target.episodes_in_buffer, 0)

    def test_replay_retains_the_selected_mpe_reward_rule(self) -> None:
        """Keep replay consistent across reward, reset and movement rules.

        Returns:
            None. A missing option means the original rule. Loading either
            mode into the other fails before inserting any episode.
        """
        replay = self._uniform_buffer()
        replay.insert_episode_batch(self.batch)
        for key, field in (
            ("mpe:SimpleSpread-v0", "mpe_spread_exclude_self_collisions"),
            ("mpe:SimpleWorldComm-v0", "mpe_world_comm_food_proximity"),
            ("mpe:MultiSpeakerListener-v0", "mpe_multi_speaker_listener_linear_cutoff"),
            ("mpe:MultiSpeakerListener-v0", "mpe_multi_speaker_listener_avoid_initial_bonus"),
            ("mpe:ClimbingSpread-v0", "mpe_climbing_spread_require_overlap"),
            ("mpe:ClimbingSpread-v0", "mpe_climbing_spread_prefer_shared"),
            ("mpe:DoubleSpread-4ag-v0", "mpe_double_spread_unique_agents"),
            ("mpe:CooperativePredatorPrey-v0", "mpe_predator_prey_avoid_initial_capture"),
            ("mpe:DoubleSpread-4ag-v0", "mpe_double_spread_avoid_positive_start"),
            ("mpe:ClimbingSpread-v0", "mpe_climbing_spread_avoid_positive_start"),
            ("mpe:SimpleAdversary-v0", "mpe_simple_adversary_avoid_positive_start"),
            ("mpe:SimpleTag-v0", "mpe_simple_tag_avoid_positive_start"),
            ("mpe:SimpleWorldComm-v0", "mpe_world_comm_avoid_positive_start"),
            ("mpe:SparsePredatorPrey-v0", "mpe_sparse_predator_prey_avoid_initial_capture"),
            ("CaptureTarget-6x6-1t-2a-v0", "avoid_initial_capture"),
            ("CaptureTarget-6x6-1t-2a-v0", "tgt_wrapped_distance"),
            ("CaptureTarget-6x6-1t-2a-v0", "tgt_avoid_all_agents"),
            ("BoxPushing-6x6-2a-v0", "observe_initial_cell"),
            ("BoxPushing-6x6-2a-v0", "avoid_initial_overlap"),
            ("BoxPushing-6x6-2a-v0", "simultaneous_moves"),
        ):
            with self.subTest(key=key, field=field):
                self.args.env = "gymma" if key.startswith("mpe:") else key.partition("-")[0].lower()
                self.args.env_args = {"key": key}
                save_replay_buffer(self.directory, replay, self.args)
                for enabled in (False, True):
                    self.args.env_args[field] = enabled
                    target = self._uniform_buffer()
                    self.assertTrue(load_replay_buffer(self.directory, target, self.args))
                    self.assertEqual(target.episodes_in_buffer, replay.episodes_in_buffer)
                    self.args.env_args[field] = not enabled
                    rejected = self._uniform_buffer()
                    with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                        load_replay_buffer(self.directory, rejected, self.args)
                    self.assertEqual(rejected.episodes_in_buffer, 0)
                    save_replay_buffer(self.directory, replay, self.args)

    def test_replay_rejects_a_changed_lbf_action_mask(self) -> None:
        """Keep stored actions and initial states consistent with future episodes.

        Returns:
            None. Each LBF change rejects the saved buffer before insertion.
        """
        self.args.env_args.update(
            key="lbforaging:Foraging-2s-11x11-3p-2f-coop-v3",
            lbf_action_mask="native",
            lbf_food_placement="exact",
            lbf_v3_loading="joint",
        )
        replay = self._uniform_buffer()
        replay.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, replay, self.args)
        for key, value in (
            ("lbf_action_mask", "all"),
            ("lbf_food_placement", "native"),
            ("lbf_v3_loading", "native"),
        ):
            with self.subTest(key=key), mock.patch.dict(self.args.env_args, {key: value}):
                target = self._uniform_buffer()
                with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                    load_replay_buffer(self.directory, target, self.args)
                self.assertEqual(target.episodes_in_buffer, 0)

    def test_incompatible_and_interrupted_checkpoints(self) -> None:
        """Reject a changed environment, layout or sampler and preserve a previous good file.

        Returns:
            None. A failed write leaves no partial archive or staging directory.
        """
        first = self._uniform_buffer()
        first.insert_episode_batch(self.batch)
        save_replay_buffer(self.directory, first, self.args)
        for incompatible in (
            self._uniform_buffer(capacity=6),
            self._uniform_buffer(length=4),
            ReplayBuffer(self.scheme, {}, 7, 3, burn_in_period=1),
            PrioritizedReplayBuffer(self.scheme, {}, 7, 3, 0.6),
        ):
            with self.assertRaisesRegex(ValueError, "Incompatible replay"):
                load_replay_buffer(self.directory, incompatible, self.args)
        restored = self._uniform_buffer()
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
