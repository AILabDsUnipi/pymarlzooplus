from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
import weakref
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Tuple
from unittest import mock

import numpy as np
import pyro
import torch

from pymarlzooplus.components.buffers.replay_storage import replay_scheme
from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder

from tests.algorithms import test_checkpoint_regressions as checkpoints
from tests.algorithms.test_algorithm_configs import configured_args
from tests.algorithms.test_training_regressions import rollout
from tests.components.test_ices_explorer import EXPLORERS
from tests.components.test_prioritized_replay import (
    ROOT,
    EpisodicMemoryBuffer,
    Logger,
    OneHot,
    buffers,
    per_buffers,
    make_learner,
)
from tests.helpers.import_helpers import isolated_project_imports


def image_rollout(name: str, **overrides: Any) -> Tuple[Any, Any, Any, Any, Any]:
    """Construct real algorithm components with small, non-square pixel observations.

    Args:
        name (str): Shipped algorithm configuration to exercise.
        overrides (Any): Configuration values replacing the small CPU test defaults.

    Returns:
        Tuple[Any, Any, Any, Any, Any]: Arguments, controller, learner, episode batch,
        and optional explorer. The state stacks the two agents' RGB observations.
    """
    from pymarlzooplus.utils.learning.training_utils import add_policy_fields

    options = dict(
        state_shape=(2, 3, 40, 44),
        unit_dim=(3, 40, 44),
        cnn_features_dim=8,
        hidden_dim=8,
        batch_size=2,
        batch_size_run=2,
        episode_limit=2,
        transformer_embed_dim=8,
        ppo_epochs=1,
        mixing_embed_dim=8,
        hypernet_hidden_dim=8,
        observation_predictor_hidden_dim=8,
        world_latent_dim=2,
        world_action_embed_dim=2,
        world_train_steps=1,
        t_max=100,
        prioritized_buffer=False,
    )
    options.update(overrides)
    args = configured_args(name, **options)
    scheme = {
        "state": {"vshape": args.state_shape},
        "obs": {"vshape": args.unit_dim, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (args.n_actions,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    if name in ("happo", "mat_dec", "commformer"):
        scheme.update(
            values={"vshape": (1,), "group": "agents"},
            log_probs={"vshape": (1,), "group": "agents"},
        )
    if name == "happo":
        for key in ("hidden_states", "hidden_states_critic"):
            scheme[key] = {"vshape": (args.hidden_dim,), "group": "agents"}
    if name == "maven":
        scheme["noise"] = {"vshape": (args.num_latent_skills,)}
    add_policy_fields(scheme, args)
    groups = {"agents": args.n_agents}
    batch = buffers.EpisodeBatch(
        scheme,
        groups,
        args.batch_size,
        args.episode_limit + 1,
        preprocess={"actions": ("actions_onehot", [OneHot(args.n_actions)])},
    )
    images = torch.randint(0, 256, batch["obs"].shape).float()
    batch.update(
        {
            "state": images.clone(),
            "obs": images,
            "actions": torch.randint(args.n_actions, batch["actions"].shape),
            "avail_actions": torch.ones_like(batch["avail_actions"]),
            "reward": torch.randn_like(batch["reward"]),
            "terminated": torch.zeros_like(batch["terminated"]),
        }
    )
    batch["terminated"][:, -2] = 1
    if name == "maven":
        batch["noise"][..., 0] = 1
    mac, learner, explorer = make_learner(args, batch.scheme, groups)
    if args.has_explorer and explorer is None:
        explorer = EXPLORERS[args.explorer](
            batch.scheme, groups, args, args.episode_limit, Logger()
        )
        learner.explorer = explorer
    return args, mac, learner, batch, explorer


def online_networks(algorithm: str, learner: Any, explorer: Any) -> Dict[str, torch.nn.Module]:
    """Collect the trained modules whose image parameters must survive a checkpoint.

    Args:
        algorithm (str): Explicit checkpoint-test algorithm identifying its required modules.
        learner (Any): Main learner or HAPPO coordinator.
        explorer (Any): Optional auxiliary explorer owned by the runner.

    Returns:
        Dict[str, torch.nn.Module]: Stable names mapped to policy, value, and auxiliary
            networks, including EOI's separately persisted intrinsic-value target.

    Raises:
        ValueError: The algorithm has no declared checkpoint-test contract.
        AttributeError: A required network is missing; coverage must not silently skip it.
    """
    critic_algorithms = {"mat_dec", "commformer", "happo", "magic", "eoi"}
    mixer_algorithms = {"updet", "qplex", "maven", "emc", "ices", "cds", "maser"}
    if algorithm not in critic_algorithms | mixer_algorithms:
        raise ValueError("Missing checkpoint-test contract for " + algorithm)
    modules: Dict[str, torch.nn.Module] = {}
    units = learner.learners if algorithm == "happo" else [learner]
    for i, unit in enumerate(units):
        modules[f"{i}/policy"] = unit.mac.agent
        if algorithm in critic_algorithms:
            modules[f"{i}/critic"] = unit.critic
        elif unit.mixer is not None:
            modules[f"{i}/mixer"] = unit.mixer
        if algorithm == "ices":
            modules[f"{i}/intrinsic_policy"] = unit.mac.int_agent
            modules[f"{i}/int_critic"] = unit.int_critic
        elif algorithm == "maser":
            modules[f"{i}/distance"] = unit.distance
        elif algorithm == "maven":
            modules[f"{i}/rnn_agg"] = unit.rnn_agg
            modules[f"{i}/discrim"] = unit.discrim
        elif algorithm == "cds":
            modules["cds/with_id"] = unit.explorer.eval_predict_with_id
            modules["cds/without_id"] = unit.explorer.eval_predict_without_id
    if algorithm == "maven":
        modules["explorer/policy"] = explorer.policy
    elif algorithm == "eoi":
        modules["explorer/eoi_net"] = explorer.eoi_net
        if explorer.mode == "exploration":
            modules["explorer/ivf"] = explorer.ivf
            modules["explorer/ivf_tar"] = explorer.ivf_tar
    elif algorithm == "ices":
        modules["explorer/world_model"] = explorer.world_model
    return modules


class TestImageObservations(unittest.TestCase):
    """Exercise raw pixels through real rollout, learning, and encoder-gradient paths."""

    @classmethod
    def setUpClass(cls) -> None:
        """Limit tiny CPU convolutions to one thread.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def setUp(self) -> None:
        """Reset model and variational-model random state.

        Returns:
            None: No value is returned.
        """
        torch.manual_seed(17)
        pyro.clear_param_store()

    def test_magic_retains_image_gradients_across_runner_writes(self) -> None:
        """Fill future frames in place while the policy retains rollout computations.

        Returns:
            None: Unequal episode lengths and subsequent writes to the shared pixel
            storage preserve finite CNN gradients and an actual parameter update.
        """
        for limit in (0, 1):
            with self.subTest(cnn_microbatch_size=limit):
                self._check_magic_snapshot(limit)

    def _check_magic_snapshot(self, limit: int) -> None:
        """Exercise MAGIC's live collection graph while the runner changes replay.

        Args:
            limit: Zero for ordinary convolutions or one for checkpointed frames.

        Returns:
            None. Backward must use the original pixels even after later writes.
        """
        _, mac, learner, batch, _ = image_rollout("magic", cnn_microbatch_size=limit)
        before = mac.agent.cnn.cnn[0].weight.detach().clone()
        batch["filled"][0, 2:] = 0
        mac.init_hidden(batch.batch_size)
        cnn = mac.agent.cnn
        replay = batch["obs"].untyped_storage().data_ptr()
        with mock.patch.object(cnn, "forward", wraps=cnn.forward) as encode, torch.no_grad():
            for t in range(batch.max_seq_length - 1):
                active = [0, 1] if t == 0 else [1]
                batch["obs"][:, t].add_(1)
                actions, _ = mac.select_actions(batch, t, 0, bs=active)
                frames = encode.call_args.args[0]
                snapshot = frames if torch.is_tensor(frames) else frames.pixels
                self.assertNotEqual(snapshot.untyped_storage().data_ptr(), replay)
                self.assertEqual(snapshot.numel(), batch["obs"][:, t].numel())
                batch["actions"][active, t] = actions.unsqueeze(-1)
            batch["obs"][:, -1].zero_()
        self.assertFalse(batch["magic_output_index"][0, 1:].any())
        with mock.patch.object(mac, "forward", wraps=mac.forward) as actor:
            learner.train(batch, 10, 0)
        actor.assert_not_called()
        weight = mac.agent.cnn.cnn[0].weight
        self.assertTrue(torch.isfinite(weight.grad).all())
        self.assertFalse(torch.equal(before, weight))

    def test_updet_encodes_each_local_frame_once(self) -> None:
        """Check the real CNN input batch and isolate another agent's private pixels."""
        args, mac, _, batch, _ = image_rollout("updet")
        mac.agent.eval()
        cnn = mac.agent.cnn.cnn[0]
        with mock.patch.object(cnn, "forward", wraps=cnn.forward) as encode, torch.no_grad():
            mac.init_hidden(batch.batch_size)
            before = mac.forward(batch, 0)
            self.assertEqual(len(encode.call_args.args[0]), args.batch_size * args.n_agents)
            batch["obs"][:, 0, 1].zero_()
            mac.init_hidden(batch.batch_size)
            after = mac.forward(batch, 0)
            torch.testing.assert_close(before[:, 0], after[:, 0], rtol=0, atol=0)

    def test_happo_feed_forward_pixels_reach_the_action_head_directly(self) -> None:
        """Check that the optional GRU adds no substitute layer for images.

        Returns:
            None. Logits match a direct projection of the image features and
            gradients still reach the trainable encoder.
        """
        _, _, learner, batch, _ = image_rollout(
            "happo",
            use_rnn=False,
            use_rnn_critic=False,
            extra_in_buffer=["log_probs", "values"],
        )
        agent = learner.learners[0].mac.agent
        pixels = batch["obs"][:, 0, 0]
        logits, _ = agent([pixels, []], None)
        with torch.no_grad():
            expected = agent.fc2(torch.relu(agent.fc1(agent.cnn(pixels))))
        torch.testing.assert_close(logits, expected)
        logits.sum().backward()
        gradients = [p.grad for p in agent.cnn.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))

    def test_happo_shares_image_rows_and_preserves_independent_states(self) -> None:
        """Check storage and order for shuffled, padded and feed-forward HAPPO batches.

        Returns:
            None. Local and team views share one allocation only for declared layouts.
        """
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        for recurrent in (True, False):
            for layout in ("pixels", "features", None):
                with self.subTest(recurrent=recurrent, layout=layout):
                    pixels = layout == "pixels"
                    args = configured_args(
                        "happo",
                        state_shape=(2, 3, 40, 44) if pixels else 6,
                        unit_dim=(3, 40, 44) if pixels else 3,
                        use_rnn=recurrent,
                        use_rnn_critic=recurrent,
                        use_orthogonal_init_rnn=recurrent,
                        use_orthogonal_init_rnn_critic=recurrent,
                        obs_individual_obs=not pixels,
                        data_chunk_length=2,
                    )
                    info = {
                        "image_layout": layout,
                        "state_shape": args.state_shape,
                        "obs_shape": args.unit_dim,
                        "n_actions": args.n_actions,
                    }
                    scheme, groups, prep = build_episode_scheme(args, info)
                    batch = buffers.EpisodeBatch(scheme, groups, 2, 4, preprocess=prep)
                    _, learner, _ = make_learner(args, batch.scheme, groups)
                    unit = learner.learners[1]
                    batch["filled"].fill_(1)
                    batch["obs"][:, :, 0].fill_(9)
                    batch["obs"][:, :, 1].copy_(
                        torch.arange(8).view(2, 4, *([1] * (batch["obs"].ndim - 3)))
                    )
                    if layout is None:
                        batch["state"].fill_(13)
                    zeros = torch.zeros(2, 3, 1)
                    indices = [3, 0] if recurrent else [5, 0]
                    sample = unit.create_mini_batch(batch, zeros, zeros, zeros, indices, 2)
                    obs, state = sample["obs"], sample["state"]
                    expected = [6, 0, 0, 1] if recurrent else [6, 0]
                    self.assertEqual(obs.flatten(1)[:, 0].tolist(), expected)
                    shared = obs.untyped_storage().data_ptr() == state.untyped_storage().data_ptr()
                    self.assertEqual(shared, layout is not None)
                    if layout is None:
                        self.assertTrue(state[0].eq(13).all())
                    else:
                        team = state.reshape(len(expected), 1, 2, -1)
                        if layout == "features":
                            self.assertEqual(sample["team_obs"].data_ptr(), state.data_ptr())
                            self.assertEqual(state.shape, (len(expected), 1, 6))
                        self.assertTrue(team[0, 0, 0].eq(9).all())
                        torch.testing.assert_close(team[:, :, 1], obs.flatten(2))
                        if recurrent:
                            self.assertTrue(state[2].eq(0).all())

    def test_happo_indexed_pixels_match_dense_values_and_gradients(self) -> None:
        """Compare shuffled actor and critic coordinates with explicit frame selection.

        Returns:
            None. Check probabilities, values and CNN gradients for the second
            agent, including a partial chunk and independent state pixels.
        """
        _, _, learner, batch, _ = image_rollout(
            "happo",
            episode_limit=3,
            data_chunk_length=2,
            cnn_microbatch_size=3,
            obs_agent_id=True,
        )
        unit = learner.learners[1]
        batch["state"].copy_(255 - batch["obs"])
        targets = torch.zeros(2, 3, 1)
        indexed = unit.create_mini_batch(batch, targets, targets, targets, [3, 0], 2)
        # Chunk 3 starts at (episode 1, step 2). Its second position is padding.
        # Chunk 0 contributes the first two steps from episode 0, interleaved by time.
        dense = indexed.copy()
        for key in ("obs", "state"):
            frames = batch[key][[1, 0, 1, 0], [2, 0, 3, 1]]
            frames[2].zero_()
            dense[key] = (frames[:, 1:2] if key == "obs" else frames).unsqueeze(1)

        weights = (unit.mac.agent.cnn.cnn[0].weight, unit.critic.cnn.cnn[0].weight)
        results = []
        for sample in (dense, indexed):
            logs, _, policy = unit.evaluate_actions(sample, during_training=True)
            values = unit.critic(
                sample,
                t=0,
                hidden_states=sample["hidden_states_critic"],
                masks=sample["mask"].squeeze(2),
                boundaries=sample["boundaries"],
            )[0]
            gradients = torch.autograd.grad(logs.sum() + values.sum(), weights)
            results.append((policy.detach(), values.detach(), *gradients))
        for actual, expected in zip(results[1], results[0]):
            torch.testing.assert_close(actual, expected)

    def test_happo_limits_pixel_storage_before_encoding_and_backward(self) -> None:
        """Follow real actor and critic CNN calls through two epochs with short chunks.

        Returns:
            None. Every gathered frame group has bounded backing storage, including
            full-episode probability evaluations and checkpoint recomputation. Both
            CNNs train, and consecutive minibatches do not overlap.
        """
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        args, _, learner, _, _ = image_rollout(
            "happo",
            episode_limit=5,
            data_chunk_length=3,
            ppo_epochs=2,
            ppo_num_minibatches=2,
            cnn_microbatch_size=1,
            obs_agent_id=True,
        )
        info = {
            "obs_shape": args.unit_dim,
            "state_shape": args.state_shape,
            "image_layout": "pixels",
            "image_content_shape": (40, 13),
            "n_actions": args.n_actions,
        }
        scheme, groups, prep = build_episode_scheme(args, info)
        batch = buffers.EpisodeBatch(scheme, groups, 2, 6, preprocess=prep)
        batch["obs"].random_(0, 256)
        batch["avail_actions"].fill_(1)
        batch["filled"].fill_(1)
        batch["filled"][0, 3:] = 0
        batch["reward"].normal_()
        batch["log_probs"].fill_(-np.log(args.n_actions))
        original = batch["obs"].clone()
        unit = learner.learners[1]
        actor, critic = unit.mac.agent.cnn, unit.critic.cnn
        params = [net.cnn[0].weight for net in (actor, critic)]
        before = [p.detach().clone() for p in params]
        previous = []
        make_batch = unit.create_mini_batch
        encode = type(actor)._encode
        calls = []

        def watch_batch(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            """Observe the learner's normal positional and keyword batch arguments.

            Args:
                *args: Rollout, targets, corrections and shuffled chunk IDs.
                **kwargs: Shared rollout layout.

            Returns:
                The original minibatch, retaining only a weak reference to its mask.
            """
            if previous:
                self.assertIsNone(previous[-1]())
            sample = make_batch(*args, **kwargs)
            previous.append(weakref.ref(sample["mask"]))
            return sample

        def watch_pixels(encoder: TrainableImageEncoder, images: torch.Tensor) -> torch.Tensor:
            """Record storage before padding or conversion to floating point.

            Args:
                encoder: Actor or critic CNN receiving this group.
                images: Selected compact frames on the rollout device.

            Returns:
                Features computed by the original encoder with gradients preserved.
            """
            calls.append((torch.is_grad_enabled(), images.untyped_storage().nbytes()))
            return encode(encoder, images)

        with mock.patch.object(unit, "create_mini_batch", watch_batch):
            with mock.patch.object(type(actor), "_encode", watch_pixels):
                learner.train(batch, 10, 0)
        self.assertEqual(len(previous), 4)
        self.assertEqual({training for training, _ in calls}, {True, False})
        self.assertLessEqual(max(size for _, size in calls), 3 * 40 * 13)
        torch.testing.assert_close(batch["obs"], original)
        for old, new in zip(before, params):
            self.assertTrue(torch.isfinite(new.grad).all())
            self.assertFalse(torch.equal(old, new))

    def test_indexed_transformer_minibatches_match_dense_rows(self) -> None:
        """Check time-major PPO selection, independent states and shuffled team order.

        Returns:
            None. Indexed rows match explicit pixel selection for policy outputs,
            direct value queries and gradients through each trainable encoder.
        """
        for name in ("mat_dec", "commformer"):
            with self.subTest(algorithm=name):
                _, mac, learner, batch, _ = image_rollout(
                    name,
                    batch_size=3,
                    episode_limit=3,
                    cnn_microbatch_size=3,
                    ppo_epochs=5,
                    obs_agent_id=False,
                )
                batch["filled"][0, 2:] = 0
                batch["terminated"][0, 0] = 1
                batch["state"].copy_(255 - batch["obs"])
                targets = torch.zeros_like(batch["values"][:, :-1])
                data = learner.prepare_training_data(batch, targets, targets)
                # Times 0, 1, 2 have three, two and two valid episodes respectively.
                index = [5, 2, 3, 0]
                episodes, times = [1, 2, 1, 0], [2, 0, 1, 0]
                sample = learner.create_mini_batch(data, index, len(index), 1, "cpu")
                dense = sample.copy()
                for key in ("obs", "state"):
                    self.assertIs(data[key].pixels, batch[key])
                    self.assertIs(sample[key].pixels, batch[key])
                    dense[key] = batch[key][episodes, times].unsqueeze(1)
                    coords = sample[key].indices.unbind(-1)
                    torch.testing.assert_close(batch[key][coords], dense[key])
                torch.testing.assert_close(sample["reward"][:, 0], batch["reward"][episodes, times])

                weights = [learner.critic.cnn.cnn[0].weight]
                if name == "mat_dec":
                    weights.append(mac.agent.cnn.cnn[0].weight)
                results = []
                for rows in (dense, sample):
                    torch.manual_seed(17)
                    values, logs, entropy = mac.evaluate_actions(rows, 0)
                    gradients = torch.autograd.grad(values.sum() + logs.sum(), weights)
                    with torch.no_grad():
                        direct = learner.critic(rows, t=0)
                        if name == "commformer":
                            direct = direct[0]
                    results.append((values, logs, entropy, direct, *gradients))
                torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

    def test_transformer_ppo_bounds_pixel_copies_before_shuffling(self) -> None:
        """Track compact replay through full, shuffled and bilevel PPO updates.

        Returns:
            None. Every trainable CNN updates while the frame limit bounds private
            storage during both forward and backward. PPO retains no copied pixels.
        """
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        for name in ("mat_dec", "commformer"):
            for parts in (1, 3):
                with self.subTest(algorithm=name, minibatches=parts):
                    torch.manual_seed(17)
                    options = {}
                    if name == "commformer":
                        options["bilevel_rollout_mode"] = "shared" if parts == 1 else "separate"
                    args, mac, learner, _, _ = image_rollout(
                        name,
                        batch_size=4,
                        episode_limit=3,
                        cnn_microbatch_size=3,
                        ppo_num_minibatches=parts,
                        ppo_epochs=5 if name == "commformer" else 1,
                        **options,
                    )
                    info = {
                        "obs_shape": args.unit_dim,
                        "state_shape": args.state_shape,
                        "image_layout": "pixels",
                        "image_content_shape": (40, 13),
                        "n_actions": args.n_actions,
                    }
                    scheme, groups, prep = build_episode_scheme(args, info)
                    batch = buffers.EpisodeBatch(scheme, groups, 4, 4, preprocess=prep)
                    batch["obs"].random_(256)
                    batch["avail_actions"].fill_(1)
                    batch["actions_onehot"][..., 0] = 1
                    batch["reward"].normal_()
                    batch["filled"].fill_(1)
                    batch["filled"][0, -1] = 0
                    batch["terminated"][0, 1] = 1
                    self.assertEqual(batch["obs"].dtype, torch.uint8)
                    targets = torch.zeros_like(batch["values"][:, :-1])
                    data = learner.prepare_training_data(batch, targets, targets)
                    self.assertIs(data["state"], data["obs"])
                    self.assertIs(data["obs"].pixels, batch["obs"])
                    self.assertEqual(data["obs"].indices.shape, (11, 1, args.n_agents, 3))
                    original = batch["obs"].clone()
                    nets = [learner.critic.cnn]
                    if name == "mat_dec":
                        nets.append(mac.agent.cnn)
                    weights = [net.cnn[0].weight for net in nets]
                    before = [w.detach().clone() for w in weights]
                    encode = type(nets[0])._encode
                    sizes = []
                    saved = []

                    def watch(net: TrainableImageEncoder, images: torch.Tensor) -> torch.Tensor:
                        """Measure the allocation behind each compact frame group.

                        Args:
                            net: The policy or value encoder being exercised.
                            images: Raw frames before padding and normalization.

                        Returns:
                            Features computed by the original network.
                        """
                        storage = images.untyped_storage()
                        if storage.data_ptr() != batch["obs"].data_ptr():
                            sizes.append(storage.nbytes() // images[0].numel())
                        return encode(net, images)

                    def pack(tensor: torch.Tensor) -> torch.Tensor:
                        """Record private raw frames kept alive for recomputation.

                        Args:
                            tensor: Tensor requested by autograd for backward.

                        Returns:
                            Detached view sharing the saved storage.
                        """
                        if tensor.dtype == torch.uint8 and tensor.ndim == 4:
                            saved.append(tensor.untyped_storage().data_ptr())
                        return tensor.detach()

                    with mock.patch.object(type(nets[0]), "_encode", watch):
                        with torch.autograd.graph.saved_tensors_hooks(pack, torch.Tensor.detach):
                            learner.train(batch, 10, 0)
                    self.assertTrue(sizes)
                    self.assertLessEqual(max(sizes), args.cnn_microbatch_size)
                    self.assertTrue(all(ptr == batch["obs"].data_ptr() for ptr in saved))
                    for old, new in zip(before, weights):
                        self.assertTrue(torch.isfinite(new).all())
                        self.assertFalse(torch.equal(old, new))
                    torch.testing.assert_close(batch["obs"], original)

    def test_transformer_batches_share_only_declared_image_layouts(self) -> None:
        """Retain one storage block for raw or frozen images through minibatch indexing."""
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        for name in ("mat_dec", "commformer"):
            args, _, learner, _, _ = image_rollout(name)
            for layout in ("pixels", "features", None):
                with self.subTest(algorithm=name, layout=layout):
                    pixels = layout == "pixels"
                    info = {
                        "image_layout": layout,
                        "state_shape": args.state_shape if pixels else 6,
                        "obs_shape": args.unit_dim if pixels else 3,
                        "n_actions": args.n_actions,
                    }
                    scheme, groups, prep = build_episode_scheme(args, info)
                    batch = buffers.EpisodeBatch(scheme, groups, 2, 4, preprocess=prep)
                    batch["filled"].fill_(1)
                    batch["filled"][0, -1] = 0
                    batch["obs"][1, 0].fill_(7)
                    if layout is None:
                        batch["state"].fill_(13)
                    targets = torch.zeros_like(batch["values"][:, :-1])
                    data = learner.prepare_data(batch, targets, targets)
                    self.assertEqual(len(data["obs"]), 5)
                    full = learner.create_mini_batch(data, np.arange(5), 5, 1, "cpu")
                    self.assertEqual(full["obs"].data_ptr(), data["obs"].data_ptr())
                    part = learner.create_mini_batch(data, np.array([1, 0]), 2, 1, "cpu")
                    self.assertTrue(part["obs"][0].eq(7).all())
                    for rows in (data, full, part):
                        shared = rows["obs"].data_ptr() == rows["state"].data_ptr()
                        self.assertEqual(shared, layout is not None)
                        if layout is None:
                            self.assertTrue(rows["state"].eq(13).all())
                        elif layout == "features":
                            torch.testing.assert_close(rows["state"], rows["obs"].flatten(2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware is unavailable")
    def test_gpu_image_updates_with_cpu_and_cuda_learners(self) -> None:
        """Exercise mixed CNN placement and full CUDA updates with real optimizer bindings."""
        for name in ("updet", "magic", "mat_dec", "commformer", "happo", "eoi", "cds"):
            for device in ("cpu", "cuda"):
                with self.subTest(algorithm=name, learner=device):
                    modes = {"happo", "mat_dec", "commformer"}
                    options = {"value_normalization": "popart"} if name in modes else {}
                    if name == "cds":
                        options["cnn_microbatch_size"] = 3
                    args, mac, learner, batch, explorer = image_rollout(
                        name,
                        device=device,
                        use_cuda=device == "cuda",
                        device_cnn_modules="cuda",
                        use_cuda_cnn_modules=True,
                        **options,
                    )
                    if device == "cuda":
                        learner.cuda()
                        batch.to(device)
                    if name == "eoi":
                        explorer.train(batch)
                    mac.init_hidden(batch.batch_size)
                    with torch.no_grad():
                        for t in range(batch.max_seq_length):
                            actions, extra = mac.select_actions(batch, t, 10)
                            batch["actions"][:, t].copy_(actions.reshape_as(batch["actions"][:, t]))
                            for key in args.extra_in_buffer:
                                batch[key][:, t].copy_(extra[key].reshape_as(batch[key][:, t]))
                    policy = learner.learners[0].mac.agent if name == "happo" else mac.agent
                    parameters = [p for p in policy.parameters() if p.is_cuda]
                    before = [p.detach().clone() for p in parameters]
                    learner.train(batch, 10, 0)
                    self.assertTrue(any(not torch.equal(p, q) for p, q in zip(parameters, before)))
                    self.assertTrue(all(torch.isfinite(p).all() for p in parameters))

    def test_raw_image_replay_owns_one_byte_per_pixel(self) -> None:
        """Train on uint8 replay and share one observation stack through sampling.

        Returns:
            None: Both samplers preserve pixels and respect the configured memory limit.
        """
        args, _, learner, batch, _ = image_rollout("qmix")
        args.buffer_size = batch.batch_size
        args.image_memory_limit_mib = 64
        args.replay_burn_in_episodes = 0
        scheme = {key: value for key, value in batch.scheme.items() if key != "filled"}
        args.replay_compression = "none"
        scheme["obs"] = dict(scheme["obs"], image_layout="pixels", dtype=torch.uint8)
        scheme["state"] = dict(scheme["state"], dtype=torch.uint8)
        planned = replay_scheme(args, scheme, on_policy=False, direct=False)
        replay = buffers.ReplayBuffer(
            planned,
            batch.groups,
            args.buffer_size,
            batch.max_seq_length,
            burn_in_period=args.replay_burn_in_episodes,
        )
        replay.insert_episode_batch(batch)
        self.assertIs(replay["obs"], replay["state"])
        self.assertEqual(replay["obs"].dtype, torch.uint8)
        sample = replay.sample(args.batch_size)
        self.assertEqual(sample["obs"].dtype, torch.uint8)
        pixels = batch["obs"].to(torch.uint8)
        torch.testing.assert_close(sample["obs"], pixels)
        torch.testing.assert_close(sample["state"], pixels)
        trimmed = sample[:, :2]
        self.assertIs(trimmed["obs"], trimmed["state"])
        before = [param.detach().clone() for param in learner.mac.parameters()]
        learner.train(sample, 10, 0)
        self.assertTrue(
            any(not torch.equal(p, q) for p, q in zip(learner.mac.parameters(), before))
        )
        prioritized = per_buffers.PrioritizedReplayBuffer(
            planned,
            batch.groups,
            args.buffer_size,
            batch.max_seq_length,
            alpha=0.6,
        )
        prioritized.insert_episode_batch(batch)
        indices, sample = prioritized.sample(args.batch_size, newest=True)
        self.assertIs(prioritized["state"], prioritized["obs"])
        torch.testing.assert_close(sample["state"], pixels[indices])
        torch.testing.assert_close(sample["obs"], pixels[indices])
        args.buffer_size = 50000
        with self.assertRaisesRegex(ValueError, "image_memory_limit_mib"):
            replay_scheme(args, scheme, on_policy=False, direct=False)
        self.assertEqual(args.buffer_size, 50000)

    def _check_update(self, name: str, compact: bool) -> None:
        """Check finite policy updates and encoder gradients on a complete rollout.

        Args:
            name: Shipped algorithm to exercise, including auxiliary learners.
            compact: Use unpadded uint8 inputs and split CNN calls into three frames.
        """
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        microbatch = 3 if compact else 0
        args, mac, learner, batch, explorer = image_rollout(name, cnn_microbatch_size=microbatch)
        if compact:
            source = batch
            info = {
                "obs_shape": args.unit_dim,
                "state_shape": args.state_shape,
                "image_layout": "pixels",
                "image_content_shape": (40, 13),
                "n_actions": args.n_actions,
            }
            scheme, groups, _ = build_episode_scheme(args, info)
            fields = {k: v for k, v in source.scheme.items() if k != "filled"}
            fields.update(obs=scheme["obs"], state=scheme["state"])
            batch = buffers.EpisodeBatch(fields, groups, args.batch_size, source.max_seq_length)
            source["obs"][..., :15] = 0
            source["obs"][..., 28:] = 0
            batch.update(source.data.transition_data, mark_filled=False)
            self.assertEqual(batch["obs"].shape[-1], 13)
            self.assertEqual(batch["obs"].dtype, torch.uint8)
            self.assertIs(batch["state"], batch["obs"])

        if name == "ices":
            with pyro.get_param_store().scope(explorer._param_store_state):
                explorer._train_world(batch, 10)
                explorer._train_world(batch, 10)
            self.assertTrue(torch.isfinite(explorer.get_intrinsic_rewards(batch)).all())
        elif name == "eoi":
            explorer.train(batch)
        elif name == "maven":
            states = batch["state"][:, 0]
            skills = explorer.sample(states)
            explorer.train(states, skills, [1.0, 2.0], 10)
        mac.init_hidden(batch.batch_size)
        with torch.no_grad():
            for t in range(batch.max_seq_length):
                actions, extras = mac.select_actions(batch, t, 10)
                self.assertEqual(actions.numel(), args.batch_size * args.n_agents)
                for key, value in extras.items():
                    if key in batch.scheme:
                        batch[key][:, t].copy_(value.reshape_as(batch[key][:, t]))
        policies = (
            [unit.mac.agent for unit in learner.learners]
            if name == "happo"
            else [mac.agent]
        )
        parameters = [p for policy in policies for p in policy.parameters()]
        before = [p.detach().clone() for p in parameters]
        if name == "emc":
            memory = EpisodicMemoryBuffer(args, batch.scheme)
            memory.update_ec(batch)
            memory.update_kdtree()
            learner.train(batch, 10, 0, ec_buffer=memory)
        else:
            learner.train(batch, 10, 0)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, parameters)))
        self.assertTrue(all(torch.isfinite(p).all() for p in parameters))
        cnn_parameters = [
            p
            for policy in policies
            for key, p in policy.named_parameters()
            if "cnn" in key and p.requires_grad
        ]
        self.assertTrue(cnn_parameters)
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in cnn_parameters)
        )

    def test_pixel_rollout_and_learning(self) -> None:
        """A floating-point pixel rollout must still update every algorithm's policy."""
        for path in sorted((ROOT / "pymarlzooplus/config/algs").glob("*.yaml")):
            with self.subTest(algorithm=path.stem):
                self._check_update(path.stem, compact=False)

    def test_compact_rollouts_train_every_algorithm(self) -> None:
        """Train all policies and their auxiliary targets from compact observations."""
        for path in sorted((ROOT / "pymarlzooplus/config/algs").glob("*.yaml")):
            with self.subTest(algorithm=path.stem):
                self._check_update(path.stem, compact=True)

    def test_compact_encoder_matches_full_pixels_and_gradients(self) -> None:
        """Check the input scale of the first convolution for both replay layouts.

        Returns:
            None. Full floats and cropped bytes must produce the same normalized
            pixels, features and gradients while leaving the stored frames intact.
        """
        _, mac, _, _, _ = image_rollout("qmix")
        encoder = mac.agent.cnn
        frames = torch.randint(0, 256, (2, 3, 3, 33, 17), dtype=torch.uint8)
        # A dark microbatch still holds raw pixels even if its maximum is one.
        frames[0, :2].fill_(1)
        frames[0, 2, 0, 0, :3] = torch.tensor([0, 128, 255])
        full = torch.nn.functional.pad(frames, (13, 14, 3, 4)).float()
        original = full.clone()
        expected = original.flatten(0, 1) / 255.0
        conv = encoder.cnn[0]
        with mock.patch.object(conv, "forward", wraps=conv.forward) as first:
            reference = encoder(full)
            torch.testing.assert_close(first.call_args.args[0], expected)
        torch.testing.assert_close(full, original, rtol=0, atol=0)
        reference.sum().backward()
        gradients = [p.grad.clone() for p in encoder.parameters()]
        encoder.zero_grad()
        encoder.microbatch = 2
        with mock.patch.object(conv, "forward", wraps=conv.forward) as first:
            actual = encoder(frames)
            self.assertEqual(first.call_count, 3)
            for call, pixels in zip(first.call_args_list, expected.split(2)):
                torch.testing.assert_close(call.args[0], pixels)
        torch.testing.assert_close(frames, original[..., 3:-4, 13:-14].byte())
        actual.sum().backward()
        torch.testing.assert_close(actual, reference)
        for parameter, expected in zip(encoder.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, expected, rtol=1e-4, atol=1e-4)

    def test_cnn_microbatch_recomputes_activations_from_replay(self) -> None:
        """Check storage and convolution sizes with and without a backward pass.

        Returns:
            None. A positive limit must release floating-point intermediates even
            when a recurrent step has fewer frames than the limit. Inference still
            splits large batches but never needs to recompute them.
        """
        _, mac, _, _, _ = image_rollout("qmix")
        encoder = mac.agent.cnn
        conv = encoder.cnn[0]
        frames = torch.randint(256, (2, 3, 3, 33, 17), dtype=torch.uint8)
        saved_floats = []

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            """Record floating-point storage requested by autograd during forward.

            Args:
                tensor: Tensor that would be kept until backward.

            Returns:
                A detached view that shares the original storage.
            """
            if tensor.is_floating_point() and tensor.numel():
                saved_floats.append(tensor.shape)
            return tensor.detach()

        for limit, sizes in ((0, [6]), (4, [4, 2]), (6, [6]), (8, [6])):
            with self.subTest(limit=limit):
                encoder.microbatch = limit
                encoder.zero_grad(set_to_none=True)
                saved_floats.clear()
                with mock.patch.object(conv, "forward", wraps=conv.forward) as first:
                    with torch.autograd.graph.saved_tensors_hooks(pack, torch.Tensor.detach):
                        features = encoder(frames)
                    self.assertEqual(bool(saved_floats), limit == 0)
                    self.assertEqual([len(c.args[0]) for c in first.call_args_list], sizes)
                    first.reset_mock()
                    features.sum().backward()
                    self.assertCountEqual(
                        [len(c.args[0]) for c in first.call_args_list], sizes if limit else []
                    )
                    self.assertGreater(conv.weight.grad.abs().sum().item(), 0)
                    first.reset_mock()
                    with torch.no_grad():
                        inference = encoder(frames)
                    self.assertFalse(inference.requires_grad)
                    torch.testing.assert_close(inference, features)
                    self.assertEqual([len(c.args[0]) for c in first.call_args_list], sizes)

    def test_strided_rollout_recomputes_from_coordinates(self) -> None:
        """Compare strided compact replay with a dense copy in the same frame order.

        Returns:
            None. Backward retains no private raw images, even if a single group
            fits the entire slice. Inference, features and CNN gradients agree.
        """
        _, _, learner, _, _ = image_rollout("qmix")
        encoder = learner.mixer.cnn
        replay = torch.randint(256, (2, 5, 2, 3, 33, 17), dtype=torch.uint8)
        original = replay.clone()
        pixels = replay[:, 1:4]
        weights = torch.randn(*pixels.shape[:3], encoder.features_dim)

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            """Check storage saved by the encoder before backward recomputation.

            Args:
                tensor: Input or intermediate requested by autograd.

            Returns:
                A detached view sharing the same storage.
            """
            if tensor.dtype == torch.uint8:
                self.assertEqual(tensor.untyped_storage().data_ptr(), replay.data_ptr())
            return tensor.detach()

        for limit in (5, 16):
            with self.subTest(limit=limit):
                encoder.microbatch = limit
                encoder.zero_grad(set_to_none=True)
                reference = encoder(pixels.contiguous())
                reference.backward(weights)
                gradients = [p.grad.clone() for p in encoder.parameters()]
                encoder.zero_grad(set_to_none=True)
                with torch.autograd.graph.saved_tensors_hooks(pack, torch.Tensor.detach):
                    actual = encoder(pixels)
                actual.backward(weights)
                torch.testing.assert_close(actual, reference)
                for param, expected in zip(encoder.parameters(), gradients):
                    torch.testing.assert_close(param.grad, expected)
                with torch.no_grad():
                    torch.testing.assert_close(encoder(pixels), reference)
                torch.testing.assert_close(replay, original)

    def test_mixer_microbatches_bound_strided_pixel_copies(self) -> None:
        """Check live, target and discriminator CNNs on compact current and next states.

        Returns:
            None. CNN inputs respect both the original grouping and the frame limit,
            including during backward recomputation, and the live encoders train.
        """
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        for mixer in ("qmix", "qplex", "qplex_qatten", "maven"):
            with self.subTest(mixer=mixer):
                torch.manual_seed(17)
                name = "qplex" if mixer == "qplex_qatten" else mixer
                args, _, learner, _, _ = image_rollout(
                    name,
                    mixer=mixer,
                    batch_size=4,
                    episode_limit=3,
                    cnn_microbatch_size=3,
                )
                info = {
                    "obs_shape": args.unit_dim,
                    "state_shape": args.state_shape,
                    "image_layout": "pixels",
                    "image_content_shape": (40, 13),
                    "n_actions": args.n_actions,
                }
                scheme, groups, prep = build_episode_scheme(args, info)
                batch = buffers.EpisodeBatch(scheme, groups, 4, 4, preprocess=prep)
                batch["obs"].random_(256)
                batch["avail_actions"].fill_(1)
                batch["actions_onehot"][..., 0] = 1
                batch["filled"].fill_(1)
                batch["reward"].normal_()
                if name == "maven":
                    batch["noise"][..., 0] = 1
                original = batch["obs"].clone()
                replay = batch["state"].untyped_storage().data_ptr()
                online = [learner.mixer.cnn]
                if name == "maven":
                    online.append(learner.rnn_agg.cnn)
                target = learner.target_mixer.cnn
                calls = {net: [] for net in online + [target]}
                weights = [net.cnn[0].weight for net in online]
                before = [w.detach().clone() for w in weights]
                encode = type(target)._encode

                def watch_pixels(net: TrainableImageEncoder, images: torch.Tensor) -> torch.Tensor:
                    """Check the allocation behind each frame group, including target inference.

                    Args:
                        net: Encoder receiving this group.
                        images: Compact pixels before padding or conversion.

                    Returns:
                        Features with their original gradient path.
                    """
                    if net in calls:
                        storage = images.untyped_storage()
                        if storage.data_ptr() != replay:
                            frame_bytes = images[0].numel() * images.element_size()
                            limit_bytes = args.cnn_microbatch_size * frame_bytes
                            self.assertLessEqual(storage.nbytes(), limit_bytes)
                        calls[net].append(len(images))
                    return encode(net, images)

                with mock.patch.object(type(target), "_encode", watch_pixels):
                    learner.train(batch, 10, 0)
                # Four episodes, three transitions and two agents give 24 frames.
                # QMIX splits each four-frame group into 3+1. Both QPLEX branches
                # see the same 24 frames. Targets run without recomputation.
                expected = [3, 1] * 6 if mixer == "qmix" else [3] * 8
                if name == "qplex":
                    expected *= 2
                self.assertEqual(calls[target], expected)
                for net, old, new in zip(online, before, weights):
                    self.assertCountEqual(calls[net], expected * 2)
                    self.assertTrue(torch.isfinite(new.grad).all())
                    self.assertFalse(torch.equal(old, new))
                torch.testing.assert_close(batch["obs"], original)

    @torch.no_grad()
    def test_indexed_policy_rows_match_dense_histories(self) -> None:
        """Check recurrent outputs across agents, observations and time prefixes.

        Returns:
            None. Identically initialized dense and microbatched controllers must
            agree on action values and hidden states for each episode and agent.
        """
        for name in ("qmix_ns", "updet", "ices", "emc"):
            with self.subTest(algorithm=name):
                torch.manual_seed(17)
                _, dense, _, batch, _ = image_rollout(name, batch_size=3, episode_limit=4)
                torch.manual_seed(17)
                _, indexed, _, _, _ = image_rollout(
                    name,
                    batch_size=3,
                    episode_limit=4,
                    cnn_microbatch_size=2,
                )
                batch["state"].copy_(255 - batch["obs"])
                for mac in (dense, indexed):
                    mac.init_hidden(batch.batch_size)
                for t in range(batch.max_seq_length):
                    torch.testing.assert_close(indexed.forward(batch, t), dense.forward(batch, t))
                    torch.testing.assert_close(indexed.hidden_states, dense.hidden_states)
                    if name == "ices":
                        expected = dense.int_forward(batch, t)
                        torch.testing.assert_close(indexed.int_forward(batch, t), expected)
                        torch.testing.assert_close(
                            indexed.int_hidden_states,
                            dense.int_hidden_states,
                        )
                if name == "emc":
                    # The prefix path transposes time and agent axes before the GRU.
                    for mac in (dense, indexed):
                        mac.init_hidden(batch.batch_size)
                    expected = dense.forward(batch, 4, batch_inf=True)
                    torch.testing.assert_close(indexed.forward(batch, 4, batch_inf=True), expected)
                    torch.testing.assert_close(indexed.hidden_states, dense.hidden_states)

    def test_policy_microbatches_bound_strided_pixel_copies(self) -> None:
        """Measure private CNN inputs and retained pixels during real policy updates.

        Returns:
            None. A three-frame limit must split the eight observations at each
            step before copying pixels, including for targets and independent CNNs.
            No private frame group should be saved for backward.
        """
        cases = ("qmix", "qmix_ns", "maddpg_ns", "maven", "updet", "emc", "ices", "magic")
        for name in cases:
            with self.subTest(algorithm=name):
                torch.manual_seed(17)
                options = {"graph_reuse_mode": "replay_noise"} if name == "magic" else {}
                args, mac, learner, batch, _ = image_rollout(
                    name,
                    batch_size=4,
                    episode_limit=4,
                    cnn_microbatch_size=3,
                    world_train_steps=0,
                    **options,
                )
                batch = batch[:, :4]
                batch["state"].copy_(255 - batch["obs"])
                pixels = (batch["obs"], batch["state"])
                originals = [x.clone() for x in pixels]
                replay = {x.untyped_storage().data_ptr() for x in pixels}
                if name.endswith("_ns"):
                    online = [agent.cnn for agent in mac.agent.agents]
                else:
                    online = [mac.agent.cnn]
                if name == "ices":
                    for net in (mac.int_agent, learner.int_critic):
                        online.extend([net.cnn, net.state_cnn])
                weights = [net.cnn[0].weight for net in online]
                before = [w.detach().clone() for w in weights]
                encode = type(online[0])._encode
                private_sizes = []
                saved = []

                def watch_pixels(net: TrainableImageEncoder, images: torch.Tensor) -> torch.Tensor:
                    """Measure the backing allocation of live and target CNN calls.

                    Args:
                        net: Encoder running inference, training or recomputation.
                        images: Raw frames before normalization.

                    Returns:
                        Original encoded features with gradients intact.
                    """
                    storage = images.untyped_storage()
                    if storage.data_ptr() not in replay:
                        frame_bytes = images[0].numel() * images.element_size()
                        private_sizes.append(storage.nbytes() // frame_bytes)
                    return encode(net, images)

                def pack(tensor: torch.Tensor) -> torch.Tensor:
                    """Detect checkpoint inputs that keep even a small RGB copy alive.

                    Args:
                        tensor: Tensor requested by autograd for backward.

                    Returns:
                        A detached view sharing the saved storage.
                    """
                    if tensor.ndim == 4 and tensor.shape[1:] == args.unit_dim:
                        if tensor.untyped_storage().data_ptr() not in replay:
                            saved.append(tuple(tensor.shape))
                    return tensor.detach()

                kwargs = {}
                if name == "emc":
                    memory = EpisodicMemoryBuffer(args, batch.scheme)
                    memory.update_ec(batch)
                    memory.update_kdtree()
                    kwargs["ec_buffer"] = memory
                with mock.patch.object(type(online[0]), "_encode", watch_pixels):
                    with torch.autograd.graph.saved_tensors_hooks(pack, torch.Tensor.detach):
                        learner.train(batch, 10, 0, **kwargs)
                self.assertTrue(private_sizes)
                self.assertLessEqual(max(private_sizes), args.cnn_microbatch_size)
                self.assertEqual(saved, [])
                for old, new in zip(before, weights):
                    self.assertTrue(torch.isfinite(new.grad).all())
                    self.assertFalse(torch.equal(old, new))
                for old, new in zip(originals, pixels):
                    torch.testing.assert_close(old, new)

    def test_cnn_checkpointing_preserves_qmix_update(self) -> None:
        """Compare a complete recurrent QMIX update with identical initial weights.

        Returns:
            None. Checkpointing must preserve gradients, online parameters and
            optimizer state for both the policy and the state mixer.
        """
        _, _, reference, batch, _ = image_rollout("qmix", episode_limit=4)
        torch.manual_seed(17)
        _, _, checkpointed, _, _ = image_rollout(
            "qmix", episode_limit=4, cnn_microbatch_size=8
        )
        reference.train(batch, 10, 0)
        checkpointed.train(batch, 10, 0)
        for actual, expected in zip(checkpointed.params, reference.params):
            torch.testing.assert_close(actual.grad, expected.grad)
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            checkpointed.optimiser.state_dict(), reference.optimiser.state_dict()
        )

    def test_auxiliary_encoders_preserve_pixel_and_difference_scales(self) -> None:
        """Trace the pixel conditions of both CDS predictors and the ICES world model.

        Returns:
            None. The first convolution sees unit-scale states and signed differences
            even when the learner uses raw floating-point replay.
        """
        args, _, learner, batch, _ = image_rollout("cds")
        cds = learner.explorer
        raw = batch["obs"][0, 0]
        history = torch.zeros(args.n_agents, args.hidden_dim)
        actions = batch["actions_onehot"][0, 0]
        inputs = torch.cat((history, raw.flatten(1), actions), dim=1)
        ids = torch.eye(args.n_agents)
        for predictor, conditions in (
            (cds.eval_predict_without_id, (inputs,)),
            (cds.eval_predict_with_id, (torch.cat((inputs, ids), dim=1), ids)),
        ):
            conv = predictor.cnn.cnn[0]
            with mock.patch.object(conv, "forward", wraps=conv.forward) as first:
                predictor(*conditions)
                torch.testing.assert_close(first.call_args.args[0], raw / 255.0)

        _, _, _, batch, ices = image_rollout("ices")
        states = batch["state"]
        source, change = ices._world_pair_inputs(states, torch.tensor([[0, 0]]), 1)
        actions = batch["actions"][0, :1, :, 0]
        pixels = states[0, 0] / 255.0
        delta = (states[0, 1] - states[0, 0]) / 255.0
        baseline = ices.world_bl_global
        prior = ices.world_model.prior_net_global
        conv = baseline.cnn.cnn[0]
        with mock.patch.object(conv, "forward", wraps=conv.forward) as first:
            baseline(source, actions)
            torch.testing.assert_close(first.call_args.args[0], pixels)
        conv = prior.cnn.cnn[0]
        with mock.patch.object(conv, "forward", wraps=conv.forward) as first:
            prior(source, actions, change)
            torch.testing.assert_close(first.call_args_list[0].args[0], pixels)
            torch.testing.assert_close(first.call_args_list[1].args[0], delta)

    def test_pixel_prediction_targets_and_gradients(self) -> None:
        """CDS and ICES reconstruct normalized pixels, with gradients through real decoders.

        Returns:
            None: Assertions fail if targets become latent features or decoder gradients vanish.
        """
        args, _, learner, batch, _ = image_rollout("cds")
        predictor = learner.explorer.eval_predict_without_id
        conditions = torch.cat(
            (
                torch.zeros(args.n_agents, args.hidden_dim),
                batch["obs"][0, 0].flatten(start_dim=1),
                batch["actions_onehot"][0, 0],
            ),
            dim=-1,
        )
        targets = batch["obs"][0, 1].flatten(start_dim=1)
        predictions = predictor(conditions)
        self.assertEqual(predictions.shape, targets.shape)
        expected = -(predictions - targets / 255.0).square().sum(dim=-1, keepdim=True)
        torch.testing.assert_close(predictor.get_log_pi(conditions, targets), expected)
        predictor.update(conditions, targets, torch.ones(args.n_agents, 1))
        for module in (predictor.cnn, predictor.last_fc):
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
            )

        args, _, _, batch, explorer = image_rollout("ices")
        with mock.patch.object(explorer.world_svi_global, "step", return_value=0.0) as svi:
            explorer._train_world(batch, 10)
        expected = (batch["state"][:, 1:] - batch["state"][:, :-1]).flatten(start_dim=2) / 255.0
        torch.testing.assert_close(
            svi.call_args.kwargs["s_prime"], expected.reshape(-1, expected.shape[-1])
        )
        mean, scale = explorer.world_model.generation_net(torch.randn(2, args.world_latent_dim))
        self.assertEqual(mean.shape, (2, int(np.prod(args.state_shape))))
        self.assertTrue((mean.abs() <= 1).all())
        self.assertTrue((scale > 0).all())

    def test_cds_pixel_predictors_respect_disabled_clipping(self) -> None:
        """Run the microbatched predictor path with clipping disabled globally.

        Returns:
            None. Neither predictor nor the learner clips gradients. Both
            predictors receive nonzero gradients across the accumulated chunks.
        """
        _, _, learner, batch, _ = image_rollout(
            "cds",
            use_grad_norm_clip=False,
            grad_norm_clip=0,
            cnn_microbatch_size=2,
        )
        with mock.patch.object(torch.nn.utils, "clip_grad_norm_") as clip:
            learner.train(batch, 10, 0)
        clip.assert_not_called()
        explorer = learner.explorer
        for predictor in (explorer.eval_predict_without_id, explorer.eval_predict_with_id):
            moments = [state["exp_avg"] for state in predictor.optimizer.state.values()]
            self.assertTrue(any(moment.abs().sum().item() > 0 for moment in moments))
            self.assertTrue(all(torch.isfinite(moment).all() for moment in moments))

    def test_cds_bounds_pixel_prediction_before_decoding(self) -> None:
        """Check each predictor on compact replay with padding and a short last minibatch.

        Returns:
            None. Each target and online decoder must see each valid frame once.
            The shuffled 256-row groups still determine how often Adam steps.
        """
        for budget, limit in ((0, 32), (11, 11)):
            with self.subTest(budget=budget):
                _, _, learner, batch, _ = image_rollout(
                    "cds", episode_limit=67, cnn_microbatch_size=budget
                )
                # The first episode terminates early. The second keeps its final
                # bootstrap observation. Both agents predict that last observation.
                batch["filled"][0, 64:] = 0
                batch["terminated"].zero_()
                batch["terminated"][0, 62] = 1
                pixels = batch["obs"][..., 4:-5].to(torch.uint8)
                batch.data.transition_data["obs"] = pixels
                batch.data.transition_data["state"] = pixels
                explorer = learner.explorer
                online = (explorer.eval_predict_without_id, explorer.eval_predict_with_id)
                targets = (explorer.target_predict_without_id, explorer.target_predict_with_id)
                with ExitStack() as stack:
                    namespace = explorer.prediction_rewards_and_update.__func__.__globals__
                    restore = mock.Mock(wraps=namespace["restore_image_border"])
                    stack.enter_context(mock.patch.dict(namespace, restore_image_border=restore))
                    calls = []
                    forwards = []
                    for predictor in targets + online:
                        forwards.append(
                            stack.enter_context(
                                mock.patch.object(predictor, "forward", wraps=predictor.forward)
                            )
                        )
                        decoder = predictor.last_fc
                        calls.append(
                            stack.enter_context(
                                mock.patch.object(decoder, "forward", wraps=decoder.forward)
                            )
                        )
                    learner.train(batch, 10, 0)

                self.assertTrue(restore.called)
                for call in restore.call_args_list:
                    frames = call.args[0]
                    self.assertEqual(frames.ndim, 4)
                    self.assertEqual(frames.dtype, torch.uint8)
                    self.assertLessEqual(len(frames), limit)
                # The input without identity is a prefix view of the same pixels.
                for plain, conditioned in (forwards[:2], forwards[2:]):
                    self.assertEqual(plain.call_count, conditioned.call_count)
                    for left, right in zip(plain.call_args_list, conditioned.call_args_list):
                        self.assertEqual(left.args[0].data_ptr(), right.args[0].data_ptr())
                for decoder_calls in calls:
                    sizes = [call.args[0].size(0) for call in decoder_calls.call_args_list]
                    self.assertEqual(sum(sizes), 2 * (63 + 67))
                    self.assertLessEqual(max(sizes), limit)
                for predictor in online:
                    slots = predictor.optimizer.state.values()
                    self.assertEqual({int(slot["step"]) for slot in slots}, {2})
                for predictor in targets:
                    self.assertTrue(all(p.grad is None for p in predictor.parameters()))

    def test_cds_pixel_updates_match_dense_predictors(self) -> None:
        """Compare microbatches to independent, masked full-batch predictor updates.

        Returns:
            None. Check the original pixel losses, identity placement, PER alignment,
            gradients and optimizer state, including a subsequent all-padding group.
        """
        args, _, learner, batch, _ = image_rollout("cds", episode_limit=4, cnn_microbatch_size=5)
        explorer = learner.explorer
        online = (explorer.eval_predict_without_id, explorer.eval_predict_with_id)
        targets = (explorer.target_predict_without_id, explorer.target_predict_with_id)
        # Isolate the reduction and loss scaling from float32 convolution rounding.
        for predictor in online + targets:
            predictor.double()
        plain, conditioned = copy.deepcopy(online)
        frames = batch["obs"].double()
        frames[..., :4] = 0
        frames[..., -5:] = 0
        actions = batch["actions_onehot"][:, :-1]
        history = torch.randn(4, 4, args.hidden_dim, dtype=torch.float64, requires_grad=True)
        mask = torch.ones(2, 4, 1)
        mask[0, 2:] = 0
        # The valid rows split 5, 5, 2. Small weights also exercise the divisor
        # when the gradient norm stays below the clipping threshold.
        weights = torch.tensor([0.0001, 0.0004])
        row_weights = weights.repeat_interleave(8)
        ids = torch.eye(2, dtype=torch.float64).repeat_interleave(4, dim=0).repeat(2, 1)
        pixels = frames.transpose(1, 2).flatten(3)
        base = torch.cat(
            (
                history.detach().flatten(0, 1),
                pixels[:, :, :-1].flatten(0, 2),
                actions.transpose(1, 2).flatten(0, 2),
            ),
            dim=-1,
        )
        with_id = torch.cat((base, ids), dim=-1)
        following = pixels[:, :, 1:].flatten(0, 2)
        with torch.no_grad():
            log_p = targets[0].get_log_pi(base, following)
            log_q = targets[1].get_log_pi(with_id, following, ids)
            expected = (args.cds_identity_coef * log_q - log_p).reshape(2, 2, 4, 1)

        for valid in (mask, torch.zeros_like(mask)):
            row_mask = valid[:, None].expand_as(expected).reshape(-1, 1)
            plain.update(base, following, row_mask, row_weights)
            conditioned.update(with_id, following, ids, row_mask, row_weights)
            actual = explorer.prediction_rewards_and_update(
                frames[..., 4:-5], actions, history, valid, weights
            )
            self.assertFalse(actual.requires_grad)
            self.assertIsNone(history.grad)
            torch.testing.assert_close(actual, expected * valid[:, None], rtol=1e-10, atol=1e-10)
            for model, dense in zip(online, (plain, conditioned)):
                torch.testing.assert_close(
                    model.state_dict(), dense.state_dict(), rtol=1e-9, atol=1e-11
                )
                torch.testing.assert_close(
                    model.optimizer.state_dict(),
                    dense.optimizer.state_dict(),
                    rtol=1e-9,
                    atol=1e-11,
                )
                for p, q in zip(model.parameters(), dense.parameters()):
                    torch.testing.assert_close(p.grad, q.grad, rtol=1e-9, atol=1e-11)

    def test_ices_limits_world_image_batches(self) -> None:
        """Bound restoration and both decoders, including the final partial microbatch.

        Returns:
            None. Two views make the automatic 32-frame limit 16 joint transitions.
            Even a budget below two frames must allow one complete joint state.
        """
        for frames, rows in ((0, 16), (5, 2), (1, 1)):
            with self.subTest(frames=frames):
                length = rows + 1
                _, _, _, batch, explorer = image_rollout(
                    "ices",
                    batch_size=1,
                    episode_limit=length,
                    cnn_microbatch_size=frames,
                )
                # Sample compact bytes through the regular replay path. The odd
                # border must be restored only for the selected transition pairs.
                scheme = {key: value for key, value in batch.scheme.items() if key != "filled"}
                scheme["obs"] = dict(
                    scheme["obs"],
                    image_layout="pixels",
                    storage_shape=(3, 40, 35),
                    dtype=torch.uint8,
                )
                scheme["state"] = dict(scheme["state"], dtype=torch.uint8)
                batch["obs"][..., :4] = 0
                batch["obs"][..., -5:] = 0
                replay = buffers.ReplayBuffer(scheme, batch.groups, 1, batch.max_seq_length)
                replay.insert_episode_batch(batch)
                self.assertEqual(replay["state"].shape[-1], 35)
                namespace = explorer._train_world.__func__.__globals__
                restore = mock.Mock(wraps=namespace["restore_image_border"])
                baseline = explorer.world_bl_global.mlp[-1]
                decoder = explorer.world_model.generation_net.mlp[-1]
                with mock.patch.dict(
                    namespace, restore_image_border=restore
                ), mock.patch.object(
                    baseline, "forward", wraps=baseline.forward
                ) as predict, mock.patch.object(
                    decoder, "forward", wraps=decoder.forward
                ) as generate:
                    explorer.train(replay, 10)

                self.assertEqual(
                    [call.args[0].size(0) for call in generate.call_args_list], [rows, 1]
                )
                # The baseline also runs without gradients to condition the CVAE prior.
                self.assertEqual(
                    [call.args[0].size(0) for call in predict.call_args_list], [rows, 1] * 2
                )
                self.assertTrue(restore.called)
                for call in restore.call_args_list:
                    images = call.args[0]
                    self.assertEqual(images.ndim, 5)
                    self.assertLessEqual(images.size(0), rows)
                    self.assertEqual(images.dtype, torch.uint8)

    def test_ices_world_updates_match_unsplit_training(self) -> None:
        """Check gradient accumulation, optimizer history and logging across uneven chunks.

        Returns:
            None. With fixed reparameterization noise, both branches must reproduce
            the dense update for each valid horizon. The short episode's final image
            is a prediction target, and neither its padding nor empty horizons train.
        """

        def fixed_sample(
            distribution: torch.distributions.Normal,
            sample_shape: torch.Size = torch.Size(),
        ) -> torch.Tensor:
            """Use the same latent noise for each row while preserving both derivatives.

            Args:
                distribution: Guide Gaussian with differentiable mean and scale.
                sample_shape: ICES requests a single latent per transition.

            Returns:
                Reparameterized samples with the original batch and latent axes.
            """
            self.assertEqual(sample_shape, torch.Size())
            return distribution.loc + 0.25 * distribution.scale

        def fit(frames: int) -> Dict[str, Any]:
            """Run both optimizers on identical data with a specified frame budget.

            Args:
                frames: Maximum number of agent images in a world-model input.

            Returns:
                Parameters, optimizer moments, learning rates and pre-clipping metrics.
            """
            torch.manual_seed(17)
            _, _, _, batch, explorer = image_rollout(
                "ices",
                episode_limit=4,
                world_prediction_horizon=4,
                cnn_microbatch_size=frames,
            )
            # Five, three and one valid pairs. The fourth offset has no pairs.
            batch["filled"][0, 3:] = 0
            batch["filled"][1, 4:] = 0
            batch["terminated"][0].zero_()
            batch["terminated"][0, 1] = 1
            batch["terminated"][1].zero_()
            # Double precision isolates gradient weighting from convolution rounding.
            batch.data.transition_data["state"] = batch["state"].double()
            explorer.world_model.double()
            with pyro.get_param_store().scope(explorer._param_store_state), mock.patch.object(
                pyro.distributions.Normal, "rsample", fixed_sample
            ), mock.patch.object(np.random, "shuffle"):
                explorer._train_world(batch, 10)
                explorer._train_world(batch, 10)
                self.assertTrue(explorer.world_flag)
                result: Dict[str, Any] = {"model": explorer.world_model.state_dict()}
                for branch, baseline, variational in (
                    ("global", explorer.world_bl_optimizer_global, explorer.world_optimizer_global),
                    ("local", explorer.world_bl_optimizer_local, explorer.world_optimizer_local),
                ):
                    result[branch] = baseline.state_dict()
                    result[branch + "_svi"] = variational.get_state()
                    self.assertTrue(baseline.state)
                    self.assertEqual({int(slot["step"]) for slot in baseline.state.values()}, {3})
                    steps = [
                        int(slot["step"])
                        for state in result[branch + "_svi"].values()
                        for slot in state["state"].values()
                    ]
                    self.assertEqual(max(steps), 3)
                    self.assertGreater(explorer.logger.stats["world_grad_norm_" + branch], 0)
                result["metrics"] = explorer.logger.stats
                return result

        dense = fit(32)
        split = fit(4)
        torch.testing.assert_close(split, dense, rtol=1e-8, atol=1e-10)

    def test_ices_image_rewards_match_full_model_on_valid_transitions(self) -> None:
        """Check both KL formulas against full inference with one padded transition.

        Returns:
            None. Reward inference skips padding, latent draws and the image decoder.
        """
        for mode in ("original", "standard"):
            with self.subTest(mode=mode), torch.no_grad():
                args, _, _, batch, explorer = image_rollout(
                    "ices", intrinsic_kl_mode=mode, cnn_microbatch_size=2
                )
                batch["filled"][1, -1] = 0
                model = explorer.world_model
                states = batch["state"][:, :-1].reshape(4, -1) / 255.0
                joint = batch["actions"][:, :-1].reshape(4, args.n_agents)
                expected = []
                with pyro.get_param_store().scope(explorer._param_store_state):
                    full = model.model_global(states, joint)[:2]
                    for agent in range(args.n_agents):
                        masked = joint.clone()
                        masked[:, agent] = -1
                        local = model.model_local(states, masked)[:2]
                        score = explorer._kl_div(*full, *local)
                        if mode == "original":
                            expected.append(1.0 - torch.exp(-score))
                        else:
                            expected.append(-torch.expm1(-score))
                reference = torch.stack(expected, dim=-1).reshape(2, 2, args.n_agents)
                reference[1, 1] = 0
                with mock.patch.object(model.generation_net, "forward") as decoder:
                    rng = torch.get_rng_state()
                    actual = explorer.get_intrinsic_rewards(batch)
                    decoder.assert_not_called()
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)

    def test_decoder_restores_full_resolution(self) -> None:
        """NatureCNN's inverse must restore odd, rectangular, grayscale, and 224-pixel shapes.

        Returns:
            None: Assertions check spatial dimensions and differentiation to latent features.
        """
        args, _, _, _, explorer = image_rollout("ices")
        decoder_type = type(explorer.world_bl_global.mlp[-1])
        for shape in ((3, 224, 224), (1, 41, 45), (2, 3, 40, 44)):
            with self.subTest(shape=shape):
                decoder = decoder_type(8, shape, args)
                features = torch.randn(2, 8, requires_grad=True)
                pixels = decoder(features)
                self.assertEqual(pixels.shape, (2, *shape))
                pixels.square().mean().backward()
                self.assertGreater(features.grad.abs().sum().item(), 0)

    def test_unscaled_image_checkpoints_fail_before_weights_load(self) -> None:
        """Reject matching CNN shapes trained with a different intensity scale.

        Returns:
            None. Older checkpoints omitted pixel scaling from the model metadata.
            No tensor may load if the scale is missing or incompatible.
        """
        _, _, learner, _, _ = image_rollout("qmix")
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            path = Path(directory) / "checkpoint_metadata.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data.pop("cnn_pixel_divisor", None), 255)
            for saved in (data, dict(data, cnn_pixel_divisor=1)):
                path.write_text(json.dumps(saved), encoding="utf-8")
                with mock.patch.object(torch, "load", wraps=torch.load) as read:
                    with self.assertRaisesRegex(ValueError, "cnn_pixel_divisor"):
                        learner.load_models(directory)
                    read.assert_not_called()

    def test_image_networks_survive_checkpoint_roundtrip(self) -> None:
        """Reload every newly supported algorithm's CNNs into freshly initialized components.

        Returns:
            None: Assertions fail on missing encoder, decoder, critic, or distance-model state.
        """
        for name in (
            "mat_dec",
            "commformer",
            "happo",
            "magic",
            "updet",
            "qplex",
            "maven",
            "emc",
            "ices",
            "cds",
            "maser",
            "eoi",
        ):
            with self.subTest(algorithm=name):
                # Preserve coverage of both IVF networks in addition to the classifier.
                options = {"eoi_mode": "exploration"} if name == "eoi" else {}
                _, _, learner, _, explorer = image_rollout(name, **options)
                models = online_networks(name, learner, explorer)
                with torch.no_grad():
                    for model in models.values():
                        for p in model.parameters():
                            p.add_(0.03125)
                expected = {key: copy.deepcopy(model.state_dict()) for key, model in models.items()}
                _, _, restored, _, restored_explorer = image_rollout(name, **options)
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    if explorer is not None:
                        explorer.save_models(directory)
                    restored.load_models(directory)
                    if restored_explorer is not None:
                        restored_explorer.load_models(directory)
                actual = online_networks(name, restored, restored_explorer)
                self.assertEqual(actual.keys(), expected.keys())
                for key, model in actual.items():
                    self.assertEqual(model.state_dict().keys(), expected[key].keys())
                    for parameter, value in model.state_dict().items():
                        torch.testing.assert_close(value, expected[key][parameter])

    def test_image_prioritized_updates(self) -> None:
        """Importance-weighted updates must return finite per-episode priorities for pixels.

        Returns:
            None: Assertions check the priorities returned by each affected off-policy learner.
        """
        for name in ("qplex", "maven", "emc", "ices", "cds", "maser", "updet"):
            with self.subTest(algorithm=name):
                args, _, learner, batch, _ = image_rollout(name, prioritized_buffer=True)
                kwargs = {"per_weights": torch.tensor([0.25, 1.0])}
                if name == "emc":
                    kwargs["ec_buffer"] = EpisodicMemoryBuffer(args, batch.scheme)
                priorities = learner.train(batch, 10, 0, **kwargs)
                self.assertEqual(priorities.shape, (args.batch_size,))
                self.assertTrue(np.isfinite(priorities).all())
                self.assertTrue((priorities >= 0).all())

    def test_auxiliary_optimizer_roundtrip(self) -> None:
        """Resume the new image predictors and intrinsic networks with their optimizer moments.

        Returns:
            None: Assertions detect a checkpoint that restores weights but loses training state.
        """
        check = checkpoints.TestCheckpointRegressions()
        for name in ("cds", "ices", "maser"):
            with self.subTest(algorithm=name):
                _, _, learner, _, _ = image_rollout(name)
                _, _, restored, _, _ = image_rollout(name)
                if name == "cds":
                    before = [
                        learner.explorer.eval_predict_with_id.optimizer,
                        learner.explorer.eval_predict_without_id.optimizer,
                    ]
                    after = [
                        restored.explorer.eval_predict_with_id.optimizer,
                        restored.explorer.eval_predict_without_id.optimizer,
                    ]
                elif name == "ices":
                    before = [learner.int_optimiser, learner.int_c_optimiser]
                    after = [restored.int_optimiser, restored.int_c_optimiser]
                else:
                    before, after = [learner.optimiser], [restored.optimiser]
                for optimizer in before:
                    check.populate_optimizer(optimizer)
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    restored.load_models(directory)
                for original, loaded in zip(before, after):
                    check.assert_state_equal(loaded.state_dict(), original.state_dict())

    def test_maser_requires_distance_model_and_optimizer_parameters(self) -> None:
        """Vector MASER checkpoints must include the complete distance model.

        Returns:
            None: Missing weights and truncated optimizer groups both fail to load.
        """
        _, _, learner, _ = rollout("maser")
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            (Path(directory) / "distance.th").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "distance.th"):
                learner.load_models(directory)
            learner.save_models(directory)
            optimizer = learner.optimiser.state_dict()
            optimizer["param_groups"][0]["params"].pop()
            torch.save(optimizer, Path(directory) / "opt.th")
            with self.assertRaisesRegex(ValueError, "parameter group"):
                learner.load_models(directory)

    def test_critic_microbatches_bound_strided_pixel_copies(self) -> None:
        """Train image critics on episode views with gaps between the stored sequences.

        Returns:
            None. Live and target CNNs may read replay directly or gather at most
            three frames at once, including during backward. Each live CNN must update.
        """
        shared = ("ia2c", "ippo", "maa2c", "mappo", "coma")
        names = ("maddpg", "maddpg_ns", "coma_ns", "ia2c_ns", "ippo_ns", "maa2c_ns", "mappo_ns")
        for name in names + shared:
            with self.subTest(algorithm=name):
                torch.manual_seed(17)
                # PPO's default GAE uses only the live critic. Exercise the delayed
                # critic too by bootstrapping its n-step returns.
                options = {}
                if name in ("ippo", "mappo", "ippo_ns", "mappo_ns"):
                    options["advantage_estimator"] = "nstep"
                args, _, learner, batch, _ = image_rollout(
                    name,
                    episode_limit=4,
                    cnn_microbatch_size=3,
                    obs_individual_obs=name not in ("ia2c", "ippo", "ia2c_ns", "ippo_ns"),
                    **options,
                )
                # Trim the last slot of each episode as replay does. Give local and
                # joint images distinct values and keep a truncated second episode.
                batch = batch[:, :4]
                batch["state"].copy_(255 - batch["obs"])
                batch["terminated"][0, 1] = 1
                batch["filled"][0, 3:] = 0
                pixels = (batch["state"], batch["obs"])
                originals = [x.clone() for x in pixels]
                replay = {x.untyped_storage().data_ptr() for x in pixels}
                live, target = learner.critic, learner.target_critic
                if name in shared:
                    online = [live.cnn]
                    targets = [target.cnn]
                elif name == "maddpg":
                    online = [live.critic.cnn]
                    targets = [target.critic.cnn]
                else:
                    online = [head.cnn for head in live.critics]
                    targets = [head.cnn for head in target.critics]
                weights = [net.cnn[0].weight for net in online]
                before = [w.detach().clone() for w in weights]
                calls = {net: [] for net in online + targets}
                encode = type(online[0])._encode

                def watch_pixels(net: TrainableImageEncoder, images: torch.Tensor) -> torch.Tensor:
                    """Measure the storage behind a CNN slice before normalization.

                    Args:
                        net: Encoder receiving this microbatch.
                        images: Frames selected on the rollout device.

                    Returns:
                        Original CNN features with gradients intact.
                    """
                    if net in calls:
                        storage = images.untyped_storage()
                        frames = len(images)
                        if storage.data_ptr() not in replay:
                            # A small slice can keep a full reshaped rollout alive.
                            frames = storage.nbytes() // (images[0].numel() * images.element_size())
                        calls[net].append(frames)
                    return encode(net, images)

                with mock.patch.object(type(online[0]), "_encode", watch_pixels):
                    learner.train(batch, 10, 0)
                for sizes in calls.values():
                    self.assertTrue(sizes)
                    self.assertLessEqual(max(sizes), args.cnn_microbatch_size)
                for old, new in zip(before, weights):
                    self.assertTrue(torch.isfinite(new.grad).all())
                    self.assertFalse(torch.equal(old, new))
                for old, new in zip(originals, pixels):
                    torch.testing.assert_close(old, new)

    def test_maddpg_shares_joint_image_state(self) -> None:
        """Check the visual state supplied to every shared MADDPG critic evaluation.

        Returns:
            None: Both agents must see both frames in environment order at each batch
            and time index, including when a microbatch splits a team. Optional local
            observations and agent IDs stay agent-specific.
        """
        for local, limit in ((False, 0), (True, 0), (False, 3), (True, 3)):
            with self.subTest(obs_individual_obs=local, limit=limit), torch.no_grad():
                args, _, learner, batch, _ = image_rollout(
                    "maddpg",
                    obs_individual_obs=local,
                    cnn_microbatch_size=limit,
                )
                # Compare the dense reference to a strided successor slice.
                if limit:
                    batch = batch[:, 1:]
                critic = learner.critic
                head = critic.critic
                features = head.cnn(batch["state"].contiguous())
                self.assertFalse(torch.equal(features[:, :, 0], features[:, :, 1]))
                joint = torch.cat((features[:, :, 0], features[:, :, 1]), dim=-1)
                actions = batch["actions_onehot"].flatten(2)
                inputs = learner._build_inputs(batch)
                extras = inputs[-1]

                # Inspect the actual features. Repeating one agent's image also gives
                # the correct input width and can produce finite, trainable Q-values.
                with mock.patch.object(head.fc1, "forward", wraps=head.fc1.forward) as fc1:
                    critic(inputs, actions.unsqueeze(2).expand(-1, -1, args.n_agents, -1))
                rows = fc1.call_args.args[0].reshape(*features.shape[:3], -1)
                for agent in range(args.n_agents):
                    expected = [joint]
                    if local:
                        expected.append(features[:, :, agent])
                    expected.extend((extras[:, :, agent], actions))
                    torch.testing.assert_close(rows[:, :, agent], torch.cat(expected, dim=-1))

    def test_mat_optional_local_observation(self) -> None:
        """MAT's optional local-observation input also accepts pixels and trains the critic CNN.

        Returns:
            None: Assertions fail if the additional observation retains raw spatial axes.
        """
        _, mac, learner, batch, _ = image_rollout("mat_dec", obs_individual_obs=True)
        mac.init_hidden(batch.batch_size)
        with torch.no_grad():
            for t in range(batch.max_seq_length):
                _, extras = mac.select_actions(batch, t, 10)
                for key, value in extras.items():
                    if key in batch.scheme:
                        batch[key][:, t].copy_(value.reshape_as(batch[key][:, t]))
        learner.train(batch, 10, 0)
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in mac.agent.critic.cnn.parameters()
            )
        )

    def test_simulator_harness_reports_image_failures(self) -> None:
        """Select mixed-case algorithm names and reject the obsolete image-assertion exemption.

        Returns:
            None: Assertions fail if CommFormer selects no cases or an image error is hidden.
        """
        entry_point = mock.Mock(side_effect=AssertionError("image regression"))
        spec = importlib.util.spec_from_file_location(
            "image_simulator_harness", ROOT / "tests/runtime/test_training_framework.py"
        )
        module = importlib.util.module_from_spec(spec)
        package = ModuleType("pymarlzooplus")
        package.pymarlzooplus = entry_point
        with isolated_project_imports({"pymarlzooplus": package}):
            with mock.patch.object(
                sys, "argv", ["test", "--algo", "CommFormer", "--env", "pettingzoo"]
            ):
                spec.loader.exec_module(module)
        module.TestsTrainingFramework.setUpClass()
        cases = module.TestsTrainingFramework.train_framework_params_dict
        self.assertTrue(cases)
        self.assertTrue(all("CommFormer" in name for name in cases))
        name = "pettingzoo_pistonball_v6_CommFormer_raw"
        self.assertEqual(cases[name]["env_args"]["kwargs"], "('n_pistons',4),")
        case = module.TestsTrainingFramework("test_training_framework")
        case.train_framework_params_dict = {name: cases[name]}
        result = unittest.TestResult()
        with mock.patch.object(module.time, "sleep"), mock.patch("builtins.print"):
            case.run(result)
        self.assertFalse(result.wasSuccessful())
        self.assertGreater(len(result.failures), 0)
        entry_point.assert_called_once()

    def test_eoi_target_interpolation_and_input_ownership(self) -> None:
        """EOI must preserve input pixels and update targets with a convex Polyak average.

        Returns:
            None: Assertions check the complete CNN/value target update and unmodified images.
        """
        args, _, _, batch, explorer = image_rollout(
            "eoi",
            eoi_mode="exploration",
            eoi_batch_size=1000,
        )
        observations = batch["obs"][:, 0].numpy().copy()
        original = observations.copy()
        explorer.build_obs(observations[0])
        np.testing.assert_array_equal(observations, original)
        previous = [p.detach().clone() for p in explorer.ivf_tar.parameters()]
        explorer.train(batch)
        tau = args.ivf_target_update_coef
        for before, current, target in zip(
            previous, explorer.ivf.parameters(), explorer.ivf_tar.parameters()
        ):
            torch.testing.assert_close(target, (1 - tau) * before + tau * current)

    def test_eoi_auxiliary_ivf_learns_from_images_and_q_vectors(self) -> None:
        """Exercise QMIX backward after the scalar IVF restores its trainable weights.

        Returns:
            None. The IVF learns without modifying float or compact byte replay.
            Checkpointing must work even when the frame limit exceeds the batch.
        """
        for limit in (0, 2, 64):
            with self.subTest(cnn_microbatch_size=limit):
                _, mac, learner, batch, explorer = image_rollout(
                    "eoi",
                    learner="q_learner",
                    agent_output_type="q",
                    action_selector="epsilon_greedy",
                    eoi_mode="auxiliary_gradient",
                    eoi_batch_size=3,
                    cnn_microbatch_size=limit,
                )
                if limit:
                    # Compact replay stores only the image content and lets the
                    # local observations and joint image state share its bytes.
                    pixels = batch["obs"][..., 4:-5].to(torch.uint8)
                    batch.data.transition_data["obs"] = pixels
                    batch.data.transition_data["state"] = pixels
                original = batch["obs"].clone()
                mac.init_hidden(batch.batch_size)
                with torch.no_grad():
                    for step in range(batch.max_seq_length - 1):
                        mac.select_actions(batch, step, 0)
                encoder = explorer.ivf.cnn
                before = [p.detach().clone() for p in encoder.parameters()]
                explorer.train(batch)
                learner.train(batch, 10, 0)
                self.assertTrue(
                    any(not torch.equal(p, q) for p, q in zip(before, encoder.parameters()))
                )
                self.assertTrue(all(torch.isfinite(p).all() for p in encoder.parameters()))
                torch.testing.assert_close(original, batch["obs"])

    def test_eoi_live_image_objective_tracks_only_legal_q_values(self) -> None:
        """Compare the live gradient with a direct evaluation of the fitted scalar IVF.

        Returns:
            None. Only regression needs CNN gradients. The agent objective retains
            the weighted derivatives for legal actions even across a partial chunk.
        """
        args, _, _, batch, explorer = image_rollout(
            "eoi",
            learner="q_learner",
            agent_output_type="q",
            action_selector="epsilon_greedy",
            eoi_mode="auxiliary_gradient",
            eoi_batch_size=3,
            cnn_microbatch_size=0,
        )
        batch["avail_actions"][0, 0, 1, 0] = 0
        live = torch.randn_like(batch["eoi_q_values"][:, :-1], requires_grad=True)
        target = torch.randn_like(live, requires_grad=True)
        weights = torch.tensor([0.25, 1.0])
        ivf = explorer.ivf
        frozen_rows = []

        def watch_encoder(
            module: torch.nn.Module,
            inputs: Tuple[torch.Tensor, ...],
            features: torch.Tensor,
        ) -> None:
            """Record graph ownership during the live pass through the fitted CNN.

            Args:
                module: Online IVF encoder used for both regression and live scoring.
                inputs: Current image rows in channel-first order.
                features: Encoded rows before adding agent identities and Q-values.

            Returns:
                None. Frozen image features must have no path back to the Q-vector.
            """
            if not next(module.parameters()).requires_grad:
                frozen_rows.append(len(features))
                self.assertFalse(torch.is_grad_enabled())
                self.assertFalse(inputs[0].requires_grad)
                self.assertFalse(features.requires_grad)

        with ivf.cnn.register_forward_hook(watch_encoder):
            objective, loss = explorer.auxiliary_gradient(batch, live, target, weights)
        objective.backward()
        self.assertEqual(sum(frozen_rows), live.numel() // args.n_actions)
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNone(target.grad)
        self.assertTrue(all(p.grad is None and p.requires_grad for p in ivf.parameters()))

        # Evaluate all valid rows together with the fitted weights held constant.
        # Each episode has the same length. Sum agents before averaging transitions.
        reference = live.detach().requires_grad_()
        legal = batch["avail_actions"][:, :-1].bool()
        ids = torch.eye(args.n_agents).expand(*live.shape[:-1], -1)
        pixels = batch["obs"][:, :-1].flatten(3)
        inputs = torch.cat((pixels, ids, reference.masked_fill(~legal, 0.0)), dim=-1)
        values = ivf(inputs.flatten(0, 2)).reshape(live.shape[:-1])
        expected = (values.sum(-1) * weights[:, None]).mean()
        expected_grad = torch.autograd.grad(expected, reference)[0]
        self.assertGreater(expected_grad.abs().sum().item(), 0.0)
        torch.testing.assert_close(objective, expected)
        torch.testing.assert_close(live.grad, expected_grad)
        self.assertEqual(live.grad[~legal].count_nonzero().item(), 0)

    def test_maser_distance_encoder_is_optimized(self) -> None:
        """MASER's distance loss must own and update the distance CNN and prediction head.

        Returns:
            None: Assertions detect a distance model omitted from the optimizer.
        """
        _, _, learner, batch, _ = image_rollout("maser")
        distance = list(learner.distance.parameters())
        owned = {id(p) for group in learner.optimiser.param_groups for p in group["params"]}
        self.assertTrue(all(id(p) in owned for p in distance))
        before = [p.detach().clone() for p in distance]
        learner.train(batch, 10, 0)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, distance)))

    def test_single_episode_and_empty_auxiliary_inputs(self) -> None:
        """Image recurrent paths must preserve axes with one sample and no appended features.

        Returns:
            None: Assertions cover empty action/identity features and one-transition episodes.
        """
        for name in ("qplex", "emc", "cds", "maven", "updet"):
            with self.subTest(algorithm=name):
                options = dict(batch_size=1, batch_size_run=1, episode_limit=1)
                if name in ("maven", "updet"):
                    options.update(obs_agent_id=False, obs_last_action=False)
                args, mac, learner, batch, _ = image_rollout(name, **options)
                mac.init_hidden(1)
                actions, _ = mac.select_actions(batch, 0, 0)
                self.assertEqual(actions.numel(), args.n_agents)
                kwargs = (
                    {"ec_buffer": EpisodicMemoryBuffer(args, batch.scheme)} if name == "emc" else {}
                )
                learner.train(batch, 10, 0, **kwargs)


if __name__ == "__main__":
    unittest.main()
