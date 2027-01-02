from __future__ import annotations

import copy
import json
import logging
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import torch

from pymarlzooplus.utils.learning.checkpoint_utils import load_optimizer_state
from tests.algorithms.test_algorithm_configs import configured_args
from tests.algorithms.test_training_regressions import rollout
from tests.components.test_prioritized_replay import config, make_data, make_learner

if TYPE_CHECKING:
    from torch.optim import Optimizer


class TestCheckpointRegressions(unittest.TestCase):
    """Restore trained state into freshly initialized components rather than the saved instance."""

    @classmethod
    def setUpClass(cls) -> None:
        """Use one CPU thread for the small checkpoint fixtures.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def assert_state_equal(self, actual: Any, expected: Any) -> None:
        """Compare nested optimizer/model state, including all tensor values.

        Args:
            actual (Any): Nested checkpoint value: mappings, sequences, tensors, and scalar
                leaves are compared recursively.
            expected (Any): Nested checkpoint value: mappings, sequences, tensors, and scalar
                leaves are compared recursively.

        Returns:
            None: No value is returned.
        """
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_state_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_state_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    @staticmethod
    def populate_optimizer(optimizer: Optimizer) -> None:
        """Create genuine optimizer moments and change weights using a deterministic gradient.

        Args:
            optimizer (Optimizer): Optimizer that owns the parameters updated by this operation.

        Returns:
            None: No value is returned.
        """
        optimizer.zero_grad()
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = torch.full_like(parameter, 0.1)
        optimizer.step()
        optimizer.zero_grad()

    def test_equal_width_agent_inputs_rejected_before_loading(self) -> None:
        """Swap identity and previous action when both have two input columns.

        Returns:
            None. Both differences must be reported before even the first running
            statistic or model tensor is read, despite identical weight shapes.
        """
        _, mac, source, batch = rollout(
            "qmix",
            n_actions=2,
            obs_agent_id=True,
            obs_last_action=False,
        )
        source.train(batch, 10, 0)
        _, other_mac, restored, _ = rollout(
            "qmix",
            n_actions=2,
            obs_agent_id=False,
            obs_last_action=True,
        )
        self.assertEqual(
            [p.shape for p in mac.parameters()],
            [p.shape for p in other_mac.parameters()],
        )
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            with mock.patch.object(torch, "load", wraps=torch.load) as read:
                with self.assertRaisesRegex(ValueError, "obs_agent_id") as failure:
                    restored.load_models(directory)
                read.assert_not_called()
            message = str(failure.exception)
            self.assertIn("obs_agent_id: saved=True, current=False", message)
            self.assertIn("obs_last_action: saved=False, current=True", message)

    def test_qmix_resume_uses_new_rate_on_first_update_and_resave(self) -> None:
        """Compare a changed-rate resume against an uninterrupted Adam update.

        Returns:
            None. The same batch and live moments give the same parameter change
            as setting the learning rate on the uninterrupted optimizer by hand.
        """
        _, _, source, batch = rollout("qmix", lr=0.0005)
        source.train(batch, 10, 0)
        source.train(batch, 20, 1)
        _, _, resumed, _ = rollout("qmix", lr=0.00005)
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
                resumed.load_models(directory)
            message = " ".join(logs.output)
            self.assertIn("opt.th", message)
            self.assertIn("0.0005", message)
            self.assertIn("5e-05", message)
            source.optimiser.param_groups[0]["lr"] = 0.00005
            self.assert_state_equal(resumed.optimiser.state_dict(), source.optimiser.state_dict())
            before = [p.detach().clone() for p in resumed.params]
            source.train(batch, 30, 2)
            resumed.train(batch, 30, 2)
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(resumed.params, before)))
            for actual, expected in zip(resumed.params, source.params):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            resumed.save_models(directory)
            saved = torch.load(Path(directory) / "opt.th", weights_only=True)
            self.assert_state_equal(saved, source.optimiser.state_dict())

    def test_optimizer_overrides_are_per_group_and_only_changes_are_logged(self) -> None:
        """Restore Adam with one unchanged group and one independently configured group.

        Returns:
            None. History transfers to live parameters, the input state stays
            intact, and only the four changed settings are reported.
        """
        source = torch.optim.Adam(
            [
                {"params": [torch.nn.Parameter(torch.ones(2))], "lr": 0.003},
                {"params": [torch.nn.Parameter(torch.ones(3))], "lr": 0.007},
            ]
        )
        self.populate_optimizer(source)
        saved = copy.deepcopy(source.state_dict())
        first = torch.nn.Parameter(torch.zeros(2))
        second = torch.nn.Parameter(torch.zeros(3))
        resumed = torch.optim.Adam(
            [
                {"params": [first], "lr": 0.003},
                {
                    "params": [second],
                    "lr": 0.0007,
                    "betas": (0.8, 0.95),
                    "eps": 0.00001,
                    "weight_decay": 0.002,
                },
            ]
        )
        requested = copy.deepcopy(resumed.state_dict()["param_groups"])
        with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
            load_optimizer_state(resumed, saved, "policy")
        self.assertEqual(len(logs.output), 1)
        for token in ("policy group 1", "lr", "betas", "eps", "weight_decay"):
            self.assertIn(token, logs.output[0])
        self.assert_state_equal(saved, source.state_dict())
        self.assert_state_equal(resumed.state_dict()["param_groups"], requested)
        self.assert_state_equal(resumed.state_dict()["state"], saved["state"])
        self.assertIs(resumed.param_groups[0]["params"][0], first)
        self.assertIs(resumed.param_groups[1]["params"][0], second)

    def test_checkpoint_allows_execution_changes(self) -> None:
        """Keep run budgets, logging, storage and hardware independent of model settings.

        Returns:
            None. A CPU receiver with different execution choices loads identical weights.
        """
        _, mac, source, _ = rollout("qmix")
        _, other_mac, restored, _ = rollout(
            "qmix",
            t_max=99,
            test_interval=34,
            log_interval=12,
            save_replay_buffer=True,
            buffer_cpu_only=False,
            replay_storage="disk",
            cnn_microbatch_size=2,
            cnn_features_dim=16,
        )
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            data = json.loads((Path(directory) / "checkpoint_metadata.json").read_text())
            for key in ("device", "device_cnn_modules", "use_cuda", "use_cuda_cnn_modules"):
                self.assertNotIn(key, data)
            restored.load_models(directory)
        self.assert_state_equal(mac.agent.state_dict(), other_mac.agent.state_dict())

    def test_gymma_reward_scale_is_part_of_the_training_task(self) -> None:
        """Keep reward units consistent across restarts without a replay checkpoint.

        Returns:
            None. Reducing individual predator rewards differently fails
            before any model tensor is read.
            Standalone evaluation allows the change with a task warning.
        """
        options = dict(key="mpe:CooperativePredatorPrey-v0", reward_scalarisation="sum")
        _, mac, source, _ = rollout("qmix", env="gymma", env_args=options)
        args, other, restored, _ = rollout("qmix", env="gymma", env_args=options.copy())
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            restored.load_models(directory)
            args.env_args["reward_scalarisation"] = "mean"
            with mock.patch.object(torch, "load", wraps=torch.load) as read:
                with self.assertRaisesRegex(ValueError, "env_args.reward_scalarisation"):
                    restored.load_models(directory)
                read.assert_not_called()
            args.evaluate = True
            with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
                restored.load_models(directory)
            self.assertIn("env_args.reward_scalarisation", logs.output[0])
            self.assert_state_equal(mac.agent.state_dict(), other.agent.state_dict())

    def test_mpe_team_score_checkpoints_require_scalar_units(self) -> None:
        """Distinguish a scalar score from earlier reductions of repeated copies.

        Returns:
            None. Both Gymma modes can restore a current model. A checkpoint
            trained on a repeated reward fails before any tensor is loaded.
        """
        for key in (
            "mpe:DoubleSpread-4ag-v0",
            "mpe:SimpleSpeakerListener-v0",
            "mpe:ClimbingSpread-v0",
            "mpe:SimpleSpread-v0",
            "mpe:SimpleSpread-8-v0",
            "mpe:SimpleReference-v0",
        ):
            options = dict(key=key, reward_scalarisation="sum")
            args, _, learner, _ = rollout("qmix", env="gymma", env_args=options)
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                learner.save_models(directory)
                self.assertEqual(args.env_args["reward_scalarisation"], "sum")
                args.env_args["reward_scalarisation"] = "mean"
                learner.load_models(directory)
                path = Path(directory) / "checkpoint_metadata.json"
                metadata = json.loads(path.read_text())
                for old_mode in ("sum", "mean"):
                    metadata["env_args"]["reward_scalarisation"] = old_mode
                    path.write_text(json.dumps(metadata))
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, "env_args.reward_scalarisation"):
                            learner.load_models(directory)
                        read.assert_not_called()

    def test_shared_team_score_models_reject_doubled_training_rewards(self) -> None:
        """Check model restores across changes in shared scores, collisions and deliveries.

        Returns:
            None. Current checkpoints resume normally. Tasks that previously
            multiplied a shared score, charged extra collision penalties or
            missed deliveries reject unmarked models before tensor loading.
            Space Invaders retains its individual reward sum.
        """
        for env, key in (
            ("capturetarget", "CaptureTarget-6x6-1t-2a-v0"),
            ("boxpushing", "BoxPushing-6x6-2a-v0"),
            ("pettingzoo", "pistonball_v6"),
            ("pettingzoo", "cooperative_pong_v5"),
            ("pettingzoo", "entombed_cooperative_v3"),
            ("pettingzoo", "space_invaders_v2"),
        ):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                args, _, learner, _ = rollout("qmix", env=env, env_args={"key": key})
                learner.save_models(directory)
                learner.load_models(directory)
                self.assertNotIn("reward_scalarisation", args.env_args)
                path = Path(directory) / "checkpoint_metadata.json"
                metadata = json.loads(path.read_text())
                if key == "space_invaders_v2":
                    self.assertNotIn("reward_scalarisation", metadata["env_args"])
                    continue
                markers = {"reward_scalarisation": "team_score"}
                if env == "boxpushing":
                    markers["collision_rule"] = "one_penalty_per_agent"
                    markers["delivery_rule"] = "stop_at_goal"
                for field, value in markers.items():
                    self.assertEqual(metadata["env_args"].pop(field), value)
                    path.write_text(json.dumps(metadata))
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, f"env_args.{field}"):
                            learner.load_models(directory)
                        read.assert_not_called()
                    metadata["env_args"][field] = value

    def test_multi_speaker_listener_checkpoint_requires_the_same_pair_reduction(self) -> None:
        """Prevent training on a different scale after restoring a model.

        Returns:
            None. Restoring the same mode succeeds. A change of mode or
            a former per-agent sum fails before PyTorch reads any tensors.
        """
        options = dict(key="mpe:MultiSpeakerListener-v0", reward_scalarisation="sum")
        args, _, learner, _ = rollout("qmix", env="gymma", env_args=options)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            learner.load_models(directory)
            path = Path(directory) / "checkpoint_metadata.json"
            metadata = json.loads(path.read_text())
            with mock.patch.object(torch, "load", wraps=torch.load) as read:
                with mock.patch.dict(args.env_args, reward_scalarisation="mean"):
                    with self.assertRaisesRegex(ValueError, "env_args.reward_scalarisation"):
                        learner.load_models(directory)
                metadata["env_args"]["reward_scalarisation"] = "sum"
                path.write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, "env_args.reward_scalarisation"):
                    learner.load_models(directory)
                read.assert_not_called()

    def test_updet_climbing_spread_checkpoint_requires_the_same_identities(self) -> None:
        """Validate landmark embedding compatibility before loading tensors.

        Returns:
            None. The default retains historical metadata and three type rows.
            Each mode loads into a fresh matching model. Training and evaluation
            reject both directions of an incompatible architecture change.
        """
        scheme = {"obs": {"vshape": 14, "group": "agents"}}
        learners = []
        for enabled in (False, True):
            args = configured_args(
                "updet",
                env="gymma",
                env_args={"key": "mpe:ClimbingSpread-v0"},
                unit_dim=14,
                state_shape=28,
                n_actions=5,
                climbing_spread_landmark_ids=enabled,
            )
            _, learner, _ = make_learner(args, scheme, {"agents": 2})
            learners.append(learner)

        field = "climbing_spread_landmark_ids"
        for source, other in (learners, learners[::-1]):
            with tempfile.TemporaryDirectory() as directory:
                source.save_models(directory)
                path = Path(directory) / "checkpoint_metadata.json"
                metadata = json.loads(path.read_text(encoding="utf-8"))
                if source.args.climbing_spread_landmark_ids:
                    self.assertIs(metadata[field], True)
                else:
                    self.assertNotIn(field, metadata)
                _, restored, _ = make_learner(source.args, scheme, {"agents": 2})
                restored.load_models(directory)
                self.assert_state_equal(
                    restored.mac.agent.state_dict(),
                    source.mac.agent.state_dict(),
                )
                for evaluation in (False, True):
                    with mock.patch.object(other.args, "evaluate", evaluation):
                        with mock.patch.object(torch, "load", wraps=torch.load) as read:
                            with self.assertRaisesRegex(ValueError, field):
                                other.load_models(directory)
                            read.assert_not_called()

    def test_predator_progress_is_required_only_for_training_resumes(self) -> None:
        """Keep old sparse checkpoints usable and protect shaped reward moments.

        Returns:
            None. Changing the training signal stops either direction of
            resume before tensors load. Standalone evaluation still works.
        """
        scheme = {
            "obs": {"vshape": 16, "group": "agents"},
            "actions_onehot": {"vshape": (5,), "group": "agents"},
        }
        field = "mpe_predator_prey_progress"
        for name in ("qmix", "updet"):
            args = configured_args(
                name,
                env="gymma",
                n_agents=3,
                n_actions=5,
                unit_dim=16,
                state_shape=48,
            )
            args.env_args["key"] = "mpe:CooperativePredatorPrey-v0"
            for enabled in (False, True):
                args.mpe_predator_prey_progress = enabled
                _, source, _ = make_learner(args, scheme, {"agents": 3})
                with self.subTest(name=name, on=enabled), tempfile.TemporaryDirectory() as path:
                    source.save_models(path)
                    metadata = Path(path) / "checkpoint_metadata.json"
                    self.assertEqual(field in json.loads(metadata.read_text("utf-8")), enabled)
                    _, same, _ = make_learner(args, scheme, {"agents": 3})
                    same.load_models(path)
                    if enabled:
                        with mock.patch.object(args, "gamma", 0.8):
                            with self.assertRaisesRegex(ValueError, "gamma"):
                                same.load_models(path)
                    changed = copy.deepcopy(args)
                    changed.mpe_predator_prey_progress = not enabled
                    _, other, _ = make_learner(changed, scheme, {"agents": 3})
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, field):
                            other.load_models(path)
                        read.assert_not_called()
                    for mode in ("evaluate", "save_video", "save_replay"):
                        with mock.patch.object(changed, mode, True):
                            other.load_models(path)
                    self.assert_state_equal(
                        source.mac.agent.state_dict(),
                        other.mac.agent.state_dict(),
                    )

    def test_mpe_reward_changes_require_a_new_training_run(self) -> None:
        """Check model compatibility with reward, reset and movement rules.

        Returns:
            None. Disabled options match historical checkpoints. Changing
            any rule in either direction stops training before reading
            tensors. Standalone evaluation reports the change.
        """
        defaults = dict(
            mpe_spread_exclude_self_collisions=False,
            mpe_world_comm_food_proximity=False,
            mpe_multi_speaker_listener_linear_cutoff=False,
            mpe_multi_speaker_listener_avoid_initial_bonus=False,
            mpe_climbing_spread_require_overlap=False,
            mpe_climbing_spread_prefer_shared=False,
            mpe_double_spread_unique_agents=False,
            mpe_predator_prey_avoid_initial_capture=False,
            mpe_double_spread_avoid_positive_start=False,
            mpe_climbing_spread_avoid_positive_start=False,
            mpe_simple_adversary_avoid_positive_start=False,
            mpe_simple_tag_avoid_positive_start=False,
            mpe_world_comm_avoid_positive_start=False,
            mpe_sparse_predator_prey_avoid_initial_capture=False,
        )
        for key, field in (
            ("mpe:SimpleSpread-3-v0", "mpe_spread_exclude_self_collisions"),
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
            env = "gymma" if key.startswith("mpe:") else key.partition("-")[0].lower()
            settings = {"key": key}
            if env == "gymma":
                settings["reward_scalarisation"] = "sum"
            args, _, learner, _ = rollout("qmix", env=env, env_args=settings)
            with self.subTest(key=key, field=field), tempfile.TemporaryDirectory() as directory:
                learner.save_models(directory)
                args.env_args.update(defaults if env == "gymma" else {field: False})
                learner.load_models(directory)
                for enabled in (True, False):
                    args.env_args[field] = enabled
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, f"env_args.{field}"):
                            learner.load_models(directory)
                        read.assert_not_called()
                    with mock.patch.object(args, "evaluate", True):
                        with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
                            learner.load_models(directory)
                        self.assertIn(f"env_args.{field}", logs.output[0])
                    learner.save_models(directory)
                    learner.load_models(directory)

    def test_training_rejects_a_changed_lbf_action_mask(self) -> None:
        """Protect the policy support, starting-board distribution and pickup rule.

        Returns:
            None. Each conflict is reported before reading model tensors.
        """
        options = dict(
            key="lbforaging:Foraging-2s-11x11-3p-2f-coop-v3",
            lbf_action_mask="all",
            lbf_food_placement="native",
            lbf_v3_loading="native",
        )
        args, _, learner, _ = rollout("qmix", env="gymma", env_args=options)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            for key, value in (
                ("lbf_action_mask", "native"),
                ("lbf_food_placement", "exact"),
                ("lbf_v3_loading", "joint"),
            ):
                with self.subTest(key=key), mock.patch.dict(args.env_args, {key: value}):
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, f"env_args.{key}"):
                            learner.load_models(directory)
                        read.assert_not_called()

    def test_spatial_features_must_match_even_during_updet_evaluation(self) -> None:
        """Protect equal-width observations before the first tensor read.

        Returns:
            None. Explicit options equivalent to the spatial key load, but a
            different reference frame, channel order or grid format fails.
        """
        layers = ["SHELVES", "REQUESTS", "AGENTS", "GOALS", "ACCESSIBLE"]
        for key, width, count, changes in (
            (
                "lbforaging:Foraging-grid-1s-11x11-6p-3f-coop-v3",
                27,
                6,
                {"grid_observation": False},
            ),
            (
                "rware:rware-imgdict-Nd-tiny-2ag-hard-v2",
                51,
                2,
                {"image_observation_directional": True, "image_observation_layers": layers[::-1]},
            ),
        ):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                args = configured_args(
                    "updet",
                    env="gymma",
                    env_args={"key": key},
                    evaluate=True,
                    n_agents=count,
                    unit_dim=width,
                    state_shape=count * width,
                )
                scheme = {"obs": {"vshape": width, "group": "agents"}}
                mac, source, _ = make_learner(args, scheme, {"agents": count})
                source.save_models(directory)
                path = Path(directory) / "checkpoint_metadata.json"
                args.env_args = json.loads(path.read_bytes())["env_args"]
                if key.startswith("rware:"):
                    self.assertEqual(args.env_args["image_observation_layers"], layers)
                    self.assertFalse(args.env_args["image_observation_directional"])
                other, restored, _ = make_learner(args, scheme, {"agents": count})
                restored.load_models(directory)
                self.assert_state_equal(mac.agent.state_dict(), other.agent.state_dict())
                for field, value in changes.items():
                    with self.subTest(field=field), mock.patch.dict(args.env_args, {field: value}):
                        with mock.patch.object(torch, "load", wraps=torch.load) as read:
                            with self.assertRaisesRegex(ValueError, "env_args." + field):
                                restored.load_models(directory)
                            read.assert_not_called()

    def test_warehouse_coordinate_units_must_match_in_all_load_modes(self) -> None:
        """Protect RWARE v2 position features even when their width is unchanged.

        Returns:
            None. Explicit and implicit native units are equivalent. A change
            to fractions fails before loading tensors, including for recordings.
            Image observations do not expose absolute coordinates.
        """
        key = "rware:rware-tiny-2ag-hard-v2"
        for kind in ("FLATTENED", "DICT", "IMAGE", "IMAGE_DICT"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                options = dict(key=key, observation_type=kind)
                args, _, learner, _ = rollout("qmix", env="gymma", env_args=options)
                learner.save_models(directory)
                args.env_args["normalised_coordinates"] = False
                learner.load_models(directory)
                args.env_args["normalised_coordinates"] = True
                if kind in ("IMAGE", "IMAGE_DICT"):
                    learner.load_models(directory)
                    continue
                for mode in ("train", "evaluate", "save_video", "save_replay"):
                    flags = {} if mode == "train" else {mode: True}
                    with self.subTest(mode=mode), mock.patch.dict(vars(args), flags):
                        with mock.patch.object(torch, "load", wraps=torch.load) as read:
                            with self.assertRaisesRegex(
                                ValueError,
                                "env_args.normalised_coordinates",
                            ):
                                learner.load_models(directory)
                            read.assert_not_called()

    def test_training_rejects_a_changed_warehouse_message_width(self) -> None:
        """Isolate changes to communication and shelf replacement from shape checks.

        Returns:
            None. Changing either setting stops the load before any tensor is read.
        """
        options = dict(
            key="rware:rware-tiny-2ag-hard-v1",
            msg_bits=1,
            rware_request_replacement="off_goal",
        )
        args, _, learner, _ = rollout("qmix", env="gymma", env_args=options)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            for key, value in (("msg_bits", 2), ("rware_request_replacement", "original")):
                with self.subTest(key=key), mock.patch.dict(args.env_args, {key: value}):
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, f"env_args.{key}"):
                            learner.load_models(directory)
                        read.assert_not_called()

    def test_training_requires_the_same_task_even_without_replay(self) -> None:
        """Check each task setting independently on equal-width QMIX checkpoints.

        Returns:
            None. Every conflict stops the load before the first tensor read.
        """
        options = dict(key="cramped_room", reward_type="sparse", time_limit=4)
        _, _, source, _ = rollout("qmix", env="overcooked", env_args=options)
        args, _, restored, _ = rollout("qmix", env="overcooked", env_args=options.copy())
        self.assertFalse(args.save_replay_buffer)
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            for key, value in (
                ("key", "coordination_ring"),
                ("reward_type", "shaped"),
                ("time_limit", 5),
                ("random_init", True),
            ):
                with self.subTest(key=key), mock.patch.dict(args.env_args, {key: value}):
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, "env_args." + key):
                            restored.load_models(directory)
                        read.assert_not_called()
            for key, value in (("env", "gymma"), ("episode_limit", 6)):
                with self.subTest(key=key), mock.patch.object(args, key, value):
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(ValueError, key):
                            restored.load_models(directory)
                        read.assert_not_called()

    def test_cross_task_evaluation_warns_and_loads_only_compatible_models(self) -> None:
        """Allow transfer for each standalone mode with a single task warning.

        Returns:
            None. The original weights load, while invalid metadata, altered
            observation features and changed UPDeT token layouts still fail.
        """
        options = dict(key="cramped_room", reward_type="sparse", time_limit=4)
        _, mac, source, _ = rollout("qmix", env="overcooked", env_args=options)
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            path = Path(directory) / "checkpoint_metadata.json"
            original = json.loads(path.read_text(encoding="utf-8"))
            for mode in ("evaluate", "save_video", "save_replay"):
                with self.subTest(mode=mode):
                    args, other, restored, _ = rollout(
                        "qmix",
                        env="overcooked",
                        env_args=dict(key="coordination_ring", reward_type="shaped", time_limit=6),
                        **{mode: True},
                    )
                    with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
                        restored.load_models(directory)
                    self.assertEqual(len(logs.output), 1)
                    for field in ("env_args.key", "reward_type", "time_limit"):
                        self.assertIn(field, logs.output[0])
                    self.assertIn("cramped_room", logs.output[0])
                    self.assertIn("coordination_ring", logs.output[0])
                    self.assert_state_equal(mac.agent.state_dict(), other.agent.state_dict())
                    with mock.patch.dict(args.env_args, partial_observation=True):
                        with self.assertRaisesRegex(ValueError, "env_args.partial_observation"):
                            restored.load_models(directory)
                    for key, invalid in (("version", 2), ("env_args", []), ("episode_limit", True)):
                        path.write_text(json.dumps({**original, key: invalid}), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, key):
                            restored.load_models(directory)
                    missing = original["env_args"].copy()
                    del missing["key"]
                    malformed = [dict(missing, key=x) for x in (None, "", "  ", 42, False, [])]
                    for broken in [missing, *malformed]:
                        with self.subTest(options=broken):
                            path.write_text(
                                json.dumps(dict(original, env_args=broken)),
                                encoding="utf-8",
                            )
                            with mock.patch.object(torch, "load", wraps=torch.load) as read:
                                with self.assertRaisesRegex(ValueError, "env_args.key"):
                                    restored.load_models(directory)
                                read.assert_not_called()
                    path.write_text(json.dumps(original), encoding="utf-8")

            args, _, updet, _ = rollout("updet", evaluate=True)
            updet.save_models(directory)
            with mock.patch.dict(args.env_args, key="other"):
                with self.assertRaisesRegex(ValueError, "env_args.key"):
                    updet.load_models(directory)

    def test_transfers_require_names_even_when_both_task_keys_match(self) -> None:
        """Check task identifiers independently of which simulator setting changed.

        Returns:
            None. Identical absent or malformed identifiers cannot authorize a
            change of environment, reward or horizon in any standalone mode.
            Identical named scenarios still allow a change with one warning.
        """
        options = dict(key="cramped_room", reward_type="sparse", time_limit=4)
        _, _, source, _ = rollout("qmix", env="overcooked", env_args=options)
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            path = Path(directory) / "checkpoint_metadata.json"
            original = json.loads(path.read_text(encoding="utf-8"))
            for mode in ("evaluate", "save_video", "save_replay"):
                with self.subTest(mode=mode):
                    args, _, restored, _ = rollout(
                        "qmix",
                        env="overcooked",
                        env_args=options.copy(),
                        **{mode: True},
                    )
                    if mode == "evaluate":
                        args.env = "gymma"
                    elif mode == "save_video":
                        args.env_args["reward_type"] = "shaped"
                    else:
                        args.episode_limit += 1
                    path.write_text(json.dumps(original), encoding="utf-8")
                    with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
                        restored.load_models(directory)
                    self.assertEqual(len(logs.output), 1)

                    for missing in ({}, {"key": None}, {"key": "  "}, {"key": 3}):
                        with self.subTest(identifier=missing):
                            saved = original["env_args"].copy()
                            del saved["key"]
                            saved.update(missing)
                            args.env_args.pop("key", None)
                            args.env_args.update(missing)
                            path.write_text(
                                json.dumps(dict(original, env_args=saved)),
                                encoding="utf-8",
                            )
                            with mock.patch.object(torch, "load", wraps=torch.load) as read:
                                with self.assertRaisesRegex(ValueError, "env_args.key"):
                                    restored.load_models(directory)
                                read.assert_not_called()

    def test_equivalent_simulator_options_restore_without_a_warning(self) -> None:
        """Compare effective options across literal, pair and mapping representations.

        Returns:
            None. Changing only execution options or overridden backend settings
            is harmless, while changing the effective task parameter is rejected.
        """
        options = dict(key="pistonball_v6", time_limit=4, kwargs="('n_pistons', 6),")
        _, _, source, _ = rollout("qmix", env="pettingzoo", env_args=options)
        other = dict(
            options,
            kwargs={
                "n_pistons": 6,
                "continuous": False,
                "max_cycles": 300,
                "render_mode": "human",
            },
            seed=123,
            render=True,
            render_mode="rgb_array",
            given_observation_space=object(),
            image_encoder_use_cuda=False,
            image_encoder_batch_size=16,
            centralized_image_encoding=False,
        )
        args, _, restored, _ = rollout("qmix", env="pettingzoo", env_args=other)
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            logger = logging.getLogger("pymarlzooplus.utils.learning.checkpoint_metadata")
            with mock.patch.object(logger, "warning") as warn:
                restored.load_models(directory)
                with mock.patch.object(args, "evaluate", True):
                    restored.load_models(directory)
                warn.assert_not_called()
            with mock.patch.dict(args.env_args, kwargs=[["n_pistons", 5]]):
                with self.assertRaisesRegex(ValueError, "env_args.kwargs"):
                    restored.load_models(directory)

    def test_qatten_checkpoints_preserve_key_projection_layout(self) -> None:
        """Load both supported Qatten key layouts and reject a switch between them.

        Returns:
            None. Matching models restore identical mixer weights. A different
            key width fails metadata validation before reading the parameters.
        """
        for mode, other in (("state", "selected_q"), ("selected_q", "state")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                options = dict(mixer="qplex_qatten", attention_key_mode=mode)
                _, _, source, _ = rollout("qplex", **options)
                source.save_models(directory)
                metadata = Path(directory) / "checkpoint_metadata.json"
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                self.assertEqual(saved["attention_key_mode"], mode)
                self.assertNotIn("include_q_values_in_attention_keys", saved)
                _, _, restored, _ = rollout("qplex", **options)
                restored.load_models(directory)
                self.assert_state_equal(source.mixer.state_dict(), restored.mixer.state_dict())

                options["attention_key_mode"] = other
                _, _, incompatible, _ = rollout("qplex", **options)
                with self.assertRaisesRegex(ValueError, "attention_key_mode"):
                    incompatible.load_models(directory)

    def test_fixed_critic_inputs_reject_obsolete_observation_flags(self) -> None:
        """Require the current metadata schema even for fixed observation layouts.

        Returns:
            None. Matching models restore exactly. An obsolete Boolean field,
            malformed metadata and changes to the observation layout all fail.
        """
        qmix = dict(learner="q_learner", agent_output_type="q", action_selector="epsilon_greedy")
        for name, options in (
            ("commformer", {"ppo_epochs": 5}),
            ("magic", {}),
            ("ia2c", {}),
            ("ia2c_ns", {}),
            ("ippo", {}),
            ("ippo_ns", {}),
            ("mappo", {"critic_type": "ac_critic"}),
            ("eoi", qmix),
            ("updet", {}),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                args, mac, source, _ = rollout(name, **options)
                _, other_mac, restored, _ = rollout(name, **options)
                source.save_models(directory)
                path = Path(directory) / "checkpoint_metadata.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertNotIn("obs_individual_obs", data)
                self.assertEqual("critic_type" in data, args.learner != "q_learner")
                restored.load_models(directory)
                self.assert_state_equal(mac.agent.state_dict(), other_mac.agent.state_dict())
                if "critic_type" in data:
                    self.assert_state_equal(
                        source.critic.state_dict(),
                        restored.critic.state_dict(),
                    )
                for key, invalid in (
                    ("obs_individual_obs", True),
                    ("obs_individual_obs", False),
                    ("obs_individual_obs", 1),
                    ("obs_agent_id", not data["obs_agent_id"]),
                    ("critic_type", "cv_critic"),
                ):
                    path.write_text(json.dumps({**data, key: invalid}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, key):
                        restored.load_models(directory)

    def test_swapping_to_a_centralized_critic_requires_its_observation_setting(self) -> None:
        """Check model inputs when the selected critic differs from the IPPO default.

        Returns:
            None. A missing or changed observation setting blocks all tensor reads.
        """
        _, _, learner, _ = rollout("ippo", critic_type="cv_critic", obs_individual_obs=True)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            path = Path(directory) / "checkpoint_metadata.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(data.pop("obs_individual_obs"), True)
            with mock.patch.object(torch, "load", wraps=torch.load) as read:
                for content in (data, dict(data, obs_individual_obs=False)):
                    path.write_text(json.dumps(content), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "obs_individual_obs"):
                        learner.load_models(directory)
                read.assert_not_called()

    def test_checkpoint_rejects_critic_and_normalization_changes(self) -> None:
        """Catch changes to critic inputs, target units or the normalization schedule.

        Returns:
            None. Loading stops before weights or running statistics can be applied.
        """
        for name, key, saved, current in (
            ("mappo", "obs_individual_obs", False, True),
            ("mappo_ns", "obs_individual_obs", True, False),
            ("mat_dec", "obs_individual_obs", False, True),
            ("coma", "obs_individual_obs", False, True),
            ("mappo_ns", "standardise_rewards", True, False),
            ("qmix", "standardise_returns", True, False),
            ("mat_dec", "value_normalization", "popart", "none"),
            ("happo", "value_normalization", "valuenorm", "valuenorm_per_minibatch"),
            ("happo", "use_feature_normalization_critic", True, False),
        ):
            with self.subTest(name=name, key=key), tempfile.TemporaryDirectory() as directory:
                _, _, source, _ = rollout(name, **{key: saved})
                _, _, restored, _ = rollout(name, **{key: current})
                source.save_models(directory)
                with mock.patch.object(torch, "load", wraps=torch.load) as read:
                    with self.assertRaisesRegex(ValueError, key):
                        restored.load_models(directory)
                    read.assert_not_called()

    def test_frozen_encoder_identity_matters_even_at_equal_feature_width(self) -> None:
        """Check frozen feature provenance independently of device and rendering.

        Returns:
            None. Identical vector shapes from different encoders cannot be interchanged.
        """
        options = dict(trainable_cnn=False, image_encoder="ResNet18", image_encoder_use_cuda=True)
        _, _, source, _ = rollout("qmix", env_args=options)
        other = dict(options, image_encoder_use_cuda=False, render_mode="rgb_array")
        _, _, restored, _ = rollout("qmix", env_args=other)
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            restored.load_models(directory)
            _, _, different, _ = rollout("qmix", env_args=dict(other, image_encoder="CLIP"))
            with self.assertRaisesRegex(ValueError, "env_args.image_encoder"):
                different.load_models(directory)

    def test_invalid_checkpoint_metadata_is_rejected(self) -> None:
        """Require complete metadata in the supported format.

        Returns:
            None. Missing fields, wrong JSON types and invalid versions are rejected.
        """
        _, _, learner, _ = rollout("qmix")
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            path = Path(directory) / "checkpoint_metadata.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 3)
            for content, problem in (
                ("{", "Invalid checkpoint"),
                ("[]", "JSON object"),
                ("{}", "version"),
                (json.dumps(dict(data, version=1)), "version"),
                (json.dumps(dict(data, version=2)), "version"),
                (json.dumps(dict(data, version=4)), "version"),
                (json.dumps(dict(data, version=True)), "version"),
                (json.dumps(dict(data, obs_agent_id=1)), "obs_agent_id"),
                (json.dumps(dict(data, obs_individual_obs=False)), "obs_individual_obs"),
                (json.dumps({"version": 3}), "obs_last_action"),
            ):
                with self.subTest(problem=problem):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, problem):
                        learner.load_models(directory)

    def test_missing_metadata_stops_loading_even_with_matching_sacred_config(self) -> None:
        """Reject a checkpoint missing its own metadata before reading tensors.

        Returns:
            None. A missing, matching or unreadable Sacred configuration has no
            effect on the required file in the selected step directory.
        """
        args, _, source, _ = rollout("qmix")
        _, _, restored, _ = rollout("qmix")
        with tempfile.TemporaryDirectory() as directory:
            step = Path(directory) / "models" / "0002"
            step.mkdir(parents=True)
            source.save_models(str(step))
            metadata = step / "checkpoint_metadata.json"
            metadata.unlink()
            for config in (None, json.dumps(vars(args)), "{"):
                with self.subTest(config_present=config is not None):
                    if config is not None:
                        (Path(directory) / "config.json").write_text(config, encoding="utf-8")
                    with mock.patch.object(torch, "load", wraps=torch.load) as read:
                        with self.assertRaisesRegex(FileNotFoundError, "checkpoint_metadata.json"):
                            restored.load_models(str(step))
                        read.assert_not_called()
                    self.assertFalse(metadata.exists())

    def test_transformer_checkpoints_restore_models_and_training_state(self) -> None:
        """MAT and CommFormer implement the save/load interface used by run.py.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("mat_dec", "commformer"):
            with self.subTest(algorithm=name):
                _, mac, learner, _ = rollout(name, value_normalization="popart")
                self.populate_optimizer(learner.optimizer)
                if name == "commformer":
                    self.populate_optimizer(learner.edge_optimizer)
                learner.value_normalizer(torch.tensor([[2.0], [8.0]]))
                expected_model = copy.deepcopy(mac.agent.state_dict())
                expected_optimizer = copy.deepcopy(learner.optimizer.state_dict())
                _, restored_mac, restored, _ = rollout(name, value_normalization="popart")
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    restored.load_models(directory)
                self.assert_state_equal(restored_mac.agent.state_dict(), expected_model)
                self.assert_state_equal(restored.optimizer.state_dict(), expected_optimizer)
                self.assert_state_equal(
                    restored.value_normalizer.state_dict(), learner.value_normalizer.state_dict()
                )
                if name == "commformer":
                    self.assert_state_equal(
                        restored.edge_optimizer.state_dict(), learner.edge_optimizer.state_dict()
                    )

    def test_maddpg_restores_critic_and_critic_optimizer(self) -> None:
        """Resuming MADDPG must not combine the saved policy with a newly randomized critic.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("maddpg", "maddpg_ns"):
            with self.subTest(algorithm=name):
                args = config(name)
                scheme, groups, _, _ = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                self.populate_optimizer(learner.critic_optimiser)
                _, restored, _ = make_learner(args, scheme, groups)
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    restored.load_models(directory)
                self.assert_state_equal(restored.critic.state_dict(), learner.critic.state_dict())
                self.assert_state_equal(
                    restored.target_critic.state_dict(), learner.target_critic.state_dict()
                )
                self.assert_state_equal(
                    restored.critic_optimiser.state_dict(), learner.critic_optimiser.state_dict()
                )

    def test_mixers_require_the_saved_target_network(self) -> None:
        """Restore the delayed mixer exactly and reject a missing target checkpoint.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("qmix", "ices", "maser", "qtran"):
            with self.subTest(algorithm=name):
                args = config(name)
                scheme, groups, _, _ = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                with torch.no_grad():
                    for parameter in learner.mixer.parameters():
                        parameter.add_(0.25)
                _, restored, _ = make_learner(args, scheme, groups)
                with tempfile.TemporaryDirectory() as directory:
                    learner.save_models(directory)
                    restored.load_models(directory)
                    self.assert_state_equal(
                        restored.target_mixer.state_dict(), learner.target_mixer.state_dict()
                    )
                    (Path(directory) / "targets.th").unlink()
                    with self.assertRaisesRegex(FileNotFoundError, "targets.th"):
                        restored.load_models(directory)

    def test_auxiliary_checkpoint_components_are_required(self) -> None:
        """Reject incomplete vector checkpoints for ICES and CDS.

        Returns:
            None: Each error identifies the missing component.
        """
        for name, filename in (
            ("ices", "intrinsic.th"),
            ("cds", "cds_predictor_optimizers.th"),
            ("cds", "cds_targets.th"),
        ):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                _, _, learner, _ = rollout(name)
                learner.save_models(directory)
                (Path(directory) / filename).unlink()
                with self.assertRaisesRegex(FileNotFoundError, filename):
                    learner.load_models(directory)

    def test_target_schedule_and_networks_must_match(self) -> None:
        """Reject partial target state even when the checkpoint file exists.

        Returns:
            None: Missing counters and networks both fail before a target refresh.
        """
        _, _, learner, _ = rollout("qmix")
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            path = Path(directory) / "targets.th"
            saved = torch.load(path, map_location="cpu")
            for section, key in (("counters", "training_steps"), ("targets", "mixer")):
                with self.subTest(section=section):
                    incomplete = copy.deepcopy(saved)
                    del incomplete[section][key]
                    torch.save(incomplete, path)
                    with self.assertRaisesRegex(ValueError, key):
                        learner.load_models(directory)

    def test_target_counter_units_survive_resume(self) -> None:
        """Restore the last hard copy without reinterpreting one unit as the other.

        Returns:
            None. A saved target stays fixed until its own interval expires.
            A checkpoint from the other clock fails with the matching unit.
        """
        for name in ("qmix", "maa2c_ns", "coma"):
            for unit in ("episodes", "learner_updates"):
                with self.subTest(name=name, unit=unit), tempfile.TemporaryDirectory() as root:
                    options = dict(target_update_unit=unit, target_update_interval_or_tau=2)
                    _, _, learner, batch = rollout(name, **options)
                    learner.train(batch, 10, 0)
                    learner.train(batch, 20, 6)
                    learner.save_models(root)
                    _, _, restored, _ = rollout(name, **options)
                    restored.load_models(root)
                    with mock.patch.object(
                        restored, "_update_targets_hard", wraps=restored._update_targets_hard
                    ) as copy_targets:
                        restored.train(batch, 30, 7)
                        copy_targets.assert_not_called()
                        restored.train(batch, 40, 8)
                        copy_targets.assert_called_once_with()

                    options["target_update_unit"] = (
                        "episodes" if unit == "learner_updates" else "learner_updates"
                    )
                    _, _, incompatible, _ = rollout(name, **options)
                    with self.assertRaisesRegex(ValueError, "target_update_unit=" + unit):
                        incompatible.load_models(root)

    def test_soft_update_resume_ignores_hard_clock(self) -> None:
        """Switch from hard copies to soft interpolation without losing the target.

        Returns:
            None. Both saved clocks restore the actual delayed network. Each next
            optimizer step mixes that network with the newly trained parameters.
        """
        for unit in ("episodes", "learner_updates"):
            with self.subTest(unit=unit), tempfile.TemporaryDirectory() as root:
                _, _, source, batch = rollout(
                    "qmix",
                    target_update_unit=unit,
                    target_update_interval_or_tau=2,
                )
                for step in (1, 2, 3):
                    source.train(batch, 10 * step, step)
                source.save_models(root)
                _, _, resumed, _ = rollout("qmix", target_update_interval_or_tau=0.25)
                resumed.load_models(root)
                resumed.train(batch, 40, 4)
                self.assertEqual(resumed.training_steps, 4)
                for old, live, target in zip(
                    source.target_mac.parameters(),
                    resumed.mac.parameters(),
                    resumed.target_mac.parameters(),
                ):
                    torch.testing.assert_close(target, 0.75 * old + 0.25 * live)

    def test_maven_loads_the_saved_target_agent(self) -> None:
        """MAVEN restores its target agent through the agent module, not a nonexistent controller API.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config("maven")
        scheme, groups, _, _ = make_data(args)
        _, learner, _ = make_learner(args, scheme, groups)
        with torch.no_grad():
            for parameter in learner.target_mac.parameters():
                parameter.add_(0.25)
        _, restored, _ = make_learner(args, scheme, groups)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored.load_models(directory)
        self.assert_state_equal(
            restored.target_mac.agent.state_dict(), learner.target_mac.agent.state_dict()
        )

    def test_happo_restores_each_agents_value_normalization(self) -> None:
        """A restored normalized critic must retain the scale used to interpret its predictions.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, _, learner, _ = rollout("happo")
        for index, unit in enumerate(learner.learners):
            unit.value_normalizer(torch.tensor([[2.0 + index], [8.0 + index]]))
        _, _, restored, _ = rollout("happo")
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored.load_models(directory)
        for old, new in zip(learner.learners, restored.learners):
            self.assert_state_equal(
                new.value_normalizer.state_dict(), old.value_normalizer.state_dict()
            )

    def test_emc_restores_its_curiosity_models(self) -> None:
        """EMC checkpoints retain the auxiliary predictor and its optimizer alongside the main policy.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config("emc")
        scheme, groups, _, _ = make_data(args)
        _, learner, _ = make_learner(args, scheme, groups)
        self.populate_optimizer(learner.vdn_learner.predict_optimiser)
        _, restored, _ = make_learner(args, scheme, groups)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored.load_models(directory)
        self.assert_state_equal(
            restored.vdn_learner.predict_mac.agent.state_dict(),
            learner.vdn_learner.predict_mac.agent.state_dict(),
        )
        self.assert_state_equal(
            restored.vdn_learner.predict_optimiser.state_dict(),
            learner.vdn_learner.predict_optimiser.state_dict(),
        )


if __name__ == "__main__":
    unittest.main()
