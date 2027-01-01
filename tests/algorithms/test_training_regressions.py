from __future__ import annotations

import ast
import copy
import logging
import os
import tempfile
import unittest
import weakref
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Tuple
from unittest import mock

import numpy as np
import torch

from tests.algorithms.test_algorithm_configs import configured_args
from tests.components.test_prioritized_replay import ROOT, buffers, config, make_data, make_learner


def rollout(name: str, count: int = 2, **overrides: Any) -> Tuple[Any, Any, Any, Any]:
    """Construct real components and a small rollout with the extra on-policy statistics.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        count (int): Number of entries or samples requested by the operation. Defaults to
            ``2``.
        overrides (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.

    Returns:
        Tuple[Any, Any, Any, Any]: Tuple containing ``args``, ``mac``, ``learner``,
            ``batch`` in that order.
    """
    options = dict(ppo_epochs=1, transformer_embed_dim=8, hidden_dim=8)
    options.update(overrides)
    args = configured_args(name, **options)
    scheme, groups, data, _ = make_data(args, count=count)
    mac, learner, _ = make_learner(args, scheme, groups)
    scheme = {key: value for key, value in scheme.items() if key != "filled"}
    scheme.update(
        values={"vshape": (1,), "group": "agents"},
        log_probs={"vshape": (1,), "group": "agents"},
    )
    if name == "happo":
        for key in ("hidden_states", "hidden_states_critic"):
            scheme[key] = {"vshape": (args.hidden_dim,), "group": "agents"}
    batch = buffers.EpisodeBatch(scheme, groups, count, data.max_seq_length)
    for key in data.scheme:
        batch[key].copy_(data[key])
    batch["terminated"].zero_()
    batch["terminated"][:, -2] = 1
    batch["filled"].fill_(1)
    return args, mac, learner, batch


class TestTrainingTime(unittest.TestCase):
    """Exercise the full training entry point with a deterministic clock and fake components."""

    def setUp(self) -> None:
        """Load production orchestration without importing optional environment backends.

        Returns:
            None: Creates isolated components whose operations consume known durations.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.args = configured_args(
            "qmix",
            t_max=2,
            batch_size=1,
            batch_size_run=1,
            training_updates_per_collection=1,
            test_interval=1,
            test_nepisode=1,
            log_interval=1,
            save_model=True,
            save_model_interval=1,
            results_path=directory.name,
        )
        self.args.env_args["seed"] = 19
        self.elapsed = 0.0
        self.logger = mock.Mock()
        self.batch = mock.MagicMock(device="cpu")
        self.batch.__getitem__.return_value = self.batch
        self.batch.max_t_filled.return_value = 2
        buffer = mock.Mock(scheme={})
        buffer.can_sample.return_value = True
        buffer.sample.return_value = self.batch
        self.buffer_factory = mock.Mock(return_value=buffer)
        self.runner = mock.Mock(t_env=0, batch_size=1)
        self.runner.get_env_info.return_value = {
            "n_agents": 2,
            "n_actions": 3,
            "state_shape": 6,
            "obs_shape": 3,
            "episode_limit": 1,
        }
        self.runner.setup.side_effect = lambda **kwargs: self.advance_clock(1000.0)
        self.runner.run.side_effect = self.collect_episode
        self.evaluation_runner = mock.Mock(batch_size=1)
        self.evaluation_runner.run.side_effect = self.collect_episode
        self.runner.close_env.side_effect = lambda: self.advance_clock(10000.0)
        self.learner = mock.Mock()
        self.learner.train.side_effect = lambda *args, **kwargs: self.advance_clock(3.0)
        self.learner.save_models.side_effect = lambda path: self.advance_clock(7.0)
        self.clock = mock.Mock()
        # A fixed wall clock ensures the metric actually uses the monotonic counter.
        self.clock.time.return_value = 1000000.0
        self.clock.perf_counter.side_effect = lambda: self.elapsed
        self.evaluate = mock.Mock()
        from pymarlzooplus.utils.learning.exploration_utils import make_explorer_hooks
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme
        from pymarlzooplus.utils.runtime.config_utils import (
            ON_POLICY_LEARNERS,
            validate_run_settings,
        )
        from pymarlzooplus.utils.torch_utils import to_cuda

        namespace = {
            "to_cuda": to_cuda,
            "build_episode_scheme": build_episode_scheme,
            "make_explorer_hooks": make_explorer_hooks,
            # Synthetic components mix presets. Exercise the same run-mode
            # checks as the launcher without requiring a real learner pairing.
            "validate_algorithm_config": validate_run_settings,
            "ON_POLICY_LEARNERS": ON_POLICY_LEARNERS,
            "validate_replay_config": mock.Mock(),
            "r_REGISTRY": {self.args.runner: mock.Mock(side_effect=self.create_runner)},
            "mac_REGISTRY": {self.args.mac: mock.Mock(return_value=mock.Mock())},
            "le_REGISTRY": {self.args.learner: mock.Mock(return_value=self.learner)},
            "EpisodeBatch": buffers.EpisodeBatch,
            "buffer_REGISTRY": {False: self.buffer_factory},
            "OneHot": mock.Mock(),
            "th": torch,
            "time": self.clock,
            "time_str": mock.Mock(return_value="formatted time"),
            "time_left": mock.Mock(return_value="estimated time"),
            "os": os,
            "evaluate_sequential": self.evaluate,
        }
        path = ROOT / "pymarlzooplus/run.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_sequential"
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        self.run_sequential = namespace["run_sequential"]
        self.runner_factory = namespace["r_REGISTRY"][self.args.runner]
        namespace["le_REGISTRY"]["ppo_learner"] = mock.Mock(return_value=self.learner)

    def create_runner(self, args: SimpleNamespace, logger: mock.Mock) -> mock.Mock:
        """Return separate runners for the original and copied configurations.

        Args:
            args: Configuration passed to the production runner registry.
            logger: Experiment logger shared by the two runners.

        Returns:
            The training fixture for the original configuration and the
            evaluation fixture for its independently seeded copy.
        """
        self.assertIs(logger, self.logger)
        return self.runner if args is self.args else self.evaluation_runner

    def advance_clock(self, seconds: float) -> None:
        """Advance simulated elapsed time without slowing down the regression suite.

        Args:
            seconds (float): Duration of the operation being simulated.

        Returns:
            None: Updates the monotonic counter read by production code.
        """
        self.elapsed += seconds

    def collect_episode(self, test_mode: bool) -> Tuple[Any, float]:
        """Simulate collection or evaluation, advancing training steps only for collection.

        Args:
            test_mode (bool): Whether the runner is collecting an evaluation episode.

        Returns:
            Tuple[Any, float]: Replay-compatible episode fixture and an unused episode return.
        """
        self.advance_clock(5.0 if test_mode else 2.0)
        if not test_mode:
            self.runner.t_env += 1
        return self.batch, 0.0

    def test_evaluation_and_replay_require_a_model(self) -> None:
        """Reject both requests before collection, even when saving is enabled."""
        for evaluate in (True, False):
            self.args.evaluate = evaluate
            self.args.save_replay = not evaluate
            with self.assertRaisesRegex(ValueError, "checkpoint_path"):
                self.run_sequential(self.args, self.logger)
        self.runner.run.assert_not_called()
        self.learner.train.assert_not_called()
        self.learner.save_models.assert_not_called()

    def test_recording_options_are_validated_before_rollout(self) -> None:
        """Reject missing policies, invalid frame rates and unsavable training replay.

        Returns:
            None. No environments or large buffers are allocated on configuration failure.
        """
        self.args.save_video = True
        with self.assertRaisesRegex(ValueError, "checkpoint_path"):
            self.run_sequential(self.args, self.logger)
        self.args.checkpoint_path = self.args.results_path
        for fps in (0, -1, 0.5, True, "30"):
            self.args.video_fps = fps
            with self.assertRaisesRegex(ValueError, "video_fps"):
                self.run_sequential(self.args, self.logger)
        self.args.save_video = False
        self.args.checkpoint_path = ""
        self.args.save_model = False
        self.args.save_replay_buffer = True
        with self.assertRaisesRegex(ValueError, "save_model"):
            self.run_sequential(self.args, self.logger)
        self.runner_factory.assert_not_called()
        self.buffer_factory.assert_not_called()

    def test_resume_requires_episode_count_and_requested_replay(self) -> None:
        """Reject an incomplete checkpoint before resuming training.

        Returns:
            None: No new rollout or training step occurs without the requested state.
        """
        self.args.checkpoint_path = str(Path(self.args.results_path) / "checkpoints")
        step = Path(self.args.checkpoint_path) / "1"
        step.mkdir(parents=True)
        self.args.save_model = False
        with self.assertRaisesRegex(FileNotFoundError, "episodes.txt"):
            self.run_sequential(self.args, self.logger)
        (step / "episodes.txt").write_text("-1", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "episodes.txt"):
            self.run_sequential(self.args, self.logger)
        self.runner_factory.assert_not_called()
        (step / "episodes.txt").write_text("1", encoding="ascii")
        self.args.save_replay_buffer = True
        with self.assertRaisesRegex(FileNotFoundError, "replay_buffer.npz"):
            self.run_sequential(self.args, self.logger)
        self.runner.run.assert_not_called()
        self.learner.train.assert_not_called()

    def test_bad_evaluation_checkpoint_paths_fail_before_rollout(self) -> None:
        """Reject invalid requests before starting any environment or allocating replay."""
        directory = Path(self.args.results_path) / "checkpoints"
        self.args.checkpoint_path = str(directory)
        self.args.evaluate = True
        with self.assertRaisesRegex(ValueError, "checkpoint_path"):
            self.run_sequential(self.args, self.logger)
        directory.mkdir()
        self.args.evaluate = False
        self.args.save_replay = True
        with self.assertRaisesRegex(ValueError, "numeric timestep"):
            self.run_sequential(self.args, self.logger)
        self.runner_factory.assert_not_called()
        self.buffer_factory.assert_not_called()
        self.runner.run.assert_not_called()
        self.learner.train.assert_not_called()
        self.learner.save_models.assert_not_called()

    def test_zero_budget_never_starts_an_episode(self) -> None:
        """A zero budget has no transitions to train on or save."""
        self.args.t_max = 0
        self.run_sequential(self.args, self.logger)
        self.runner.run.assert_not_called()
        self.learner.train.assert_not_called()

    def test_exact_budget_saves_final_step_between_intervals(self) -> None:
        """Finish on the last allowed transition even with a long save interval."""
        self.args.save_model_interval = 100
        self.run_sequential(self.args, self.logger)
        self.assertEqual(self.runner.t_env, 2)
        self.assertEqual(Path(self.learner.save_models.call_args.args[0]).name, "2")


    def test_save_preserves_published_step(self) -> None:
        """Refuse to replace an existing checkpoint for the same training step.

        Returns:
            None. The original weights remain intact and the writer is never called.
        """
        step = Path(self.args.results_path) / "models" / "1"
        step.mkdir(parents=True)
        (step / "agent.th").write_bytes(b"saved model")
        with self.assertRaises(FileExistsError):
            self.run_sequential(self.args, self.logger)
        self.learner.save_models.assert_not_called()
        self.assertEqual((step / "agent.th").read_bytes(), b"saved model")

    def test_interrupted_save_keeps_last_complete_checkpoint(self) -> None:
        """Interrupt the second checkpoint after the learner starts writing.

        Returns:
            None. Only the complete first step remains eligible for automatic resume.
        """
        models = Path(self.args.results_path) / "models"

        def partial_save(path: str) -> None:
            """Simulate an interruption with one model component on disk.

            Args:
                path: Directory assigned by the training loop to this save.

            Raises:
                KeyboardInterrupt: After writing the second step's partial weights.
            """
            step = Path(path)
            (step / "agent.th").write_bytes(b"weights")
            self.assertFalse((models / step.name).exists())
            if self.runner.t_env == 2:
                raise KeyboardInterrupt

        self.learner.save_models.side_effect = partial_save
        with self.assertRaises(KeyboardInterrupt):
            self.run_sequential(self.args, self.logger)
        self.assertEqual(list(models.iterdir()), [models / "1"])
        self.assertEqual((models / "1" / "episodes.txt").read_text(), "1")
        self.assertEqual((models / "1" / "agent.th").read_bytes(), b"weights")
        self.args.checkpoint_path = str(models)
        self.args.save_model = False
        self.run_sequential(self.args, self.logger)
        self.learner.load_models.assert_called_once_with(str(models / "1"))

    def test_replay_metrics_close_before_each_collection_summary(self) -> None:
        """Group real logger reports across replay draws at the same environment step.

        Returns:
            None. A skipped collection contributes nothing, and each later
            collection starts numbering at one and closes before its summary.
        """
        from pymarlzooplus.utils.logger_utils import Logger

        self.args.training_updates_per_collection = 3
        self.args.learner_log_interval = 0
        self.args.t_max = 3
        self.args.save_model = False
        self.buffer_factory.return_value.can_sample.side_effect = [False] * 3 + [True] * 6
        self.logger = Logger(logging.Logger("replay"))
        losses = iter((1, 3, 8, 2, 4, 6))
        summaries = []

        def train(sample: buffers.EpisodeBatch, step: int, episode: int) -> None:
            """Record a known loss on the real update path.

            Args:
                sample: Synthetic replay draw.
                step: Environment step after collection.
                episode: Completed episodes before collection.

            Returns:
                None. Uniform replay does not consume priorities.
            """
            self.logger.log_stat("loss", next(losses), step)

        self.learner.train.side_effect = train
        with mock.patch.object(
            self.logger,
            "print_recent_stats",
            side_effect=lambda: summaries.append(list(self.logger.stats.get("loss", []))),
        ):
            self.run_sequential(self.args, self.logger)
        self.assertEqual(summaries, [[], [(2, 4.0)], [(2, 4.0), (3, 4.0)]])
        self.assertEqual(self.logger.stats["loss_update_1"], [(2, 1.0), (3, 2.0)])
        self.assertEqual(self.logger.stats["loss_update_3"], [(2, 8.0), (3, 6.0)])
        self.assertEqual(self.learner.train.call_count, 6)

    def test_ices_world_reports_are_grouped_with_one_policy_draw(self) -> None:
        """Check the explorer hook within the same scope as a single policy update.

        Returns:
            None. Alternating reports have independent counts for each branch.
        """
        from pymarlzooplus.utils.logger_utils import Logger

        self.args.name = "ices"
        self.args.has_explorer = True
        self.args.explorer = "ices"
        self.args.learner_log_interval = 0
        self.args.t_max = 1
        self.args.save_model = False
        self.logger = Logger(logging.Logger("world"))
        explorer = mock.Mock()
        self.run_sequential.__globals__["explorer_REGISTRY"] = {
            "ices": mock.Mock(return_value=explorer),
        }

        def fit_world(buffer: buffers.ReplayBuffer, step: int) -> None:
            """Emit the sequence of three alternating world-model fits.

            Args:
                buffer: Shared replay fixture.
                step: Environment step used by the policy.

            Returns:
                None. Each fit reports its own branch's loss.
            """
            self.logger.log_stat("pred_loss_global", 1.0, step)
            self.logger.log_stat("pred_loss_local", 2.0, step)
            self.logger.log_stat("pred_loss_global", 9.0, step)

        explorer.train.side_effect = fit_world
        with mock.patch.object(self.logger, "print_recent_stats"):
            self.run_sequential(self.args, self.logger)
        stats = self.logger.stats
        self.assertEqual(stats["pred_loss_global"], [(1, 5.0)])
        self.assertEqual(stats["pred_loss_global_update_1"], [(1, 1.0)])
        self.assertEqual(stats["pred_loss_global_update_2"], [(1, 9.0)])
        self.assertEqual(stats["pred_loss_local"], [(1, 2.0)])
        self.assertNotIn("pred_loss_local_update_1", stats)

    def test_ices_releases_policy_sample_before_world_model_replay(self) -> None:
        """Check that the policy's trimmed image view expires before ICES samples again.

        Returns:
            None. A real replay buffer supplies both draws in one training iteration.
        """
        self.args.t_max = 1
        self.args.save_model = False
        self.args.has_explorer = True
        self.args.explorer = "ices"
        scheme = {"obs": {"vshape": (3, 8, 8), "dtype": torch.uint8}}
        self.batch = buffers.EpisodeBatch(scheme, {}, 1, 3)
        self.batch["filled"][:, :2].fill_(1)
        replay = buffers.ReplayBuffer(scheme, {}, 2, 3)
        # With two episodes and a draw of one, replay gathers a separate image
        # tensor instead of returning a view into the entire occupied ring.
        replay.insert_episode_batch(self.batch)
        self.buffer_factory.return_value = replay
        policy_views = []

        def learn(sample: buffers.EpisodeBatch, t_env: int, episode: int) -> None:
            """Observe the policy input without retaining it in mock call history.

            Args:
                sample: Replay draw truncated to the two filled observations.
                t_env: Interaction count at the update.
                episode: Episode count before collection.

            Returns:
                None. Uniform replay needs no priorities.
            """
            self.assertEqual(sample.max_seq_length, 2)
            policy_views.append(weakref.ref(sample["obs"]))

        def train_world(buffer: buffers.ReplayBuffer, t_env: int) -> None:
            """Check the lifetime at the start of the independent world-model draw.

            Args:
                buffer: Shared episode replay.
                t_env: Interaction count at the update.

            Returns:
                None. The second sample is immediately discarded.
            """
            self.assertEqual(len(policy_views), 1)
            self.assertIsNone(policy_views[0]())
            buffer.sample(self.args.batch_size)

        self.learner.train = learn
        explorer = mock.Mock()
        explorer.train.side_effect = train_world
        self.run_sequential.__globals__["explorer_REGISTRY"] = {
            "ices": mock.Mock(return_value=explorer),
        }
        self.run_sequential(self.args, self.logger)
        explorer.train.assert_called_once_with(replay, 1)

    def test_duration_includes_training_evaluation_and_saving_only(self) -> None:
        """Record two loop iterations while excluding setup and environment cleanup.

        Returns:
            None: Verifies the final scalar and step passed to the shared logging backend.
        """
        self.run_sequential(self.args, self.logger)
        # Each iteration spends 2 s collecting, 3 s learning, 5 s testing, and 7 s saving.
        self.logger.log_stat.assert_any_call("training_time_seconds", 34.0, 2)
        self.assertEqual(
            sum(
                call.args[0] == "training_time_seconds"
                for call in self.logger.log_stat.call_args_list
            ),
            1,
        )
        self.assertEqual(self.learner.train.call_count, 2)
        self.assertEqual(self.learner.save_models.call_count, 2)
        self.assertEqual(self.elapsed, 11034.0)
        self.runner.close_env.assert_called_once_with()

    def test_evaluation_runner_lifetime_and_training_clock(self) -> None:
        """Check independent environments, live policy reuse and evaluation timestamps.

        Returns:
            None. Two evaluations reuse a single runner. Both runners close and
            only training collections advance the environment step counter.
        """
        self.args.test_nepisode = 2
        steps = []

        def observe(test_mode: bool) -> None:
            """Record the training step supplied to this test episode.

            Args:
                test_mode: Whether evaluation action selection is active.

            Returns:
                None. This test double returns no rollout data.
            """
            self.assertTrue(test_mode)
            steps.append(self.evaluation_runner.t_env)

        self.evaluation_runner.run.side_effect = observe
        self.run_sequential(self.args, self.logger)
        self.assertEqual(self.runner_factory.call_count, 2)
        evaluation = self.runner_factory.call_args.kwargs["args"]
        self.assertEqual(self.args.env_args["seed"], 19)
        self.assertNotEqual(evaluation.env_args["seed"], self.args.env_args["seed"])
        self.assertIsNot(evaluation.env_args, self.args.env_args)
        self.evaluation_runner.setup.assert_called_once_with(**self.runner.setup.call_args.kwargs)
        self.assertEqual(steps, [1, 1, 2, 2])
        self.assertEqual(self.runner.run.call_args_list, [mock.call(test_mode=False)] * 2)
        self.evaluation_runner.close_env.assert_called_once_with()
        self.runner.close_env.assert_called_once_with()

    def test_evaluation_failure_releases_both_runners(self) -> None:
        """Interrupt evaluation during setup or rollout.

        Returns:
            None. Both worker groups close exactly once and the interruption propagates.
        """
        for stage in ("setup", "run"):
            with self.subTest(stage=stage):
                self.runner.t_env = 0
                self.runner.close_env.reset_mock()
                self.evaluation_runner.reset_mock(side_effect=True)
                runner = self.evaluation_runner
                failing = runner.setup if stage == "setup" else runner.run
                failing.side_effect = KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    self.run_sequential(self.args, self.logger)
                self.evaluation_runner.close_env.assert_called_once_with()
                self.runner.close_env.assert_called_once_with()

    def test_resumed_run_measures_this_invocation(self) -> None:
        """Exclude checkpoint loading and record only the newly executed training loop.

        Returns:
            None: Verifies the resumed run's duration and final environment step.
        """
        self.args.checkpoint_path = str(Path(self.args.results_path) / "checkpoints")
        (Path(self.args.checkpoint_path) / "100").mkdir(parents=True)
        (Path(self.args.checkpoint_path) / "100" / "episodes.txt").write_text("17")
        self.args.t_max = 102
        self.learner.load_models.side_effect = lambda path: self.advance_clock(100.0)
        self.run_sequential(self.args, self.logger)
        self.logger.log_stat.assert_any_call("training_time_seconds", 34.0, 102)
        self.assertEqual(self.elapsed, 11134.0)
        self.assertEqual(self.learner.train.call_args_list[0].args[2], 17)
        saved = Path(self.args.results_path) / "models" / "102" / "episodes.txt"
        self.assertEqual(saved.read_text(), "19")

    def test_evaluation_only_does_not_log_training_time(self) -> None:
        """Keep checkpoint-only evaluation out of completed-training timing summaries.

        Returns:
            None: Verifies evaluation runs without starting the training timer.
        """
        self.args.checkpoint_path = str(Path(self.args.results_path) / "checkpoints")
        (Path(self.args.checkpoint_path) / "100").mkdir(parents=True)
        self.args.evaluate = True
        self.run_sequential(self.args, self.logger)
        self.evaluate.assert_called_once_with(self.args, self.runner)
        self.runner.close_env.assert_called_once_with()
        self.clock.perf_counter.assert_not_called()
        self.assertFalse(
            any(
                call.args[0] == "training_time_seconds"
                for call in self.logger.log_stat.call_args_list
            )
        )

    def test_setup_failure_closes_environment_and_preserves_error(self) -> None:
        """Release an already constructed runner when explorer initialization fails.

        Returns:
            None: Verifies the original error propagates, cleanup runs once, and
            training never starts.
        """
        error = RuntimeError("explorer setup failed")
        self.args.has_explorer = True
        self.args.explorer = "ices"
        self.run_sequential.__globals__["explorer_REGISTRY"] = {
            "ices": mock.Mock(side_effect=error)
        }
        with self.assertRaises(RuntimeError) as raised:
            self.run_sequential(self.args, self.logger)
        self.assertIs(raised.exception, error)
        self.runner.close_env.assert_called_once_with()
        self.learner.train.assert_not_called()

    def test_training_failure_and_interrupt_close_environment(self) -> None:
        """Exercise cleanup for ordinary learner errors and user interrupts.

        Returns:
            None: Verifies the same exception object escapes after one cleanup call,
            covering BaseException paths as well as ordinary exceptions.
        """
        for error in (RuntimeError("learning failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                self.runner.t_env = 0
                self.runner.close_env.reset_mock()
                self.learner.train.side_effect = error
                with self.assertRaises(type(error)) as raised:
                    self.run_sequential(self.args, self.logger)
                self.assertIs(raised.exception, error)
                self.runner.close_env.assert_called_once_with()

    def test_missing_training_checkpoint_fails_before_setup(self) -> None:
        """An invalid resume cannot be reported as a successful empty run."""
        self.args.checkpoint_path = str(Path(self.args.results_path) / "missing-checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint_path"):
            self.run_sequential(self.args, self.logger)
        self.runner_factory.assert_not_called()
        self.learner.train.assert_not_called()
        self.clock.perf_counter.assert_not_called()

    def test_ppo_waits_for_a_fresh_batch_after_each_update(self) -> None:
        """Collect two episodes per policy even when replay has extra capacity."""
        self.args.learner = "ppo_learner"
        self.args.buffer_size = 3
        self.args.batch_size = 2
        self.args.t_max = 5
        self.buffer_factory.side_effect = buffers.ReplayBuffer
        self.batch = buffers.EpisodeBatch(
            {"reward": {"vshape": (1,)}}, {}, 1, 2
        )
        self.batch.update({"reward": torch.ones(1, 2, 1)})
        self.run_sequential(self.args, self.logger)
        self.assertEqual([call.args[1] for call in self.learner.train.call_args_list], [2, 4])


class TestTrainingRegressions(unittest.TestCase):
    """Exercise real learning paths with deliberately distinct values and episode lengths."""

    @classmethod
    def setUpClass(cls) -> None:
        """Keep the small CPU updates deterministic and inexpensive.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def setUp(self) -> None:
        """Reset random state before constructing each set of networks.

        Returns:
            None: No value is returned.
        """
        torch.manual_seed(19)

    def test_predator_progress_respects_endings_and_order(self) -> None:
        """Check bounded distance shaping on a capture and a time limit.

        Returns:
            None. Switching predator identities leaves the second distance
            intact. Terminal and padded successors cannot leak into the bonus.
        """
        from pymarlzooplus.utils.environments.predator_prey import predator_prey_progress

        obs = torch.zeros(2, 4, 3, 16, dtype=torch.float64)
        # Subtracting the 0.225 radius gives gaps of 1, 0.25 and 0.6.
        # The bounded costs are 0.5, 0.2 and 0.375 respectively.
        obs[:, 0, :, 12] = torch.tensor([2.0, -1.225, 0.1], dtype=obs.dtype)
        obs[:, 1, :, 13] = torch.tensor([-0.475, 0.1, 1.5], dtype=obs.dtype)
        obs[0, 2:] = float("nan")
        obs[1, 2, :, 12:14] = torch.tensor([[0.1, 0], [1, 1], [0.495, 0.66]], dtype=obs.dtype)
        obs[1, 3] = float("nan")
        obs.requires_grad_()
        mask = torch.tensor([[1, 1, 0], [1, 1, 0]]).unsqueeze(-1)
        terminal = torch.zeros_like(mask)
        terminal[0, 1] = 1
        for gamma in (0.0, 0.9, 1.0):
            expected = obs.new_tensor(
                [[0.5 - gamma * 0.2, 0.2, 0], [0.5 - gamma * 0.2, 0.2 - gamma * 0.375, 0]],
            )
            for observations in (obs, obs.flip(2)):
                bonus = predator_prey_progress(observations, mask, terminal, gamma)
                self.assertFalse(bonus.requires_grad)
                torch.testing.assert_close(bonus, expected.unsqueeze(-1))
        with self.assertRaisesRegex(ValueError, "CooperativePredatorPrey"):
            predator_prey_progress(obs[:, :, :2], mask, terminal, 0.9)

    def test_predator_progress_changes_only_sampled_training_rewards(self) -> None:
        """Inspect the rewards entering normalization in both real Q learners.

        Returns:
            None. Each reduction preserves the relative bonus scale. Training
            changes the network and leaves the original sparse batch untouched.
        """
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        for name, mode, enabled in product(("qmix", "updet"), ("sum", "mean"), (False, True)):
            with self.subTest(name=name, mode=mode, enabled=enabled):
                args = configured_args(
                    name,
                    env="gymma",
                    n_agents=3,
                    n_actions=5,
                    unit_dim=16,
                    state_shape=48,
                    gamma=0.9,
                    mpe_predator_prey_progress=enabled,
                )
                args.env_args.update(
                    key="mpe:CooperativePredatorPrey-v0",
                    reward_scalarisation=mode,
                )
                info = {"obs_shape": 16, "state_shape": 48, "n_actions": 5}
                scheme, groups, preprocess = build_episode_scheme(args, info)
                batch = buffers.EpisodeBatch(scheme, groups, 1, 3, preprocess=preprocess)
                mac, learner, _ = make_learner(args, batch.scheme, groups)
                batch["filled"].fill_(1)
                batch["avail_actions"].fill_(1)
                batch["actions_onehot"][..., 0] = 1
                batch["obs"][0, :, :, 12] = torch.tensor(
                    [[0.1, 1.225, 2], [0.475, 1, 0.1], [0.1, 1, 0.2]],
                )
                batch["state"].copy_(batch["obs"].flatten(2))
                batch["terminated"][0, 1] = 1
                divisor = 3 if mode == "mean" else 1
                batch["reward"][0, 1] = 2 / divisor
                original = batch["reward"].clone()
                before = [p.detach().clone() for p in mac.parameters()]
                moments = learner.rew_ms
                with mock.patch.object(
                    moments,
                    "update_and_normalize",
                    wraps=moments.update_and_normalize,
                ) as update:
                    learner.train(batch, 1, 1)
                rewards = update.call_args.args[0]
                expected = torch.tensor([0.32, 2.2] if enabled else [0.0, 2.0])
                torch.testing.assert_close(rewards.flatten(), expected / divisor)
                torch.testing.assert_close(batch["reward"], original)
                self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))
                self.assertTrue(
                    any(not torch.equal(p, q) for p, q in zip(mac.parameters(), before)),
                )

    def test_commformer_preserves_agent_output_meaning(self) -> None:
        """Controller outputs must contain critic values and policy log probabilities in order.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, mac, _, batch = rollout(
            "commformer",
            ppo_epochs=5,
            communication_graph_warmup_rollouts=0,
        )
        inputs = mac._build_inputs(batch, 0).reshape(batch.batch_size, mac.n_agents, -1)
        # Disable warmup and replay the same sparse graph draw to isolate
        # the controller's output order and reshaping.
        rng = torch.get_rng_state()
        expected_log, expected_value, expected_entropy = mac.agent.evaluate_actions(
            batch, 0, inputs, batch["actions"][:, 0], batch["avail_actions"][:, 0], steps=10
        )
        torch.set_rng_state(rng)
        value, log_prob, entropy = mac.evaluate_actions(batch, 0, steps=10)
        torch.testing.assert_close(value, expected_value.reshape(-1, 1))
        torch.testing.assert_close(log_prob, expected_log.reshape(-1, 1))
        torch.testing.assert_close(entropy, expected_entropy.mean())

    def test_commformer_explicit_bilevel_flag_controls_edge_updates(self) -> None:
        """Keep edge scores fixed when bilevel updates are disabled, while training the policy.

        Returns:
            None: Assertions compare the two optimizer groups before and after five updates.
        """
        for enabled in (False, True):
            with self.subTest(use_bilevel=enabled):
                torch.manual_seed(19)
                _, _, learner, batch = rollout(
                    "commformer",
                    ppo_epochs=5,
                    use_bilevel=enabled,
                    communication_graph_warmup_rollouts=0,
                )
                edges_before = [parameter.detach().clone() for parameter in learner.edge_params]
                model_before = [
                    parameter.detach().clone() for parameter in learner.actor_critic_params
                ]
                learner.train(batch, t_env=10, episode_num=0)
                self.assertEqual(
                    any(
                        not torch.equal(old, new)
                        for old, new in zip(edges_before, learner.edge_params)
                    ),
                    enabled,
                )
                self.assertTrue(
                    any(
                        not torch.equal(old, new)
                        for old, new in zip(model_before, learner.actor_critic_params)
                    )
                )

    def test_transformer_value_queries_use_the_critic_batch_contract(self) -> None:
        """Value-only queries support a full episode or one timestep and return only values.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("mat_dec", "commformer"):
            for step in (None, 0):
                with self.subTest(algorithm=name, timestep=step):
                    args, mac, _, batch = rollout(name)
                    if name == "commformer":
                        expected = mac.agent.critic(batch, step, deterministic=True)[0]
                    else:
                        expected = mac.agent.critic(batch, step)
                    values = mac.get_values(batch, step)
                    time_steps = batch.max_seq_length if step is None else 1
                    self.assertEqual(
                        values.shape, (batch.batch_size * time_steps * args.n_agents, 1)
                    )
                    torch.testing.assert_close(values, expected.reshape(-1, 1))

    def test_gae_stops_at_terminal_but_bootstraps_time_limits(self) -> None:
        """A true terminal yields reward only; a truncation includes exactly its final value.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("mat_dec", "commformer", "happo"):
            with self.subTest(algorithm=name):
                _, _, learner, batch = rollout(
                    name,
                    gamma=0.9,
                    gae_lambda=0.95,
                    value_normalization="none",
                )
                unit = learner.learners[0] if name == "happo" else learner
                batch["filled"].zero_()
                batch["filled"][:, :2] = 1  # one transition and its bootstrap state
                batch["terminated"].zero_()
                batch["terminated"][0, 0] = 1
                batch["reward"].fill_(1000)  # invalid rewards must not leak backward
                batch["reward"][:, 0] = 2
                batch["values"].fill_(500)
                batch["values"][:, 0] = 3
                batch["values"][:, 1] = 7
                returns = unit.compute_returns(batch)
                torch.testing.assert_close(returns[0, 0], torch.full_like(returns[0, 0], 2))
                torch.testing.assert_close(returns[1, 0], torch.full_like(returns[1, 0], 8.3))

    def test_disabling_gradient_clipping_still_updates(self) -> None:
        """Both transformer learners support the advertised unclipped-gradient option.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ("mat_dec", "commformer"):
            with self.subTest(algorithm=name):
                _, mac, learner, batch = rollout(name, use_grad_norm_clip=False)
                before = [p.detach().clone() for p in mac.parameters()]
                learner.train(batch, 10, 0)
                self.assertTrue(np.isfinite(learner.logger.stats["grad_norm"]))
                self.assertTrue(
                    any(not torch.equal(p, q) for p, q in zip(before, mac.parameters()))
                )

    def test_transformer_minibatches_exclude_padding_and_keep_remainder(self) -> None:
        """Every valid transition is visited once, even with uneven or oversized minibatch counts.

        Returns:
            None: Checks the minibatches passed to real PPO updates for both learners.
        """
        for name in ("mat_dec", "commformer"):
            for num_batches in (3, 10):
                with self.subTest(algorithm=name, minibatches=num_batches):
                    _, _, learner, batch = rollout(name, ppo_num_minibatches=num_batches)
                    batch["filled"][0, 2:] = 0
                    batch["terminated"][0].zero_()
                    batch["terminated"][0, 0] = 1
                    for b in range(2):
                        for t in range(5):
                            batch["state"][b, t, 0] = 10 * b + t

                    # Record the sampled rows while letting PPO produce the same tensor
                    # diagnostics that the logger consumes during training.
                    with mock.patch.object(learner, "ppo_update", wraps=learner.ppo_update) as step:
                        learner.train(batch, 10, 0)

                    observed = []
                    for call in step.call_args_list:
                        sample = call.args[0]
                        self.assertGreater(sample["batch_size"], 0)
                        self.assertTrue(sample["mask"].bool().all())
                        observed.extend(sample["state"][:, 0, 0].tolist())
                    self.assertCountEqual(observed, [0, 10, 11, 12, 13])

    def test_commformer_graph_optimizer_is_separate(self) -> None:
        """Check that the model and graph optimizers update disjoint parameter groups.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, mac, learner, batch = rollout("commformer", ppo_epochs=5)
        model_ids = {id(p) for g in learner.optimizer.param_groups for p in g["params"]}
        edge_ids = {id(p) for g in learner.edge_optimizer.param_groups for p in g["params"]}
        self.assertFalse(model_ids & edge_ids)
        prepared = learner.prepare_data(
            batch, learner.compute_returns(batch), torch.ones_like(batch["values"][:, :-1])
        )
        sample = learner.create_mini_batch(prepared, np.arange(2), 2, 1, "cpu")
        for index in (0, 4):
            before_model = [p.detach().clone() for p in learner.actor_critic_params]
            before_edges = [p.detach().clone() for p in learner.edge_params]
            learner.ppo_update(sample, None, steps=10, index=index, total_step=100)
            model_changed = any(
                not torch.equal(p, q) for p, q in zip(before_model, learner.actor_critic_params)
            )
            edges_changed = any(
                not torch.equal(p, q) for p, q in zip(before_edges, learner.edge_params)
            )
            self.assertEqual(model_changed, index == 0)
            self.assertEqual(edges_changed, index == 4)

    def test_commformer_test_mode_does_not_sample_the_graph(self) -> None:
        """Greedy evaluation must use a deterministic graph as well as deterministic actions.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, mac, _, batch = rollout("commformer", n_agents=3)
        before = torch.random.get_rng_state().clone()
        mac.select_actions(batch, 0, 10, test_mode=True)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_happo_ratios_do_not_retain_earlier_agent_graphs(self) -> None:
        """Keep the sequential correction independent of other agents' gradient graphs.

        Returns:
            None. All agents receive finite detached factors and update their actors.
        """
        _, _, learner, batch = rollout("happo", data_chunk_length=2)
        before = [
            [p.detach().clone() for p in unit.agent_params] for unit in learner.learners
        ]
        with ExitStack() as stack:
            updates = [
                stack.enter_context(mock.patch.object(unit, "train", wraps=unit.train))
                for unit in learner.learners
            ]
            learner.train(batch, 10, 0)
        for previous, unit, update in zip(before, learner.learners, updates):
            update.assert_called_once()
            factor = update.call_args.args[2]
            self.assertIsNone(factor.grad_fn)
            self.assertFalse(factor.requires_grad)
            self.assertTrue(torch.isfinite(factor).all())
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(previous, unit.agent_params)))

    def test_happo_chunks_keep_episode_time_and_hidden_state_aligned(self) -> None:
        """Each recurrent chunk follows one episode and starts with its matching stored state.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, _, learner, batch = rollout("happo", data_chunk_length=2)
        unit = learner.learners[0]
        for b in range(2):
            for t in range(5):
                batch["obs"][b, t].fill_(10 * b + t)
                batch["hidden_states"][b, t].fill_(100 + 10 * b + t)
                batch["hidden_states_critic"][b, t].fill_(200 + 10 * b + t)
        zeros = torch.zeros(2, 4, 1)
        sample = unit.create_mini_batch(batch, zeros, zeros, torch.ones_like(zeros), [0, 2], 2)
        self.assertEqual(sample["obs"][:, 0, 0, 0].tolist(), [0, 10, 1, 11])
        self.assertEqual(sample["hidden_states"][:, 0, 0].tolist(), [100, 110])
        self.assertEqual(sample["hidden_states_critic"][:, 0, 0].tolist(), [200, 210])

    def test_happo_short_episodes_train_with_long_chunks(self) -> None:
        """Single-step chunks, padded tails, and feed-forward minibatches produce finite updates.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for chunk, recurrent in ((1, True), (3, True), (10, True), (3, False), (None, False)):
            with self.subTest(chunk_length=chunk, recurrent=recurrent):
                _, _, learner, batch = rollout(
                    "happo",
                    count=1,
                    data_chunk_length=chunk,
                    ppo_num_minibatches=10,
                    use_rnn=recurrent,
                    use_rnn_critic=recurrent,
                    use_orthogonal_init_rnn=recurrent,
                    use_orthogonal_init_rnn_critic=recurrent,
                )
                learner.train(batch, 10, 0)
                for unit in learner.learners:
                    self.assertTrue(np.isfinite(unit.logger.stats["critic_loss"]))
                    self.assertTrue(np.isfinite(unit.logger.stats["pg_loss"]))

    @torch.no_grad()
    def test_happo_step_masks_follow_the_previous_action(self) -> None:
        """Check actor and critic history before and after a recorded terminal.

        Returns:
            None. Implicit step masks must match explicit histories for the
            final decision, its successor and a simultaneous time limit.
        """
        args, _, learner, batch = rollout("happo", data_chunk_length=2)
        unit = learner.learners[0]
        batch["terminated"].zero_()
        batch["terminated"][0, 1] = 1
        # A sentinel detects accidental negative indexing at the initial step.
        batch["terminated"][:, -1] = 1
        hidden = torch.randn(batch.batch_size, 1, args.hidden_dim)
        for step, keep in enumerate(((1, 1), (1, 1), (0, 1))):
            with self.subTest(step=step):
                masks = hidden.new_tensor(keep).view(-1, 1)
                actor = unit.mac.forward(batch, step, agent_id=0, hidden_states=hidden)
                state = unit.mac.hidden_states
                reference = unit.mac.forward(
                    batch,
                    step,
                    masks=masks,
                    agent_id=0,
                    hidden_states=hidden,
                )
                torch.testing.assert_close(actor, reference)
                torch.testing.assert_close(state, unit.mac.hidden_states)
                value, state = unit.critic(batch, t=step, hidden_states=hidden)
                expected, expected_state = unit.critic(
                    batch,
                    t=step,
                    hidden_states=hidden,
                    masks=masks,
                )
                torch.testing.assert_close(value, expected)
                torch.testing.assert_close(state, expected_state)

    def test_happo_chunks_reproduce_collected_policy_and_values(self) -> None:
        """Shuffled chunks initialized from rollout states reproduce step-by-step inference.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, _, learner, batch = rollout("happo", data_chunk_length=2)
        batch["terminated"].zero_()
        learner.init_hidden(batch.batch_size)
        with torch.no_grad():
            for step in range(batch.max_seq_length - 1):
                actions, extra = learner.select_actions(batch, step, 0)
                batch.update(
                    {
                        "actions": actions.unsqueeze(1),
                        "log_probs": extra["log_probs"].unsqueeze(1),
                        "values": extra["values"].unsqueeze(1),
                    },
                    ts=step,
                    mark_filled=False,
                )
                for key in ("hidden_states", "hidden_states_critic"):
                    batch[key][:, step + 1].copy_(extra[key])
        batch["terminated"][:, -2] = 1
        zeros = torch.zeros(2, 4, 1)
        for unit in learner.learners:
            sample = unit.create_mini_batch(
                batch, zeros, zeros, torch.ones_like(zeros), [3, 0, 2, 1], 4
            )
            log_prob, _, _ = unit.evaluate_actions(sample, during_training=True)
            values = unit.critic(
                sample,
                t=0,
                hidden_states=sample["hidden_states_critic"],
                masks=sample["mask"].squeeze(2),
            )[0]
            torch.testing.assert_close(log_prob, sample["log_probs"].squeeze(3))
            torch.testing.assert_close(values, sample["values"].reshape(-1, 1))

    def test_happo_logs_each_agent_and_one_team_mean_per_metric(self) -> None:
        """Check agent identities, equal team weights and the shared logging interval.

        Returns:
            None. Every backend receives each key once per logged rollout. Known
            likelihood ratios distinguish agent IDs even when update order changes.
        """
        from pymarlzooplus.utils.logger_utils import Logger

        logger = Logger(logging.Logger("happo"))
        logger.setup_sacred(SimpleNamespace(info={}, log_scalar=mock.Mock()))
        logger.use_tb = True
        logger.tb_logger = mock.Mock()
        logger.use_wandb = True
        logger._wandb_run = mock.Mock()
        with mock.patch.dict(make_learner.__globals__, Logger=mock.Mock(return_value=logger)):
            args, _, learner, batch = rollout(
                "happo",
                n_agents=3,
                learner_log_interval=10,
                data_chunk_length=4,
                ppo_num_minibatches=2,
                ppo_epochs=2,
                lr=0.0,
            )

        # Two decisions in the first chunk, four in the second. Change only
        # the short chunk's behavior probabilities and freeze the actors.
        batch["filled"][0, 3:] = 0
        batch["terminated"][0].zero_()
        batch["terminated"][0, 1] = 1
        ratios = (1.2, 1.5, 1.8)
        with torch.no_grad():
            for agent in learner.learners:
                i = agent.agent_id
                current, _, _ = agent.evaluate_actions(batch)
                batch["log_probs"][:, :-1, i].copy_(current)
                batch["log_probs"][0, :2, i] -= np.log(ratios[i])

        # Each epoch shuffles two chunks. Force only the three-agent permutation.
        randperm = torch.randperm
        orders = iter(((2, 0, 1), (0, 1, 2), (1, 2, 0)))

        def permute(size: int, *, device: str) -> torch.Tensor:
            """Choose the update order while retaining real minibatch shuffles.

            Args:
                size: Number of agents or chunks to shuffle.
                device: CPU device used for HAPPO permutations.

            Returns:
                Indices for the next joint pass or an ordinary chunk permutation.
            """
            if size == args.n_agents:
                return torch.tensor(next(orders), device=device)
            return randperm(size, device=device)

        with mock.patch.object(torch, "randperm", side_effect=permute):
            for step in (10, 11, 20):
                learner.train(batch, step, 0)

        metrics = {
            "critic_loss",
            "critic_grad_norm",
            "td_error_abs",
            "returns_mean",
            "q_taken_mean",
            "advantage_mean",
            "pg_loss",
            "agent_grad_norm",
            "pi_max",
            "entropy",
            "ratio",
        }
        agents = range(args.n_agents)
        keys = metrics | {f"agent_{i}/{key}" for i in agents for key in metrics}
        self.assertEqual(set(logger.stats), keys)
        self.assertEqual(logger.tb_logger.call_count, 2 * len(keys))
        self.assertEqual(logger._wandb_run.log.call_count, 2 * len(keys))
        for key in keys:
            self.assertEqual(logger.sacred_info[key + "_T"], [10, 20])
            self.assertEqual(logger.stats[key], list(zip([10, 20], logger.sacred_info[key])))
            for step, value in logger.stats[key]:
                logger.tb_logger.assert_any_call(key, value, step)
                logger._wandb_run.log.assert_any_call({key: value}, step=step)
        for key in metrics:
            individual = [logger.sacred_info[f"agent_{i}/{key}"] for i in agents]
            np.testing.assert_allclose(logger.sacred_info[key], np.mean(individual, axis=0))
        for i, ratio in enumerate(ratios):
            expected = (2 * ratio + 4) / 6
            np.testing.assert_allclose(logger.sacred_info[f"agent_{i}/ratio"], expected, atol=1e-6)

    def test_happo_rare_action_scores_match_collection_before_any_update(self) -> None:
        """Check rare legal actions, a forced action and an illegal high logit.

        Returns:
            None. Replaying a sampled action gives a unit importance ratio
            before an update and retains the gradient of its log probability.
        """
        for mask_first in (True, False):
            with self.subTest(mask_before_softmax=mask_first):
                _, _, learner, batch = rollout("happo", mask_before_softmax=mask_first)
                learner.init_hidden(batch.batch_size)
                unit = learner.learners[0]
                head = unit.mac.agent.fc3
                with torch.no_grad():
                    head.weight.zero_()
                    head.bias.copy_(torch.tensor([0.0, -20.0, 80.0]))
                    batch["avail_actions"][:, :, 0] = torch.tensor([1, 1, 0])
                    batch["avail_actions"][1, :, 0, 0] = 0
                    batch["actions"][:, :, 0] = 1
                    # Force a rare draw without waiting for a one-in-485M sample.
                    with mock.patch.object(
                        torch.distributions.Categorical,
                        "sample",
                        return_value=torch.ones(2, 1, dtype=torch.long),
                    ):
                        _, extra = unit.mac.select_actions(batch, 0, 0, agent_id=0)
                old = extra["log_probs"]
                torch.testing.assert_close(old, torch.tensor([[-20.0], [0.0]]))
                log_prob, entropy, _ = unit.evaluate_actions(batch)
                ratio = (log_prob[:, 0] - old).exp()
                torch.testing.assert_close(ratio, torch.ones_like(ratio))
                self.assertTrue(torch.isfinite(entropy).all())
                self.assertEqual(entropy[1, 0].item(), 0.0)
                (-log_prob[0, 0].sum()).backward()
                torch.testing.assert_close(head.bias.grad, torch.tensor([1.0, -1.0, 0.0]))

    def test_happo_ratio_weights_minibatches_by_valid_decisions(self) -> None:
        """Give two recurrent minibatches different sizes and known policy ratios.

        Returns:
            None. Each epoch contributes two ratios of 1.5 and four of 1.0.
            Giving the two minibatch means equal weight would report 1.25.
        """
        _, _, learner, batch = rollout(
            "happo",
            data_chunk_length=4,
            ppo_num_minibatches=2,
            ppo_epochs=2,
            lr=0.0,
        )
        agent = learner.learners[0]
        batch["filled"][0, 3:] = 0
        batch["terminated"][0].zero_()
        batch["terminated"][0, 1] = 1
        # Freeze the policy across epochs and lower only the recorded action
        # probabilities of the shorter episode. Masked log probabilities stay zero.
        with torch.no_grad():
            current, _, _ = agent.evaluate_actions(batch)
            batch["log_probs"][:, :-1, 0].copy_(current)
            batch["log_probs"][0, :2, 0] -= np.log(1.5)
        agent.train(batch, 10, torch.ones_like(current))
        self.assertAlmostEqual(agent.logger.stats["ratio"], (2 * 1.5 + 4) / 6, places=6)

    def test_happo_padding_cannot_corrupt_actor_gradients(self) -> None:
        """Poison only the padded tail of a partially filled recurrent chunk.

        Returns:
            None. Diagnostics and the actual parameter update match a clean
            batch, with and without the sampler's precomputed row indices.
        """
        _, _, learner, batch = rollout("happo", count=1, data_chunk_length=6)
        unit = learner.learners[0]
        targets = torch.ones(1, 4, 1)
        sample = unit.create_mini_batch(batch, targets, targets, targets, [0], 1)
        invalid = ~sample["mask"].reshape(-1).bool()
        self.assertEqual(invalid.sum().item(), 2)
        for indexed in (True, False):
            with self.subTest(indexed=indexed):
                clean = copy.deepcopy(unit)
                changed = copy.deepcopy(unit)
                altered = copy.deepcopy(sample)
                if indexed:
                    altered["valid_rows"] = (~invalid).nonzero(as_tuple=True)[0]
                altered["log_probs"][invalid] = -1000.0
                altered["advantages"][invalid] = float("nan")
                altered["factor"][invalid] = float("inf")
                altered["actions"][invalid] = -1
                reference = clean.train_actor(sample, None)
                actual = changed.train_actor(altered, None)
                for key in reference:
                    torch.testing.assert_close(actual[key][0], reference[key][0])
                for first, second in zip(clean.agent_params, changed.agent_params):
                    torch.testing.assert_close(first, second)
                    torch.testing.assert_close(first.grad, second.grad)

    def test_happo_padding_does_not_change_critic_update_or_normalization(self) -> None:
        """Changing only padded targets leaves real-transition losses, moments and updates equal.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        _, _, learner, batch = rollout("happo", count=1, data_chunk_length=10)
        unit = learner.learners[0]
        restored = copy.deepcopy(unit)
        returns = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
        sample = unit.create_mini_batch(batch, returns, returns, torch.ones_like(returns), [0], 1)
        altered = copy.deepcopy(sample)
        invalid = ~sample["mask"].reshape(-1).bool()
        altered["returns"][invalid] = 10000
        altered["values"][invalid] = -10000
        original_log = unit.train_critic(sample, None)
        altered_log = restored.train_critic(altered, None)
        self.assertEqual(original_log["critic_loss"], altered_log["critic_loss"])
        for key, value in unit.value_normalizer.state_dict().items():
            torch.testing.assert_close(value, restored.value_normalizer.state_dict()[key])
        for original, changed in zip(unit.critic.parameters(), restored.critic.parameters()):
            torch.testing.assert_close(original, changed)

    def test_maddpg_learns_from_terminal_transitions_with_either_replay(self) -> None:
        """The terminal reward is a training target with both uniform replay and unit PER weights.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        losses = []
        for use_per in (False, True):
            torch.manual_seed(19)
            args = config("maddpg", prioritized_buffer=use_per)
            scheme, groups, batch, _ = make_data(args, count=2)
            _, learner, _ = make_learner(args, scheme, groups)
            batch["filled"].zero_()
            batch["filled"][:, :2] = 1
            batch["terminated"].zero_()
            batch["terminated"][:, 0] = 1
            batch["reward"][:, 0] = 100
            learner.train(batch, 10, 0, per_weights=np.ones(2) if use_per else None)
            losses.append(learner.logger.stats["critic_loss"])
            self.assertGreater(losses[-1], 0)
        self.assertAlmostEqual(*losses)


if __name__ == "__main__":
    unittest.main()
