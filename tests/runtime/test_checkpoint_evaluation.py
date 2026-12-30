from __future__ import annotations

import copy
import datetime
import io
import json
import logging
import os
import pprint
import random
import sys
import tempfile
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
import torch
from rich.console import Console
from rich.logging import RichHandler

from pymarlzooplus.components.buffers import REGISTRY as buffer_REGISTRY
from pymarlzooplus.utils.learning.exploration_utils import make_explorer_hooks
from pymarlzooplus.utils.learning.training_utils import build_episode_scheme
from pymarlzooplus.utils.logger_utils import Logger
from pymarlzooplus.utils.runtime.config_utils import (
    ON_POLICY_LEARNERS,
    resolve_image_encoding,
    validate_algorithm_config,
    validate_device_flags,
    validate_run_settings,
)
from pymarlzooplus.utils.runtime.path_utils import safe_path_component, select_checkpoint
from pymarlzooplus.utils.runtime.time_utils import time_left, time_str
from pymarlzooplus.utils.runtime.wandb_utils import WandbCheckpoint
from pymarlzooplus.utils.torch_utils import to_cuda
from tests.components.test_prioritized_replay import buffers, per_buffers
from tests.helpers.component_helpers import (
    ROOT,
    assert_nested_equal,
    optimizer_snapshot,
    policy_parameters,
    seed_everything,
    small_args,
    train_case,
)
from tests.helpers.import_helpers import load_functions
from tests.runners.test_runners import runner_case

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.utils.media.recording import FrameSink


def checkpoint_console() -> Tuple[logging.Logger, io.StringIO]:
    """Capture the same Rich summaries that training prints at checkpoint boundaries.

    Returns:
        An isolated logger and its output stream. No global handlers are changed.
    """
    output = io.StringIO()
    console = Console(file=output, width=120, force_terminal=False)
    logger = logging.Logger("checkpoint-evaluation")
    logger.addHandler(RichHandler(console=console))
    return logger, output


class TestCheckpointEvaluation(unittest.TestCase):
    """Exercise training and checkpoint evaluation with real learners and runners."""

    def setUp(self) -> None:
        """Load production orchestration independently of optional plotting dependencies.

        Returns:
            None: Compiles the production configuration, checkpoint-loading, and evaluation
            functions with real buffers and configuration helpers. The heterogeneous globals
            mapping also receives factories for the real components owned by each fixture.
        """
        seed_everything()
        path = ROOT / "pymarlzooplus/run.py"
        names = (
            "args_sanity_check",
            "evaluate_sequential",
            "resolve_devices",
            "run",
            "run_sequential",
        )
        self.buffer_factory = mock.Mock(side_effect=AssertionError("Unexpected replay allocation"))
        self.namespace: Dict[str, Any] = {
            "datetime": datetime,
            "os": os,
            "pprint": pprint,
            "sys": sys,
            "time": time,
            "th": torch,
            "SN": SimpleNamespace,
            "Logger": Logger,
            "prepare_sacred_import": mock.Mock(),
            "plot_single_experiment_results": mock.Mock(),
            "safe_path_component": safe_path_component,
            "select_checkpoint": select_checkpoint,
            "validate_run_settings": validate_run_settings,
            "EpisodeBatch": buffers.EpisodeBatch,
            "buffer_REGISTRY": dict.fromkeys(buffer_REGISTRY, self.buffer_factory),
            "replay_beta": per_buffers.replay_beta,
            "validate_replay_config": per_buffers.validate_replay_config,
            "validate_algorithm_config": validate_algorithm_config,
            "validate_device_flags": validate_device_flags,
            "resolve_image_encoding": resolve_image_encoding,
            "ON_POLICY_LEARNERS": ON_POLICY_LEARNERS,
            "build_episode_scheme": build_episode_scheme,
            "make_explorer_hooks": make_explorer_hooks,
            "to_cuda": to_cuda,
            "time_str": time_str,
            "time_left": time_left,
        }
        load_functions(path, names, self.namespace)

    def check_checkpoint_evaluation(
        self,
        parallel: bool,
        batch_size: int,
        requested: int,
        expected: int,
        replay: bool = False,
        video: bool = False,
    ) -> None:
        """Restore trained weights, collect real episodes, and verify evaluation side effects.

        Args:
            parallel: Whether to use the production parallel runner with thread-hosted workers.
            batch_size: Number of environments per collection, one for the episode runner.
            requested: User's evaluation episode count before existing normalization.
            expected: Independently specified episode count after configuration normalization.
            replay: Request a NumPy trajectory for each episode.
            video: Check the stream of RGB frames delivered by each worker.

        Returns:
            None: Requires the expected completed episodes, one evaluation summary, restored
            unchanged weights, no learner updates, optional replay saving, and closed resources.
        """
        with tempfile.TemporaryDirectory() as directory:
            with runner_case(
                "qmix",
                parallel=parallel,
                batch_size_run=batch_size,
            ) as (case, runner):
                case.args.runner = "parallel" if parallel else "episode"
                # ---------------- Checkpoint preparation ---------------- #
                # Initialize optimizer state and save genuine trained model files, then
                # perturb the live weights so a missing checkpoint load cannot pass.
                train_case(case)
                checkpoint = Path(directory) / "123"
                checkpoint.mkdir()
                case.learner.save_models(str(checkpoint))
                expected_agent = copy.deepcopy(case.mac.agent.state_dict())
                expected_mixer = copy.deepcopy(case.learner.mixer.state_dict())
                with torch.no_grad():
                    for parameter in (*case.mac.parameters(), *case.learner.mixer.parameters()):
                        parameter.add_(5.0)

                logger = mock.Mock()
                runner.logger = logger
                settings = self.namespace["args_sanity_check"](
                    {
                        "use_cuda": False,
                        "use_cuda_cnn_modules": False,
                        "env_args": {},
                        "batch_size_run": batch_size,
                        "test_nepisode": requested,
                    },
                    logger.console_logger,
                )
                self.assertEqual(settings["test_nepisode"], expected)
                self.assertEqual(settings["requested_test_nepisode"], requested)
                # The public entry point validates the already resolved settings
                # again. Keep the original request and issue at most one warning.
                self.namespace["args_sanity_check"](settings, logger.console_logger)
                self.assertEqual(settings["requested_test_nepisode"], requested)
                self.assertEqual(settings["test_nepisode"], expected)
                warning = logger.console_logger.warning
                if requested == expected:
                    warning.assert_not_called()
                else:
                    warning.assert_called_once()
                    message = warning.call_args.args[0]
                    self.assertIn(f"test_nepisode={requested}", message)
                    self.assertIn(f"batch_size_run={batch_size}", message)
                    self.assertIn(f"{expected} episodes", message)
                case.args.test_nepisode = settings["test_nepisode"]
                case.args.results_path = str(Path(directory) / "evaluation")
                case.args.checkpoint_path = directory
                case.args.load_step = 0
                case.args.evaluate = not (replay or video)
                case.args.save_replay = replay
                case.args.save_video = video
                case.args.save_replay_buffer = True  # Never read training replay during evaluation.
                sink = mock.Mock()
                stream = mock.patch(
                    "pymarlzooplus.utils.media.recording.record_videos",
                    return_value=nullcontext(sink),
                )
                videos = stream.start()
                self.addCleanup(stream.stop)
                self.namespace.update(
                    r_REGISTRY={case.args.runner: mock.Mock(return_value=runner)},
                    mac_REGISTRY={case.args.mac: mock.Mock(return_value=case.mac)},
                    le_REGISTRY={case.args.learner: mock.Mock(return_value=case.learner)},
                )
                # -------------- End Checkpoint preparation -------------- #

                # ---------------- Evaluation execution and checks ---------------- #
                collect = runner.run
                completed_returns: List[float] = []

                def record_collection(
                    test_mode: bool = False, video: Optional[FrameSink] = None
                ) -> Tuple[EpisodeBatch, List[float]]:
                    """Count completed episodes from production runner results.

                    Args:
                        test_mode: Evaluation flag supplied by production orchestration.
                        video: Optional frame sink to pass through to the collector.

                    Returns:
                        Tuple: Unmodified episode batch and per-episode returns. Terminal
                        transitions and final observation slots are checked before counting.
                    """
                    self.assertTrue(test_mode)
                    batch, returns = collect(test_mode=test_mode, video=video)
                    self.assertEqual(batch.batch_size, len(returns))
                    for index, value in enumerate(returns):
                        filled = int(batch["filled"][index].sum().item())
                        self.assertIn(filled, (3, 5))
                        self.assertEqual(batch["terminated"][index, filled - 2].item(), 1)
                        self.assertEqual(value, filled - 1)
                    completed_returns.extend(returns)
                    return batch, returns

                with mock.patch.object(runner, "run", side_effect=record_collection) as collect_spy:
                    with mock.patch.object(
                        runner, "save_replay", wraps=runner.save_replay
                    ) as replay_spy:
                        with mock.patch.object(
                            case.learner, "load_models", wraps=case.learner.load_models
                        ) as load_spy:
                            with mock.patch.object(case.learner, "train") as train_spy:
                                self.namespace["run_sequential"](case.args, logger)

                self.assertEqual(len(completed_returns), expected)
                self.assertEqual(collect_spy.call_count, expected // batch_size)
                self.assertEqual(runner.t_env, 123)
                logger.log_stat.assert_any_call("episode", expected, 123)
                load_spy.assert_called_once_with(str(checkpoint))
                train_spy.assert_not_called()
                replays = Path(case.args.results_path) / "replays"
                if video:
                    self.assertEqual(
                        videos.call_args_list,
                        [
                            mock.call(case.args.results_path, i + 1, case.args.video_fps)
                            for i in range(0, expected, batch_size)
                        ],
                    )
                    for worker in range(batch_size):
                        greens = [
                            call.args[1][0, 0, 1]
                            for call in sink.call_args_list
                            if call.args[0] == worker
                        ]
                        sequence = [0, 50, 100] if worker % 2 == 0 else [0, 50, 100, 150, 200]
                        self.assertEqual(greens, sequence * (expected // batch_size))
                else:
                    videos.assert_not_called()
                if replay:
                    replay_spy.assert_called_once_with()
                    paths = sorted(replays.glob("*.npz"))
                    self.assertEqual(len(paths), expected)
                    for index, (path, total) in enumerate(zip(paths, completed_returns)):
                        self.assertEqual(path.name, f"episode_{index + 1:06d}.npz")
                        with np.load(path, allow_pickle=False) as data:
                            self.assertEqual(data["checkpoint_step"], 123)
                            self.assertEqual(data["worker_id"], index % batch_size)
                            self.assertEqual(data["reward"].sum(), total)
                            self.assertEqual(len(data["obs"]), total + 1)
                            self.assertEqual(len(data["actions"]), total)
                            self.assertTrue(data["terminated"][-1].item())
                            self.assertFalse(data["truncated"].any())
                else:
                    replay_spy.assert_not_called()
                    self.assertFalse(replays.exists())

                summaries = [
                    call
                    for call in logger.log_stat.call_args_list
                    if call.args[0] == "test_return_mean"
                ]
                self.assertEqual(len(summaries), 1)
                self.assertEqual(float(summaries[0].args[1]), 3.0 if parallel else 2.0)
                self.assertEqual(summaries[0].args[2], 123)
                self.assertFalse(
                    any(
                        call.args[0] == "training_time_seconds"
                        for call in logger.log_stat.call_args_list
                    )
                )
                for actual, saved in (
                    (case.mac.agent.state_dict(), expected_agent),
                    (case.learner.mixer.state_dict(), expected_mixer),
                ):
                    for name, value in saved.items():
                        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)

                # Check cleanup before runner_case's own fallback finalizer executes.
                self.assertTrue(runner._closed)
                if parallel:
                    self.assertTrue(all(not worker.is_alive() for worker in runner.ps))
                    for connection in (*runner.parent_conns, *runner.worker_conns):
                        self.assertTrue(connection.connection.closed)
                else:
                    self.assertTrue(runner.env.closed)
                # -------------- End Evaluation execution and checks -------------- #

    def test_device_flags_are_validated_before_hardware_fallback(self) -> None:
        """Check malformed flags without probing or initializing CUDA.

        Returns:
            None. Neither device fallback nor image sharing changes the request.
        """
        settings = {
            "use_cuda": False,
            "use_cuda_cnn_modules": True,
            "buffer_cpu_only": True,
            "batch_size_run": 1,
            "env_args": {"centralized_image_encoding": True, "trainable_cnn": False},
        }
        with mock.patch.object(torch.cuda, "is_available") as probe:
            for key in ("use_cuda", "use_cuda_cnn_modules", "buffer_cpu_only"):
                for value in (0, 1, None, "False", "True"):
                    bad = {**settings, key: value}
                    with self.subTest(field=key, value=value):
                        with self.assertRaisesRegex(ValueError, key):
                            self.namespace["resolve_devices"](bad, mock.Mock())
                        self.assertIs(bad[key], value)
                        self.assertTrue(bad["env_args"]["centralized_image_encoding"])
            probe.assert_not_called()

    def test_device_resolution_matches_learner_and_encoder_placement(self) -> None:
        """Exercise device resolution without allocating any CUDA tensors.

        Returns:
            None. CUDA learners enable CNN acceleration, a CPU learner may still use
            a GPU CNN, and shared Windows encoders use CPU before spawning.
        """
        for available, platform, learner, cnn, expected in (
            (False, "linux", True, True, (False, False, False)),
            (True, "linux", False, True, (False, True, True)),
            (True, "linux", True, False, (True, True, True)),
            (True, "win32", True, True, (True, True, False)),
        ):
            with self.subTest(available=available, platform=platform, learner=learner):
                config = {
                    "use_cuda": learner,
                    "use_cuda_cnn_modules": cnn,
                    "runner": "parallel",
                    "batch_size_run": 2,
                    "env_args": {
                        "image_encoder_use_cuda": True,
                        "centralized_image_encoding": True,
                        "trainable_cnn": False,
                    },
                }
                logger = mock.Mock()
                with mock.patch.object(torch.cuda, "is_available", return_value=available):
                    with mock.patch.object(sys, "platform", platform):
                        self.namespace["resolve_devices"](config, logger)
                        logger.reset_mock()
                        self.namespace["resolve_devices"](config, logger)
                logger.warning.assert_not_called()
                self.assertEqual(
                    (
                        config["use_cuda"],
                        config["use_cuda_cnn_modules"],
                        config["env_args"]["image_encoder_use_cuda"],
                    ),
                    expected,
                )

    def test_pettingzoo_encoder_resolution_before_device_selection(self) -> None:
        """Resolve sharing once, including direct startup on a CUDA-capable Windows host.

        Returns:
            None. Only a shared frozen encoder needs the Windows CPU fallback.
            A second startup check preserves the resolved flags without warnings.
        """
        for workers in (1, 2):
            for trainable in (True, False):
                for requested in (True, False):
                    with self.subTest(workers=workers, trainable=trainable, requested=requested):
                        config = {
                            "env": "pettingzoo",
                            "runner": "parallel",
                            "batch_size_run": workers,
                            "test_nepisode": 4,
                            "use_cuda": True,
                            "use_cuda_cnn_modules": True,
                            "env_args": {
                                "image_encoder_use_cuda": True,
                                "centralized_image_encoding": requested,
                                "trainable_cnn": trainable,
                                # Raw replay uses cnn_microbatch_size instead.
                                "image_encoder_batch_size": None if trainable else 2,
                            },
                        }
                        logger = mock.Mock()
                        resolve = self.namespace["args_sanity_check"]
                        with mock.patch.object(torch.cuda, "is_available", return_value=True):
                            with mock.patch.object(sys, "platform", "win32"):
                                resolve(config, logger)
                                resolve(config, logger)
                        shared = requested and workers > 1 and not trainable
                        env = config["env_args"]
                        self.assertIs(env["centralized_image_encoding"], shared)
                        self.assertIs(env["image_encoder_use_cuda"], not shared)
                        self.assertIs(env["trainable_cnn"], trainable)
                        self.assertTrue(config["use_cuda"] and config["use_cuda_cnn_modules"])
                        if requested:
                            logger.warning.assert_called_once()
                            field = (
                                "image_encoder_use_cuda" if shared else "centralized_image_encoding"
                            )
                            self.assertIn(field, logger.warning.call_args.args[0])
                        else:
                            logger.warning.assert_not_called()

    def test_maven_checkpoint_records_two_independent_evaluation_budgets(self) -> None:
        """Enable uniform skills after saving an ordinary MAVEN checkpoint.

        Returns:
            None. Each evaluation gets its full episode budget, metric prefix,
            replay directory and video directory. Neither trains the bandit.
        """
        for parallel in (False, True):
            with self.subTest(parallel=parallel), tempfile.TemporaryDirectory() as directory:
                with runner_case("maven", parallel=parallel) as (case, runner):
                    args = case.args
                    args.runner = "parallel" if parallel else "episode"
                    checkpoint = Path(directory) / "123"
                    checkpoint.mkdir()
                    case.learner.save_models(str(checkpoint))
                    case.explorer.save_models(str(checkpoint))

                    args.checkpoint_path = directory
                    args.test_nepisode = 2 * runner.batch_size
                    args.evaluate_uniform_skills = True
                    args.evaluate = args.save_replay = args.save_video = True
                    output = Path(directory) / "evaluation"
                    args.results_path = str(output)
                    logger = mock.Mock()
                    runner.logger = logger
                    self.namespace.update(
                        r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                        explorer_REGISTRY={args.explorer: mock.Mock(return_value=case.explorer)},
                    )
                    video = mock.patch(
                        "pymarlzooplus.utils.media.recording.record_videos",
                        return_value=nullcontext(mock.Mock()),
                    )
                    with video as videos, mock.patch.object(case.explorer, "train") as update:
                        with mock.patch.object(runner, "run", wraps=runner.run) as collect:
                            self.namespace["run_sequential"](args, logger)
                    update.assert_not_called()
                    calls = collect.call_args_list
                    self.assertEqual(
                        [c.kwargs.get("uniform_skills", False) for c in calls],
                        [False, False, True, True],
                    )
                    self.assertTrue(all(c.kwargs["test_mode"] for c in calls))
                    logger.log_stat.assert_any_call("episode", 2 * args.test_nepisode, 123)
                    for prefix in ("test_", "test_uni_"):
                        for metric in (
                            "return_mean",
                            "return_std",
                            "normalized_return_mean",
                            "normalized_return_std",
                            "ep_length_mean",
                        ):
                            entries = [
                                call.args[2]
                                for call in logger.log_stat.call_args_list
                                if call.args[0] == prefix + metric
                            ]
                            self.assertEqual(entries, [123])
                    self.assertEqual(args.results_path, str(output))
                    for root in (output, output / "uniform_skills"):
                        paths = sorted((root / "replays").glob("episode_*.npz"))
                        self.assertEqual(len(paths), args.test_nepisode)
                        self.assertEqual(
                            [c.args[1] for c in videos.call_args_list if c.args[0] == str(root)],
                            [1, runner.batch_size + 1],
                        )
                    self.assertEqual(runner.t_env, 123)
                    self.assertTrue(runner._closed)

    def test_maven_uniform_pass_preserves_training_and_ordinary_tests(self) -> None:
        """Compare two seeded runs differing only in the uniform evaluation switch.

        Returns:
            None. Adding uniform rollouts leaves every learned skill draw,
            bandit and learner update, and ordinary evaluation metric unchanged.
            Each runner keeps its own environment across successive evaluations.
        """
        histories = []
        for enabled in (False, True):
            seed_everything(19)
            with runner_case(
                "maven",
                evaluate_uniform_skills=enabled,
                bandit_update_epochs=1,
                bandit_batch_size=2,
                test_interval=4,
                t_max=8,
                buffer_size=4,
            ) as (case, runner):
                args = case.args
                args.test_nepisode = 2
                runners = []
                skills = []
                sample = case.explorer.sample

                def create(args: SimpleNamespace, logger: mock.Mock) -> EpisodeRunner:
                    """Create each evaluation environment with the supplied seed.

                    Args:
                        args: Resolved settings for this runner.
                        logger: Logger shared by all evaluation passes.

                    Returns:
                        The training fixture first, then a new evaluation runner.
                    """
                    result = runner if not runners else type(runner)(args, logger)
                    runners.append(result)
                    return result

                def record(state: torch.Tensor) -> torch.Tensor:
                    """Record the learned draws from training and ordinary evaluation.

                    Args:
                        state: Batch of initial global states.

                    Returns:
                        The original one-hot samples from the live bandit.
                    """
                    skill = sample(state)
                    skills.append(skill.clone())
                    return skill

                self.namespace.update(
                    r_REGISTRY={args.runner: create},
                    mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                    le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                    explorer_REGISTRY={args.explorer: mock.Mock(return_value=case.explorer)},
                    buffer_REGISTRY=buffer_REGISTRY,
                )
                logger = mock.Mock()
                with mock.patch.object(case.explorer, "sample", side_effect=record):
                    self.namespace["run_sequential"](args, logger)
                self.assertEqual(len(runners), 3 if enabled else 2)
                self.assertEqual(len({r.worker_seeds[0] for r in runners}), len(runners))
                self.assertTrue(all(r._closed and r.batch is None for r in runners))
                self.assertEqual(len(skills), 10)  # Four training and six learned test episodes.
                self.assertEqual(len(case.explorer.buffer), 4)
                metrics = [call.args for call in logger.log_stat.call_args_list]
                learned = [(v, t) for k, v, t in metrics if k == "test_return_mean"]
                uniform = [t for k, _, t in metrics if k == "test_uni_return_mean"]
                # First, scheduled and final passes share the same two streams.
                self.assertEqual([t for _, t in learned], [2, 6, 8])
                self.assertEqual(uniform, [2, 6, 8] if enabled else [])
                histories.append(
                    (
                        skills,
                        learned,
                        optimizer_snapshot(case),
                        case.explorer.optimizer.state_dict(),
                        case.explorer.policy.state_dict(),
                        torch.get_rng_state(),
                    )
                )
        assert_nested_equal(self, histories[0], histories[1])

    def test_evaluation_schedule_preserves_training_actions_and_updates(self) -> None:
        """Train with frequent and sparse tests using real episode runners.

        Returns:
            None. Greedy Q selection, Gumbel actions and sampled communication
            graphs all produce the same training actions, weights and optimizer
            histories across schedules. The two environments have separate seeds.
        """
        for name in ("qmix", "maddpg", "magic"):
            histories = []
            for interval, count in ((1, 3), (100, 1)):
                seed_everything(19)
                with runner_case(name) as (case, runner):
                    args = case.args
                    args.test_interval = interval
                    args.test_nepisode = count
                    args.t_max = 8
                    args.batch_size = 2
                    args.buffer_size = 4
                    runners = []
                    actions = []
                    collect = runner.run

                    def create(args: SimpleNamespace, logger: mock.Mock) -> EpisodeRunner:
                        """Construct the evaluation environment from its actual seed.

                        Args:
                            args: Settings supplied to the runner factory.
                            logger: Shared logger recording test metrics.

                        Returns:
                            The existing training runner or a fresh evaluation runner.
                        """
                        result = runner if not runners else type(runner)(args, logger)
                        runners.append(result)
                        return result

                    def record(test_mode: bool) -> Tuple[EpisodeBatch, List[float]]:
                        """Keep the executed actions before the next collection.

                        Args:
                            test_mode: Whether the training runner was asked to evaluate.

                        Returns:
                            The original batch and returns for real optimization.
                        """
                        self.assertFalse(test_mode)
                        batch, returns = collect(test_mode=test_mode)
                        # One episode per batch. Exclude its bootstrap action and padding.
                        length = int(batch["filled"].sum().item()) - 1
                        actions.append(batch["actions"][:, :length].clone())
                        return batch, returns

                    self.namespace.update(
                        r_REGISTRY={args.runner: create},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                        buffer_REGISTRY=buffer_REGISTRY,
                    )
                    logger = mock.Mock()
                    with mock.patch.object(runner, "run", side_effect=record):
                        self.namespace["run_sequential"](args, logger)
                    self.assertEqual(len(runners), 2)
                    self.assertIsNot(runners[0].env, runners[1].env)
                    self.assertNotEqual(runners[0].worker_seeds, runners[1].worker_seeds)
                    steps = [
                        call.args[2]
                        for call in logger.log_stat.call_args_list
                        if call.args[0] == "test_return_mean"
                    ]
                    self.assertEqual(steps, [2, 4, 6, 8] if interval == 1 else [2, 8])
                    self.assertEqual(len(actions), 4)
                    snapshot = optimizer_snapshot(case)
                    self.assertTrue(any(item["optimizer"]["state"] for item in snapshot.values()))
                    histories.append((actions, snapshot, torch.get_rng_state()))
            assert_nested_equal(self, histories[0], histories[1])

    def test_final_collection_evaluates_after_updates_and_logs_each_window_once(self) -> None:
        """Check exact and overshot budgets with single and staggered parallel episodes.

        Returns:
            None. Collection five coincides with every schedule. Stopping during
            collection seven leaves two collections to report at the actual last step.
            Each evaluation must see both updates from its triggering collection.
        """
        for parallel, stride in ((False, 2), (True, 6)):
            for budget, windows in ((5 * stride, [1, 5]), (7 * stride - 1, [1, 5, 7])):
                with self.subTest(parallel=parallel, budget=budget), runner_case(
                    "qmix",
                    parallel=parallel,
                    runner="parallel" if parallel else "episode",
                    t_max=budget,
                    test_interval=4 * stride,
                    runner_log_interval=4 * stride,
                    log_interval=5 * stride,
                    training_updates_per_collection=2,
                    buffer_size=4,
                ) as (case, runner):
                    args = case.args
                    args.batch_size = runner.batch_size
                    args.test_nepisode = 2 * runner.batch_size
                    logger = runner.logger = mock.Mock()
                    # The parallel fixture maps seeds rooted at zero to worker slots.
                    evaluation = type(runner)(copy.deepcopy(args), logger)
                    self.addCleanup(evaluation.close_env)
                    self.namespace.update(
                        r_REGISTRY={args.runner: mock.Mock(side_effect=[runner, evaluation])},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                        buffer_REGISTRY=buffer_REGISTRY,
                    )
                    updates = []
                    collect = evaluation.run

                    def evaluate(test_mode: bool) -> Tuple[EpisodeBatch, List[float]]:
                        """Record the policy version before the first action in each test batch.

                        Args:
                            test_mode: Whether evaluation actions were requested.

                        Returns:
                            The real evaluation batch and returns for all workers.
                        """
                        self.assertTrue(test_mode)
                        updates.append(case.learner.training_steps)
                        return collect(test_mode=test_mode)

                    with mock.patch.object(evaluation, "run", side_effect=evaluate):
                        self.namespace["run_sequential"](args, logger)
                    self.assertEqual(updates, [2 * n for n in windows for _ in range(2)])
                    metrics = [call.args for call in logger.log_stat.call_args_list]
                    for key in (
                        "return_mean",
                        "normalized_return_mean",
                        "ep_length_mean",
                        "episode_limit_mean",
                        "epsilon",
                        "test_return_mean",
                    ):
                        steps = [t for k, _, t in metrics if k == key]
                        self.assertEqual(steps, [n * stride for n in windows], key)
                    self.assertFalse(runner.train_returns)
                    self.assertFalse(runner.train_lengths)
                    self.assertFalse(runner.train_stats)
                    summaries = [(v, t) for k, v, t in metrics if k == "episode"]
                    expected = [(n * runner.batch_size, n * stride) for n in windows[1:]]
                    self.assertEqual(summaries, expected)
                    self.assertEqual(logger.print_recent_stats.call_count, len(expected))

    def test_aligned_on_policy_rollout_bypasses_replay(self) -> None:
        """Use a real MAPPO collection directly, while retaining one update per collection."""
        with runner_case("mappo", parallel=True, batch_size_run=2) as (case, runner):
            args = case.args
            args.runner = "parallel"
            args.batch_size = args.buffer_size = args.batch_size_run
            args.t_max = 1
            self.namespace.update(
                r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
            )
            with mock.patch.object(case.learner, "train", wraps=case.learner.train) as train:
                self.namespace["run_sequential"](args, mock.Mock())
            self.buffer_factory.assert_not_called()
            self.assertEqual(train.call_count, 1)
            self.assertEqual(train.call_args.args[0].batch_size, args.batch_size_run)

    def test_replay_registry_applies_burn_in_before_the_first_update(self) -> None:
        """Train QMIX with each sampler after two complete two-step episodes.

        Returns:
            None: Both samplers wait for burn-in even with a one-episode batch.
            Only prioritized replay passes importance weights to the learner.
        """
        for prioritized in (False, True):
            with self.subTest(prioritized=prioritized), runner_case("qmix") as (case, runner):
                args = case.args
                args.prioritized_buffer = prioritized
                args.batch_size = 1
                args.buffer_size = args.replay_burn_in_episodes = 2
                args.t_max = 4
                if not prioritized:
                    # Uniform-only presets do not define a priority exponent.
                    del args.prioritized_buffer_alpha
                self.namespace.update(
                    r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                    mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                    le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                    buffer_REGISTRY=buffer_REGISTRY,
                )
                with mock.patch.object(case.learner, "train", wraps=case.learner.train) as train:
                    self.namespace["run_sequential"](args, mock.Mock())
                train.assert_called_once()
                self.assertEqual(train.call_args.args[1], 4)
                self.assertEqual("per_weights" in train.call_args.kwargs, prioritized)

    def test_on_policy_updates_wait_for_fresh_episodes(self) -> None:
        """Check the update cadence with smaller collections than the learning batch.

        Returns:
            None. Four two-step episodes must yield exactly two updates. Inspect the
            actual policy parameters after training with a spare replay slot.
        """
        for name in (
            "happo", "mat_dec", "commformer", "ia2c", "maa2c", "coma", "magic",
            "eoi", "ippo", "mappo", "ia2c_ns", "maa2c_ns", "coma_ns",
        ):
            with self.subTest(algorithm=name), runner_case(
                name, parallel=True, batch_size_run=1
            ) as (case, runner):
                args = case.args
                args.runner = "parallel"
                args.t_max = 8
                args.batch_size = 2
                args.buffer_size = 3
                params = policy_parameters(case)
                before = [parameter.detach().clone() for parameter in params]
                self.namespace.update(
                    r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                    mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                    le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                    explorer_REGISTRY={args.explorer: mock.Mock(return_value=case.explorer)},
                    buffer_REGISTRY=buffer_REGISTRY,
                )
                with mock.patch.object(case.learner, "train", wraps=case.learner.train) as train:
                    self.namespace["run_sequential"](args, mock.Mock())
                self.assertEqual([call.args[1] for call in train.call_args_list], [4, 8])
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, params)))
                self.assertTrue(all(torch.isfinite(p).all() for p in params))

    def test_parallel_target_clocks_resume_with_repeated_updates(self) -> None:
        """Run QMIX with two different-length episodes and two replay updates per collection.

        Returns:
            None. Six collections span a checkpoint after the third. The runner
            supplies episode counts 0, 2, 4, 6, 8, 10 twice each. A hard interval
            of three episodes is first crossed at four and then at eight. The
            other clock counts all twelve optimizer updates, excluding evaluation.
        """
        for unit, expected in (("episodes", [5, 9]), ("learner_updates", [3, 6, 9, 12])):
            with self.subTest(unit=unit), tempfile.TemporaryDirectory() as root:
                copies: List[int] = []
                for resume in (False, True):
                    with runner_case(
                        "qmix",
                        parallel=True,
                        runner="parallel",
                        batch_size=2,
                        buffer_size=6,
                        training_updates_per_collection=2,
                        target_update_interval_or_tau=3,
                        target_update_unit=unit,
                        save_model=True,
                        save_replay_buffer=True,
                    ) as (case, runner):
                        args = case.args
                        args.results_path = root
                        args.t_max = 36 if resume else 18
                        args.test_interval = 1
                        if resume:
                            args.checkpoint_path = str(Path(root) / "models")
                        self.namespace.update(
                            r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                            mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                            le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                            buffer_REGISTRY=buffer_REGISTRY,
                        )
                        learner = case.learner
                        copy_targets = learner._update_targets_hard

                        def record_copy() -> None:
                            """Record each hard copy at its exact update boundary.

                            Returns:
                                None. The real copy runs before its update number is recorded.
                            """
                            copy_targets()
                            copies.append(learner.training_steps)

                        with mock.patch.object(learner, "_update_targets_hard", record_copy):
                            self.namespace["run_sequential"](args, mock.Mock())
                        self.assertEqual(learner.training_steps, 12 if resume else 6)
                        self.assertTrue(all(torch.isfinite(p).all() for p in learner.params))
                self.assertEqual(copies, expected)

    def test_coma_resume_preserves_partial_replay_and_schedule_clocks(self) -> None:
        """Save before an update and combine restored episodes with a new collection.

        Returns:
            None. The episode and environment-step schedules continue from their
            own counters. Periodic evaluation contributes to neither clock.
        """
        for name, parallel in (("coma", False), ("coma_ns", True)):
            for unit in ("episodes", "env_steps"):
                with self.subTest(name=name, unit=unit), tempfile.TemporaryDirectory() as root:
                    width = 2 if parallel else 1
                    # The parallel contract workers finish at steps two and four.
                    steps = 6 if parallel else 2
                    for resume in (False, True):
                        with runner_case(
                            name,
                            parallel=parallel,
                            epsilon_start=0.8 if resume else 0.5,
                            epsilon_finish=0.1,
                            epsilon_anneal_time=20,
                            epsilon_anneal_unit=unit,
                            batch_size=2 * width,
                            buffer_size=2 * width,
                            save_model=True,
                            save_replay_buffer=True,
                        ) as (case, runner):
                            args = case.args
                            args.runner = "parallel" if parallel else "episode"
                            args.results_path = root
                            args.t_max = steps + 1 if resume else 1
                            if resume:
                                args.checkpoint_path = str(Path(root) / "models")
                            self.namespace.update(
                                r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                                mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                                le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                                buffer_REGISTRY=buffer_REGISTRY,
                            )
                            with mock.patch.object(
                                case.learner, "train", wraps=case.learner.train
                            ) as train:
                                self.namespace["run_sequential"](args, mock.Mock())
                            count = 2 * width if resume else width
                            self.assertEqual(case.mac.coma_exploration.episodes, count)
                            if not resume:
                                train.assert_not_called()
                                continue
                            train.assert_called_once()
                            sample, t_env, episode_num = train.call_args.args
                            self.assertEqual((t_env, episode_num), (2 * steps, width))
                            # Changing the endpoints affects only new collections.
                            if unit == "episodes":
                                expected = [0.5 - 0.4 * i / 20 for i in range(width)]
                                expected.extend(0.8 - 0.7 * i / 20 for i in range(width, count))
                            else:
                                expected = [0.5] * width + [0.8 - 0.7 * steps / 20] * width
                            torch.testing.assert_close(
                                sample["coma_epsilon"][:, 0], torch.tensor(expected)
                            )
                            self.assertTrue(np.isfinite(case.learner.logger.stats["coma_loss"]))

    def test_disk_replay_cleanup_on_failed_update(self) -> None:
        """Tear down disk files and stop read-ahead even when the learner raises."""
        with tempfile.TemporaryDirectory() as parent, runner_case("qmix") as (case, runner):
            args = case.args
            args.t_max = 1
            args.batch_size = args.buffer_size = 1
            args.replay_storage = "disk"
            args.replay_storage_path = parent
            args.replay_compression = "zlib"
            self.namespace.update(
                r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                buffer_REGISTRY=buffer_REGISTRY,
            )
            with mock.patch.object(case.learner, "train", side_effect=RuntimeError("test update")):
                with self.assertRaisesRegex(RuntimeError, "test update"):
                    self.namespace["run_sequential"](args, mock.Mock())
            self.assertEqual(list(Path(parent).iterdir()), [])

    def test_standalone_modes_check_the_live_rollout_before_loading(self) -> None:
        """Reject an oversized two-worker rollout before model I/O or recording.

        Returns:
            None. Each worker needs 0.75 MiB including the bootstrap observation.
            Only trajectory export adds two 64 KiB copy buffers, shared by both
            workers. No replay is constructed and both workers close on failure.
        """
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "12").mkdir()
            for mode in ("evaluate", "save_replay", "save_video"):
                with self.subTest(mode=mode), runner_case("qmix", parallel=True) as pair:
                    case, runner = pair
                    args = case.args
                    args.runner = "parallel"
                    args.checkpoint_path = directory
                    args.results_path = directory
                    args.image_memory_limit_mib = 1
                    args.evaluate = mode == "evaluate"
                    args.save_replay = mode == "save_replay"
                    args.save_video = mode == "save_video"
                    runner.episode_limit = 31
                    runner.env_info.update(
                        episode_limit=runner.episode_limit,
                        image_layout="pixels",
                        obs_shape=(3, 64, 64),
                        state_shape=(2, 3, 64, 64),
                    )
                    self.namespace.update(
                        r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                    )
                    with mock.patch.object(
                        case.learner,
                        "load_models",
                        side_effect=AssertionError("Oversized rollout reached checkpoint loading"),
                    ):
                        with self.assertRaises(ValueError) as caught:
                            self.namespace["run_sequential"](args, mock.Mock())
                    required = "1.62" if mode == "save_replay" else "1.50"
                    self.assertIn(f"{required} MiB required", str(caught.exception))
                    self.assertIn("batch_size_run=1", str(caught.exception))
                    self.assertNotIn("buffer_size=", str(caught.exception))
                    self.buffer_factory.assert_not_called()
                    self.assertIsNone(runner.batch)
                    self.assertTrue(runner._closed)

    def test_input_mismatch_stops_resume_evaluation_and_recording(self) -> None:
        """Check model settings independently of episode replay in every load mode.

        Returns:
            None. No tensors, replay or episodes are consumed after an input mismatch.
            The runner still closes on failure.
        """
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory) / "models"
            step = models / "12"
            step.mkdir(parents=True)
            with runner_case("qmix", obs_agent_id=True) as (source, _):
                train_case(source)
                source.learner.save_models(str(step))
            (step / "episodes.txt").write_text("6", encoding="ascii")

            for mode in ("model", "replay", "evaluate", "save_replay", "save_video"):
                with self.subTest(mode=mode), runner_case("qmix", obs_agent_id=False) as pair:
                    case, runner = pair
                    args = case.args
                    args.results_path = directory
                    args.checkpoint_path = str(models)
                    args.save_replay_buffer = mode == "replay"
                    args.evaluate = mode == "evaluate"
                    args.save_replay = mode == "save_replay"
                    args.save_video = mode == "save_video"
                    self.namespace.update(
                        r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                        buffer_REGISTRY=buffer_REGISTRY,
                    )
                    with mock.patch.object(runner, "run") as collect:
                        with mock.patch.object(torch, "load", wraps=torch.load) as read:
                            with self.assertRaisesRegex(ValueError, "obs_agent_id"):
                                self.namespace["run_sequential"](args, mock.Mock())
                            read.assert_not_called()
                        collect.assert_not_called()
                    self.assertTrue(runner._closed)

    def test_resume_requires_budget_beyond_the_selected_checkpoint(self) -> None:
        """Check the latest, nearest and previously selected checkpoint steps.

        Returns:
            None. Reject an exhausted budget before reading training state, creating
            workers or replay, reopening W&B, or reporting a training duration.
        """
        with tempfile.TemporaryDirectory() as root:
            # Leave out episodes.txt so a late check would fail with a file error.
            for step in (80, 100, 120):
                (Path(root) / str(step)).mkdir()
            args = small_args("qmix", checkpoint_path=root)
            args.wandb.update(enable=True, resume=True)
            runner_factory = mock.Mock()
            learner_factory = mock.Mock()
            self.namespace.update(
                r_REGISTRY={args.runner: runner_factory},
                le_REGISTRY={args.learner: learner_factory},
            )
            logger = mock.Mock()
            resume = mock.Mock()
            for requested, budget, pinned, selected in (
                (0, 120, None, 120),
                (96, 98, None, 100),
                (0, 79, str(Path(root) / "80"), 80),
            ):
                with self.subTest(requested=requested, budget=budget, pinned=pinned):
                    args.load_step = requested
                    args.t_max = budget
                    message = f"checkpoint step {selected}.*t_max={budget}.*evaluate=True"
                    with self.assertRaisesRegex(ValueError, message):
                        self.namespace["run_sequential"](
                            args,
                            logger,
                            model_path=pinned,
                            resume_wandb=resume,
                        )
            runner_factory.assert_not_called()
            self.buffer_factory.assert_not_called()
            learner_factory.assert_not_called()
            resume.assert_not_called()
            logger.log_stat.assert_not_called()

    def test_wandb_resume_required_only_for_training(self) -> None:
        """Validate the W&B resume flag before creating any training resources.

        Returns:
            None. Standalone evaluation modes can keep W&B resume disabled.
        """
        with runner_case("qmix") as (case, runner):
            args = case.args
            args.checkpoint_path = "unused"
            args.wandb.update(enable=True, resume=False)
            factory = mock.Mock(return_value=runner)
            self.namespace.update(
                r_REGISTRY={args.runner: factory},
                le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
            )
            with self.assertRaisesRegex(ValueError, "wandb.resume=True"):
                self.namespace["run_sequential"](args, mock.Mock())
            factory.assert_not_called()
            self.buffer_factory.assert_not_called()
            for flag in ("evaluate", "save_video", "save_replay"):
                with self.subTest(flag=flag), mock.patch.object(args, flag, True):
                    validate_algorithm_config(args)
            args.wandb["enable"] = False
            validate_algorithm_config(args)

    def test_wandb_resume_waits_for_local_restoration(self) -> None:
        """Exercise the entry point with real QMIX checkpoint validation and an in-memory SDK.

        Returns:
            None. A task or model mismatch leaves the saved run untouched. After restoration,
            the first rollout belongs to that run. Only success prints a final summary
            and reports the cumulative training episode count.
        """
        with tempfile.TemporaryDirectory() as root:
            models = Path(root) / "models"
            step = models / "12"
            step.mkdir(parents=True)
            with runner_case("qmix", obs_agent_id=True) as (source, _):
                source.args.env_args["key"] = "fixture"
                train_case(source)
                source.learner.save_models(str(step))
            (step / "episodes.txt").write_text("6", encoding="ascii")
            WandbCheckpoint("original", "marl", "team", 12).save(str(step))

            sdk = mock.Mock(run=None)
            sdk.Api.return_value.run.return_value.lastHistoryStep = 12
            resumed = sdk.init.return_value
            resumed.id = "original"
            resumed.entity = "team"
            resumed.project = "marl"
            resumed.resumed = True
            resumed.step = 13
            sdk_draws: List[Tuple[float, float, float]] = []

            def open_history(*, timeout: int) -> mock.Mock:
                """Simulate a history lookup that consumes training randomness.

                Args:
                    timeout: The logger's SDK timeout in seconds.

                Returns:
                    The in-memory API client reporting the last committed step.
                """
                sdk_draws.append((random.random(), np.random.random(), torch.rand(()).item()))
                return sdk.Api.return_value

            sdk.Api.side_effect = open_history
            modules = {
                "sacred": ModuleType("sacred"),
                "sacred.observers": SimpleNamespace(FileStorageObserver=SimpleNamespace),
                "wandb": sdk,
            }
            outcomes = {
                "model": self.assertRaisesRegex(ValueError, "obs_agent_id"),
                "task": self.assertRaisesRegex(ValueError, "env_args.key"),
                "replay": self.assertRaisesRegex(FileNotFoundError, "replay_buffer.npz"),
                "rollout": self.assertRaisesRegex(RuntimeError, "rollout failed"),
                "success": nullcontext(),
            }
            for phase, outcome in outcomes.items():
                with self.subTest(phase=phase), runner_case(
                    "qmix", obs_agent_id=phase != "model"
                ) as (case, runner):
                    sdk.reset_mock()
                    args = case.args
                    args.checkpoint_path = str(models)
                    args.save_replay_buffer = phase == "replay"
                    args.env_args["key"] = "different" if phase == "task" else "fixture"
                    args.seed = 7
                    args.t_max = 14
                    args.wandb.update(enable=True, resume=True)
                    self.namespace.update(
                        r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                        buffer_REGISTRY=buffer_REGISTRY,
                    )
                    sacred = mock.Mock(observers=[SimpleNamespace(dir=root)], info={})
                    console_logger, output = checkpoint_console()
                    with mock.patch.object(runner, "run", wraps=runner.run) as collect:
                        if phase == "rollout":
                            collect.side_effect = RuntimeError("rollout failed")
                        with mock.patch.dict(sys.modules, modules), mock.patch.dict(
                            os.environ, WANDB_MODE="online", WANDB_RUN_ID=""
                        ), outcome:
                            self.namespace["run"](sacred, vars(args).copy(), console_logger)

                    self.assertTrue(runner._closed)
                    summaries = output.getvalue().count("Recent Stats")
                    self.assertEqual(summaries, 1 if phase == "success" else 0)
                    if phase in ("model", "task", "replay"):
                        collect.assert_not_called()
                        sdk.Api.assert_not_called()
                        sdk.init.assert_not_called()
                        resumed.finish.assert_not_called()
                    else:
                        sdk.Api.return_value.run.assert_called_once_with("team/marl/original")
                        sdk.init.assert_called_once()
                        self.assertEqual(sdk.init.call_args.kwargs["resume"], "must")
                        self.assertEqual(sdk.init.call_args.kwargs["id"], "original")
                        resumed.finish.assert_called_once_with(exit_code=int(phase == "rollout"))
                        if phase == "rollout":
                            # The first rollout raised before consuming any draws.
                            actual = (random.random(), np.random.random(), torch.rand(()).item())
                            self.assertEqual(actual, sdk_draws[-1])
                        else:
                            self.assertEqual(resumed.log.call_args.kwargs["step"], 14)
                            resumed.log.assert_any_call({"episode": 7.0}, step=14)
                            self.assertIn("t_env: 14", output.getvalue())

    def test_wandb_identity_is_published_with_model(self) -> None:
        """Save real QMIX weights alongside the resolved identity of the SDK run.

        Returns:
            None. Identity is present in staging before publication. The single
            training episode produces one summary and reaches the owned W&B run.
        """
        with tempfile.TemporaryDirectory() as root, runner_case("qmix") as (case, runner):
            args = case.args
            args.t_max = 2
            args.results_path = root
            args.save_model = True
            args.wandb.update(enable=True, resume=False)
            self.namespace.update(
                r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                buffer_REGISTRY=buffer_REGISTRY,
            )
            sdk = ModuleType("wandb")
            sdk.run = SimpleNamespace(
                id="parent", entity="team", project="marl", log=mock.Mock(), finish=mock.Mock(),
            )
            run = SimpleNamespace(
                id="abc", entity="team", project="marl", log=mock.Mock(), finish=mock.Mock(),
            )
            sdk.init = mock.Mock(return_value=run)
            sdk.log = sdk.run.log
            console_logger, output = checkpoint_console()
            logger = Logger(console_logger)
            with mock.patch.dict(sys.modules, {"wandb": sdk}):
                with mock.patch.dict(os.environ, WANDB_MODE="offline", WANDB_RUN_ID=""):
                    logger.setup_wandb(args, {}, "map", root)
            self.addCleanup(logger.finish_wandb)
            save = logger.save_wandb_checkpoint
            final = Path(root) / "models" / "2"

            def save_in_staging(path: str, step: int) -> None:
                """Verify both writers use the same private checkpoint directory.

                Args:
                    path: Existing staging directory.
                    step: Actual runner step after collection.

                Returns:
                    None. Writes through the real optional metadata writer.
                """
                self.assertFalse(final.exists())
                self.assertTrue((Path(path) / "checkpoint_metadata.json").is_file())
                save(path, step)

            with mock.patch.object(logger, "save_wandb_checkpoint", save_in_staging):
                self.namespace["run_sequential"](args, logger)
            self.assertEqual(output.getvalue().count("Recent Stats"), 1)
            self.assertIn("t_env: 2", output.getvalue())
            run.log.assert_any_call({"episode": 1.0}, step=2)
            sdk.run.log.assert_not_called()
            sdk.run.finish.assert_not_called()
            self.assertEqual(
                json.loads((final / "wandb.json").read_text(encoding="utf-8")),
                {"id": "abc", "project": "marl", "entity": "team", "t_env": 2},
            )

    def test_full_resume_continues_periodic_evaluation(self) -> None:
        """Compare evaluation draws and clocks at two different restart boundaries.

        Returns:
            None. A restart from 4 must wait until 8. Its first save at 6 must
            still carry the state from 2. Compare that second restart with
            uninterrupted QMIX and both MAVEN passes, including the final test.
        """
        for name in ("qmix", "maven"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                histories = []
                training = []
                for restart in (0, 4, 6):
                    seed_everything(73 if restart else 19)
                    with runner_case(
                        name,
                        evaluation_epsilon=1.0,
                        evaluate_uniform_skills=name == "maven",
                        bandit_update_epochs=1,
                        bandit_batch_size=2,
                        batch_size=2,
                        buffer_size=5,
                        test_interval=6,
                        t_max=16,
                        save_model=restart != 6,
                        save_model_interval=2,
                        save_replay_buffer=True,
                    ) as (case, runner):
                        args = case.args
                        args.results_path = str(Path(root) / str(restart))
                        if restart:
                            previous = 0 if restart == 4 else 4
                            args.checkpoint_path = str(Path(root) / str(previous) / "models")
                            args.load_step = restart
                            args.env_args["seed"] = 37
                        history = []

                        def create(args: SimpleNamespace, logger: mock.Mock) -> EpisodeRunner:
                            """Instrument real evaluation runners with independent reset draws.

                            Args:
                                args: Live training options or one evaluation pass's copy.
                                logger: Shared logger for this invocation.

                            Returns:
                                The training fixture or a separate evaluation runner.
                            """
                            if args is case.args:
                                return runner
                            test = type(runner)(args, logger)
                            test.env.np_random = np.random.default_rng(args.seed)
                            collect = test.run
                            # Construction can also depend on global generators.
                            setup_draws = (
                                random.random(),
                                float(np.random.random()),
                                torch.rand(1),
                            )

                            def record(
                                test_mode: bool,
                                uniform_skills: bool = False,
                            ) -> Tuple[EpisodeBatch, List[float]]:
                                """Sample all evaluation streams before running the policy.

                                Args:
                                    test_mode: Must select evaluation.
                                    uniform_skills: Whether MAVEN uses uniform sampling.

                                Returns:
                                    The original rollout batch and returns.
                                """
                                self.assertTrue(test_mode)
                                draws = (
                                    random.random(),
                                    float(np.random.random()),
                                    torch.rand(3),
                                    float(test.env.np_random.random()),
                                )
                                batch, returns = collect(test_mode, uniform_skills=uniform_skills)
                                history.append(
                                    (
                                        test.t_env,
                                        uniform_skills,
                                        test.env.seed,
                                        setup_draws,
                                        draws,
                                        batch["actions"].clone(),
                                    ),
                                )
                                return batch, returns

                            test.run = record
                            return test

                        self.namespace.update(
                            r_REGISTRY={args.runner: create},
                            mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                            le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                            explorer_REGISTRY={
                                args.explorer: mock.Mock(return_value=case.explorer),
                            },
                            buffer_REGISTRY=buffer_REGISTRY,
                        )
                        self.namespace["run_sequential"](args, mock.Mock())
                        histories.append(history)
                        training.append((optimizer_snapshot(case), torch.get_rng_state()))

                modes = (False, True) if name == "maven" else (False,)
                self.assertEqual(
                    [(item[0], item[1]) for item in histories[0]],
                    [(step, mode) for step in (2, 8, 14, 16) for mode in modes],
                )
                for resumed, updates in zip(histories[1:], training[1:]):
                    assert_nested_equal(self, resumed, histories[0][len(modes) :])
                    assert_nested_equal(self, updates, training[0])

    def test_parallel_evaluation_restore_precedes_wandb_and_rollout(self) -> None:
        """Check malformed reporting windows, evaluation clocks and worker streams.

        Returns:
            None. A damaged full checkpoint cannot reopen W&B or run an episode.
            A valid resume measures changed intervals from each saved clock.
        """
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "models" / "6" / "replay_buffer.npz"
            phases = ("save", "clock", "summary", "loss", "window", "workers", "policy", "resume")
            for phase in phases:
                with self.subTest(phase=phase), runner_case(
                    "qmix",
                    parallel=True,
                    runner="parallel",
                    batch_size=2,
                    buffer_size=4,
                    save_model=phase == "save",
                    save_replay_buffer=True,
                ) as (case, runner), runner_case("qmix", parallel=True) as (_, tester):
                    args = case.args
                    args.results_path = root
                    args.t_max = 6 if phase == "save" else 24
                    args.test_interval = 100 if phase == "save" else 12
                    if phase == "resume":
                        args.save_model = True
                        args.save_model_interval = 12
                        args.runner_log_interval = 12
                        args.learner_log_interval = 12
                        args.log_interval = 12
                    logger = runner.logger = tester.logger = case.learner.logger = mock.Mock()
                    self.namespace.update(
                        r_REGISTRY={args.runner: mock.Mock(side_effect=[runner, tester])},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                        buffer_REGISTRY=buffer_REGISTRY,
                    )
                    if phase == "save":
                        self.namespace["run_sequential"](args, logger)
                        with np.load(path, allow_pickle=False) as archive:
                            original = dict(archive)
                        continue

                    args.checkpoint_path = str(path.parent.parent)
                    metadata = json.loads(original["metadata"].item())
                    state = metadata["evaluation"]
                    self.assertEqual(state["last_step"], 6)
                    self.assertEqual(len(state["ordinary"]["collection"]["workers"]), 2)
                    if phase == "clock":
                        state["last_step"] = 7
                    elif phase == "summary":
                        metadata["reporting"]["summary"] = True
                    elif phase == "loss":
                        metadata["reporting"]["learners"]["learner"] = 7
                    elif phase == "window":
                        # Step 6 was a final report. No pending episodes can remain.
                        metadata["reporting"].update(returns=[1.0, 1.0], lengths=[2, 4])
                    elif phase == "workers":
                        state["ordinary"]["collection"]["workers"].pop()
                    elif phase == "policy":
                        del state["ordinary"]["policy"]["cpu"]
                    contents = dict(original, metadata=np.asarray(json.dumps(metadata)))
                    np.savez(path, **contents)

                    resume = mock.Mock()
                    if phase == "resume":
                        self.namespace["run_sequential"](args, logger, resume_wandb=resume)
                        resume.assert_called_once_with()
                        metrics = [call.args for call in logger.log_stat.call_args_list]
                        for name in ("test_return_mean", "return_mean", "episode"):
                            self.assertEqual([t for k, _, t in metrics if k == name], [18, 24])
                        self.assertEqual([t for k, _, t in metrics if k == "loss"], [18])
                        saves = sorted(int(p.name) for p in path.parent.parent.iterdir())
                        self.assertEqual(saves, [6, 18, 24])
                    else:
                        with mock.patch.object(runner, "run") as collect:
                            error = "evaluation|worker|random|reporting"
                            with self.assertRaisesRegex(ValueError, error):
                                self.namespace["run_sequential"](args, logger, resume_wandb=resume)
                            collect.assert_not_called()
                        resume.assert_not_called()
                    self.assertTrue(runner._closed)
                    if phase in ("workers", "policy", "resume"):
                        self.assertTrue(tester._closed)

    def test_full_resume_restores_all_learner_reporting_clocks(self) -> None:
        """Check HAPPO agent identity and EMC's separate curiosity clock.

        Returns:
            None. Each learner recovers its own last step even after reordering.
            A missing clock invalidates the entire report before any mutation.
        """
        from pymarlzooplus.utils.runtime.training_progress import TrainingProgress

        for name in ("happo", "emc"):
            with self.subTest(name=name), runner_case(name) as (case, runner):
                learner = case.learner
                if name == "happo":
                    sources = list(learner.learners)
                else:
                    sources = [learner, learner.vdn_learner]
                runner.t_env = runner.log_train_stats_t = 12
                progress = TrainingProgress(case.args.learner, learner)
                for index, source in enumerate(sources):
                    source.log_stats_t = 2 * (index + 1)
                saved = json.loads(json.dumps(progress.capture(runner)))
                if name == "happo":
                    learner.learners.reverse()
                for source in sources:
                    source.log_stats_t = -1
                resumed = TrainingProgress(case.args.learner, learner)
                with self.assertRaisesRegex(ValueError, "reporting"):
                    resumed.restore(dict(saved, learners={}), runner)
                self.assertTrue(all(source.log_stats_t == -1 for source in sources))
                resumed.restore(saved, runner)
                for index, source in enumerate(sources):
                    self.assertEqual(source.log_stats_t, 2 * (index + 1))

    def test_full_resume_preserves_training_reports_and_save_intervals(self) -> None:
        """Compare every new QMIX scalar and save against uninterrupted training.

        Returns:
            None. Restart before learning, during a partially filled reporting
            window and just after a loss report. Parallel workers finish at
            different steps, so the step count alone cannot recover their returns.
            Restore previous console values without emitting any of them again.
        """
        for parallel, stride in ((False, 2), (True, 6)):
            with self.subTest(parallel=parallel), tempfile.TemporaryDirectory() as root:
                for restart in (0, stride, 3 * stride, 5 * stride):
                    seed_everything(73 if restart else 19)
                    with runner_case(
                        "qmix",
                        parallel=parallel,
                        runner="parallel" if parallel else "episode",
                        batch_size=4 if parallel else 2,
                        buffer_size=8,
                        save_model=True,
                        save_replay_buffer=True,
                        save_model_interval=2 * stride,
                        log_interval=3 * stride,
                        runner_log_interval=3 * stride,
                        learner_log_interval=3 * stride,
                        test_interval=3 * stride,
                        t_max=11 * stride,
                    ) as (case, runner):
                        args = case.args
                        args.results_path = str(Path(root) / str(restart))
                        if restart:
                            args.checkpoint_path = str(Path(root) / "0" / "models")
                            args.load_step = restart
                        console, _ = checkpoint_console()
                        logger = mock.Mock(wraps=Logger(console))
                        runner.logger = case.learner.logger = logger
                        if not parallel:
                            step = runner.env.step

                            def scored_step(
                                actions: torch.Tensor,
                            ) -> Tuple[float, bool, Dict[str, Any]]:
                                """Give each two-step training episode a distinct return.

                                Args:
                                    actions: Joint action for the real fixture environment.

                                Returns:
                                    Half the completion step, the done flag and terminal
                                    metrics including a NumPy scalar for the same score.
                                """
                                _, done, info = step(actions)
                                score = runner.t_env + stride
                                info["score"] = np.float32(score)
                                return score / 2, done, info

                            runner.env.step = scored_step

                        evaluation = type(runner)(copy.deepcopy(args), logger)
                        self.addCleanup(evaluation.close_env)
                        self.namespace.update(
                            r_REGISTRY={args.runner: mock.Mock(side_effect=[runner, evaluation])},
                            mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                            le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                            buffer_REGISTRY=buffer_REGISTRY,
                        )
                        self.namespace["run_sequential"](args, logger)
                        models = Path(args.results_path) / "models"
                        saves = sorted(int(path.name) for path in models.iterdir())
                        if restart:
                            logger.restore_console_history.assert_called_once()
                            previous = logger.restore_console_history.call_args.args[0]
                            self.assertIn("return_mean", previous)
                            self.assertNotIn("episode", previous)
                        # Wall time belongs to this invocation. Compare metrics by name
                        # because environment info dictionaries need no fixed key order.
                        metrics = [call.args for call in logger.log_stat.call_args_list]
                        history = sorted(
                            (key, t, float(value))
                            for key, value, t in metrics
                            if key != "training_time_seconds"
                        )
                        if not restart:
                            baseline = history
                            checkpoints = [i * stride for i in (1, 3, 5, 7, 9, 11)]
                            self.assertEqual(
                                [t for key, t, _ in history if key == "episode"],
                                [i * stride for i in (3, 6, 9, 11)],
                            )
                            if not parallel:
                                self.assertIn(("return_mean", 8, 6.0), history)
                                self.assertIn(("score_mean", 8, 6.0), history)
                                self.assertIn(("return_std", 8, np.std([4, 6, 8])), history)
                            self.assertEqual(
                                [t for key, t, _ in history if key == "loss"],
                                [i * stride for i in (2, 5, 8, 11)],
                            )
                        self.assertEqual(saves, [t for t in checkpoints if t > restart])
                        self.assertEqual(history, [row for row in baseline if row[1] > restart])
                        self.assertEqual(
                            logger.print_recent_stats.call_count,
                            sum(key == "episode" for key, _, _ in history),
                        )

    def test_full_resume_reproduces_uninterrupted_updates(self) -> None:
        """Restart QMIX from the middle of a completed run with a different seed.

        Returns:
            None. Both replay samplers reproduce the same policy parameters,
            mixer weights, Adam history and next policy draws after two updates.
        """
        for prioritized in (False, True):
            with self.subTest(prioritized=prioritized), tempfile.TemporaryDirectory() as root:
                histories = []
                for resume in (False, True):
                    seed_everything(73 if resume else 19)
                    with runner_case("qmix", prioritized_buffer=prioritized) as (case, runner):
                        args = case.args
                        args.t_max = 8
                        args.batch_size = 2
                        args.buffer_size = 5
                        args.results_path = root
                        args.save_model = not resume
                        args.save_replay_buffer = True
                        args.save_model_interval = 2
                        if resume:
                            args.checkpoint_path = str(Path(root) / "models")
                            args.load_step = 4
                        self.namespace.update(
                            r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                            mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                            le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                            buffer_REGISTRY=buffer_REGISTRY,
                        )
                        self.namespace["run_sequential"](args, mock.Mock())
                        self.assertEqual(case.learner.training_steps, 3)
                        histories.append((optimizer_snapshot(case), torch.get_rng_state()))
                assert_nested_equal(self, histories[0], histories[1])

    def test_checkpoint_resumes_training_with_saved_episodes(self) -> None:
        """Train a real QMIX learner on the first new episode after a checkpoint.

        Returns:
            None. A batch of two requires one episode from each invocation. Loading
            the old episode also keeps its position when saving the next checkpoint.
        """
        with tempfile.TemporaryDirectory() as directory:
            for step in (2, 4):
                with self.subTest(step=step), runner_case("qmix") as (case, runner):
                    args = case.args
                    args.t_max = step
                    args.batch_size = 2
                    args.buffer_size = 5
                    args.results_path = directory
                    args.save_model = True
                    args.save_replay_buffer = True
                    if step == 4:
                        args.checkpoint_path = str(Path(directory) / "models")
                    self.namespace.update(
                        r_REGISTRY={args.runner: mock.Mock(return_value=runner)},
                        mac_REGISTRY={args.mac: mock.Mock(return_value=case.mac)},
                        le_REGISTRY={args.learner: mock.Mock(return_value=case.learner)},
                        buffer_REGISTRY=buffer_REGISTRY,
                    )
                    with mock.patch.object(
                        case.learner, "train", wraps=case.learner.train
                    ) as train:
                        self.namespace["run_sequential"](args, mock.Mock())
                    self.assertEqual(train.call_count, int(step == 4))
                    checkpoint = Path(directory) / "models" / str(step)
                    self.assertTrue((checkpoint / "checkpoint_metadata.json").is_file())
                    self.assertTrue((checkpoint / "replay_buffer.npz").is_file())
                    self.assertEqual((checkpoint / "episodes.txt").read_text(), str(step // 2))

    def test_video_only_and_combined_recording(self) -> None:
        """Exercise video-triggered evaluation, including uneven parallel episode lengths.

        Returns:
            None. The single runner produces only video and parallel workers produce both.
        """
        self.check_checkpoint_evaluation(False, 1, requested=2, expected=2, video=True)
        self.check_checkpoint_evaluation(True, 2, requested=4, expected=4, replay=True, video=True)

    def test_time_limit_trajectory_has_one_truncation(self) -> None:
        """Keep final observations but exclude bootstrap actions and padding after a timeout.

        Returns:
            None. Compare saved arrays with step counts and the original worker seeds.
        """
        with tempfile.TemporaryDirectory() as directory:
            with runner_case("qmix", parallel=True, time_limit=True) as (case, runner):
                case.args.results_path = directory
                case.args.save_replay = True
                self.namespace["evaluate_sequential"](case.args, runner)
                for worker, length in enumerate((2, 4)):
                    path = Path(directory) / "replays" / f"episode_{worker + 1:06d}.npz"
                    with np.load(path, allow_pickle=False) as data:
                        self.assertEqual(data["worker_seed"], runner.worker_seeds[worker])
                        self.assertEqual(len(data["actions"]), length)
                        self.assertEqual(len(data["avail_actions"]), length + 1)
                        self.assertEqual(data["obs"][-1, 0, 0], length)
                        self.assertEqual(data["state"][-1, 0], length)
                        self.assertFalse(data["terminated"].any())
                        self.assertTrue(data["truncated"][-1].item())
                        self.assertEqual(data["truncated"].sum(), 1)
                self.assertFalse((Path(directory) / "videos").exists())

    def test_episode_runner_evaluates_requested_episodes(self) -> None:
        """Keep the one-environment evaluation budget and checkpoint behavior unchanged.

        Returns:
            None: Three requested episodes produce three complete rollouts and one summary.
        """
        self.check_checkpoint_evaluation(False, 1, requested=3, expected=3)

    def test_invalid_evaluation_counts_fail_before_rounding(self) -> None:
        """Check that the minimum batch rule only applies to positive requests.

        Returns:
            None. Neither the requested nor the effective metadata is rewritten
            for an invalid count, even when the runner has many workers.
        """
        for requested in (-1, 0, False, 1.5):
            settings = {"test_nepisode": requested, "batch_size_run": 16}
            with self.subTest(requested=requested):
                with self.assertRaisesRegex(ValueError, "test_nepisode"):
                    self.namespace["args_sanity_check"](settings, mock.Mock())
                self.assertEqual(settings, {"test_nepisode": requested, "batch_size_run": 16})

    def test_parallel_runner_counts_episodes_and_preserves_normalization(self) -> None:
        """Count complete batches after the existing minimum and floor normalization.

        Returns:
            None: Four workers collect eight episodes for a budget of eight, four for
            a request below one batch, and eight for a nondivisible request of ten.
        """
        for requested, expected in ((8, 8), (1, 4), (10, 8)):
            with self.subTest(requested=requested, expected=expected):
                self.check_checkpoint_evaluation(True, 4, requested, expected)

    def test_replay_only_uses_the_same_parallel_evaluation_budget(self) -> None:
        """Enter checkpoint evaluation through save_replay with evaluate disabled.

        Returns:
            None: Collects eight episodes and requests replay saving once before releasing workers.
        """
        self.check_checkpoint_evaluation(True, 4, requested=8, expected=8, replay=True)


if __name__ == "__main__":
    unittest.main()
