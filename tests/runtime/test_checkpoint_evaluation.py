from __future__ import annotations

import ast
import copy
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple
from unittest import mock

import torch

from pymarlzooplus.utils.config_utils import validate_algorithm_config
from pymarlzooplus.utils.exploration_utils import make_explorer_hooks
from pymarlzooplus.utils.time_utils import time_left, time_str
from pymarlzooplus.utils.torch_utils import to_cuda
from pymarlzooplus.utils.training_utils import build_episode_scheme
from tests.helpers.component_helpers import ROOT, seed_everything, train_case
from tests.components.test_prioritized_replay import buffers, per_buffers
from tests.runners.test_runners import runner_case

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class TestCheckpointEvaluation(unittest.TestCase):
    """Count real completed episodes after restoring a QMIX checkpoint through orchestration."""

    def setUp(self) -> None:
        """Load production orchestration independently of optional plotting dependencies.

        Returns:
            None: Compiles the production configuration, checkpoint-loading, and evaluation
            functions with real buffers and configuration helpers. The heterogeneous globals
            mapping also receives factories for the real components owned by each fixture.
        """
        seed_everything()
        path = ROOT / "pymarlzooplus/run.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {"args_sanity_check", "evaluate_sequential", "run_sequential"}
        functions = [
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        self.assertEqual({node.name for node in functions}, names)
        self.namespace: Dict[str, Any] = {
            "os": os,
            "time": time,
            "th": torch,
            "EpisodeBatch": buffers.EpisodeBatch,
            "ReplayBuffer": mock.Mock(side_effect=AssertionError("Evaluation allocated replay")),
            "validate_replay_config": per_buffers.validate_replay_config,
            "validate_algorithm_config": validate_algorithm_config,
            "build_episode_scheme": build_episode_scheme,
            "make_explorer_hooks": make_explorer_hooks,
            "to_cuda": to_cuda,
            "time_str": time_str,
            "time_left": time_left,
        }
        # Preserve production annotations without importing Sacred or plotting backends.
        future = ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
        module = ast.fix_missing_locations(ast.Module(body=[future, *functions], type_ignores=[]))
        exec(compile(module, str(path), "exec"), self.namespace)

    def check_checkpoint_evaluation(
        self,
        parallel: bool,
        batch_size: int,
        requested: int,
        expected: int,
        replay_only: bool = False,
    ) -> None:
        """Restore trained weights, collect real episodes, and verify evaluation side effects.

        Args:
            parallel: Whether to use the production parallel runner with thread-hosted workers.
            batch_size: Number of environments per collection, one for the episode runner.
            requested: User's evaluation episode count before existing normalization.
            expected: Independently specified episode count after configuration normalization.
            replay_only: Enter checkpoint evaluation via save_replay rather than evaluate.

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
                case.args.test_nepisode = settings["test_nepisode"]
                case.args.checkpoint_path = directory
                case.args.load_step = 0
                case.args.evaluate = not replay_only
                case.args.save_replay = replay_only
                self.namespace.update(
                    r_REGISTRY={case.args.runner: mock.Mock(return_value=runner)},
                    mac_REGISTRY={case.args.mac: mock.Mock(return_value=case.mac)},
                    le_REGISTRY={case.args.learner: mock.Mock(return_value=case.learner)},
                )
                # -------------- End Checkpoint preparation -------------- #

                # ---------------- Evaluation execution and checks ---------------- #
                collect = runner.run
                completed_returns: List[float] = []

                def record_collection(test_mode: bool = False) -> Tuple[EpisodeBatch, List[float]]:
                    """Count completed episodes from production runner results.

                    Args:
                        test_mode: Evaluation flag supplied by production orchestration.

                    Returns:
                        Tuple: Unmodified episode batch and per-episode returns. Terminal
                        transitions and final observation slots are checked before counting.
                    """
                    self.assertTrue(test_mode)
                    batch, returns = collect(test_mode=test_mode)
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
                load_spy.assert_called_once_with(str(checkpoint))
                train_spy.assert_not_called()
                if replay_only:
                    replay_spy.assert_called_once_with()
                else:
                    replay_spy.assert_not_called()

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

    def test_episode_runner_evaluates_requested_episodes(self) -> None:
        """Keep the one-environment evaluation budget and checkpoint behavior unchanged.

        Returns:
            None: Three requested episodes produce three complete rollouts and one summary.
        """
        self.check_checkpoint_evaluation(False, 1, requested=3, expected=3)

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
        self.check_checkpoint_evaluation(True, 4, requested=8, expected=8, replay_only=True)


if __name__ == "__main__":
    unittest.main()
