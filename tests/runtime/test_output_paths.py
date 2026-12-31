from __future__ import annotations

import collections
import copy
import datetime
import json
import os
import pprint
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import IO, Any, Dict
from unittest import mock
from urllib.parse import unquote

from pymarlzooplus.utils.runtime.config_utils import validate_run_settings
from pymarlzooplus.utils.runtime.path_utils import safe_path_component, select_checkpoint
from tests.helpers.import_helpers import load_functions

ROOT = Path(__file__).resolve().parents[2]


class DirectoryObserver:
    """Stand in for Sacred while creating its requested directory on the real filesystem.

    Args:
        directory: Output path supplied by production startup.
        copy_sources: Sacred option accepted without copying unrelated source files.
    """

    def __init__(self, directory: str, copy_sources: bool = False) -> None:
        """Create the requested observer root and expose the directory used by run().

        Args:
            directory: Single experiment output root beneath the test's temporary directory.
            copy_sources: Unused Sacred compatibility argument.

        Returns:
            None: Creates owned test directories; unittest closes the entire temporary tree.
        """
        self.dir: str = directory
        Path(directory).mkdir(parents=True, exist_ok=True)


def load_json_yaml(stream: IO[str], Loader: object) -> Dict[str, Any]:
    """Read JSON-form YAML fixtures without installing a parser in the path-only test job.

    Args:
        stream: Real UTF-8 preset file opened by production configuration loading.
        Loader: Unused PyYAML-compatible argument; YAML decoding has its own regressions.

    Returns:
        Dict[str, Any]: Nested preset data passed through production configuration merging.
    """
    return json.load(stream)


class TestOutputPaths(unittest.TestCase):
    """Check real directory creation using production path logic and isolated startup boundaries.

    Complete run/main functions are loaded unchanged. Optional logging/training libraries
    are replaced at their call boundaries, leaving path construction and file IO real.
    """

    def test_select_checkpoint_rejects_invalid_or_ambiguous_steps(self) -> None:
        """Check the selected directory before a learner or logger can open it.

        Returns:
            None. Zero selects the latest step, ties prefer the earlier step
            and a unique padded name remains usable. Two names for the selected
            step must fail consistently for both latest and nearest requests.
        """
        with tempfile.TemporaryDirectory() as root:
            for name in ("00050", "100", ".saving-150"):
                (Path(root) / name).mkdir()
            for invalid in (-1, True, False, 0.5, float("nan"), float("inf"), "100", None):
                with self.subTest(step=invalid), self.assertRaisesRegex(ValueError, "load_step"):
                    select_checkpoint(root, invalid)
            for step, expected in ((0, "100"), (1e2, "100"), (75, "00050"), (76, "100")):
                self.assertEqual(select_checkpoint(root, step), str(Path(root) / expected))

            (Path(root) / "000100").mkdir()
            for step in (0, 100, 105):
                with self.subTest(step=step), self.assertRaisesRegex(ValueError, "000100.*100"):
                    select_checkpoint(root, step)
            self.assertEqual(select_checkpoint(root, 50), str(Path(root) / "00050"))

    def setUp(self) -> None:
        """Create and verify an owned temporary tree for native filesystem checks.

        Returns:
            None: Registers bounded temporary-tree cleanup and a controlled clock value.
        """
        parent = Path(tempfile.gettempdir()).resolve()
        temporary = tempfile.TemporaryDirectory(prefix="paths-", dir=str(parent))
        self.root: Path = Path(temporary.name).resolve()
        self.assertEqual(self.root.parent, parent)
        self.addCleanup(temporary.cleanup)
        self.moment: datetime.datetime = datetime.datetime(2026, 1, 2, 3, 4, 5, 123456)

    def assert_component(self, component: str) -> None:
        """Require one portable, nonempty component independently of the current OS.

        Args:
            component: Encoded directory label or complete TensorBoard run token.

        Returns:
            None: Rejects separators, control characters, empty/dot components, and suffixes
                that Windows strips. Native Windows creation checks device-name handling.
        """
        self.assertNotIn(component, ("", ".", ".."))
        self.assertFalse(any(c in '<>:"/\\|?*' or ord(c) < 32 for c in component))
        self.assertFalse(component.endswith((" ", ".")))
        self.assertFalse(component.startswith(" "))

    def test_components_create_directories_and_preserve_readable_labels(self) -> None:
        """Exercise characters, device names, extensions, Unicode, and whitespace boundaries.

        Returns:
            None: Escaped values remain single components and decode to the original label;
                ordinary names retain their established directory spelling.
        """
        labels = (
            "qmix",
            "Δοκιμή agents",
            "root{literal}",
            "a:b",
            "a/b",
            "a\\b",
            "a?b",
            '<name>|"*',
            "a\x00b\x1fc",
            ".",
            "..",
            "",
            " name",
            "name. ",
            "CON",
            "con.txt",
            "NUL.tar.gz",
            "PRN",
            "AUX",
            "COM1",
            "LPT9",
            "COM¹",
            "LPT²",
            "CONIN$",
            "CONOUT$",
            "CON .txt",
            "a%3Ab",
        )
        for index, label in enumerate(labels):
            with self.subTest(label=label):
                component = safe_path_component(label)
                self.assert_component(component)
                parent = self.root / str(index)
                path = parent / component
                path.mkdir(parents=True)
                self.assertEqual(path.parent, parent)
                self.assertEqual([entry.name for entry in parent.iterdir()], [component])
                if label:
                    self.assertEqual(unquote(component), label)
        for label in ("qmix", "Δοκιμή agents", "root{literal}"):
            self.assertEqual(safe_path_component(label), label)
        self.assertEqual(safe_path_component("a:b"), "a%3Ab")

    def test_distinct_labels_do_not_collapse_to_the_same_directory(self) -> None:
        """Keep escaped characters distinct from underscores and literal percent sequences.

        Returns:
            None: Every label creates a separate sibling directory, including empty/dot names.
        """
        labels = ("a:b", "a/b", "a\\b", "a_b", "a%3Ab", "CON", "_CON", "", "%", ".", "..")
        components = [safe_path_component(label) for label in labels]
        self.assertEqual(len(set(components)), len(labels))
        for component in components:
            (self.root / component).mkdir()
        self.assertEqual(len(list(self.root.iterdir())), len(labels))

    def test_run_builds_portable_tensorboard_paths_without_changing_configuration(self) -> None:
        """Run actual setup with TensorBoard enabled/disabled and a parent containing braces.

        Returns:
            None: Logging receives the exact safe directory, setup reaches training, clock
                microseconds remain in the token, and configuration/metadata labels stay intact.
                Plots receive an independent snapshot without a delay. Both
                loggers finalize on normal completion, errors and interrupts.
        """
        cases = (
            ("qmix", "map_name", "fixture"),
            ("qmix", "key", "lbforaging:Foraging-4s-11x11-3p-2f-coop-v2"),
            ("trial:Δ", "key", "arena/variant"),
            ("CON", "map_name", "NUL.txt"),
        )
        sacred = ModuleType("sacred")
        observers = ModuleType("sacred.observers")
        observers.FileStorageObserver = DirectoryObserver
        modules = {"sacred": sacred, "sacred.observers": observers}
        for index, (name, field, environment) in enumerate(cases):
            for enabled in (False, True):
                with self.subTest(case=index, enabled=enabled):
                    checkout = self.root / str(index) / str(enabled) / "root{literal}"
                    logger = mock.Mock(sacred_info={"loss": [0.25], "loss_T": [42]})
                    logger.setup_tb.side_effect = partial(os.makedirs, exist_ok=True)
                    namespace: Dict[str, Any] = {
                        "__file__": str(checkout / "pymarlzooplus/run.py"),
                        "prepare_sacred_import": mock.Mock(),
                        "Logger": mock.Mock(return_value=logger),
                        "args_sanity_check": mock.Mock(),
                        "validate_run_settings": validate_run_settings,
                        "SN": SimpleNamespace,
                        "pprint": pprint,
                        "os": os,
                        "dirname": os.path.dirname,
                        "abspath": os.path.abspath,
                        "datetime": SimpleNamespace(
                            datetime=SimpleNamespace(now=mock.Mock(return_value=self.moment))
                        ),
                        "safe_path_component": safe_path_component,
                        "run_sequential": mock.Mock(),
                        "time": mock.Mock(),
                        "threading": SimpleNamespace(enumerate=mock.Mock(return_value=[])),
                        "plot_single_experiment_results": mock.Mock(),
                    }
                    load_functions(ROOT / "pymarlzooplus/run.py", ("run",), namespace)
                    config = dict(
                        name=name,
                        seed=7,
                        env="synthetic",
                        env_args={field: environment},
                        allow_mpe_combined_reward=False,
                        checkpoint_path="",
                        load_step=0,
                        evaluate=False,
                        save_replay=False,
                        save_video=False,
                        save_model=False,
                        save_replay_buffer=False,
                        render=False,
                        wandb={"enable": False, "resume": False},
                        use_cuda=False,
                        use_cuda_cnn_modules=False,
                        use_tensorboard=enabled,
                        local_results_path=str(checkout / "results"),
                    )
                    original = copy.deepcopy(config)
                    namespace["args_sanity_check"].return_value = config
                    observer = DirectoryObserver(str(checkout / "observer"))
                    run = SimpleNamespace(observers=[observer])
                    with mock.patch.dict(sys.modules, modules):
                        namespace["run"](run, config, mock.Mock())
                    namespace["threading"].enumerate.assert_not_called()
                    logger.finish_tb.assert_called_once_with()
                    logger.finish_wandb.assert_called_once_with(exit_code=0)
                    namespace["run_sequential"].assert_called_once()
                    args = namespace["run_sequential"].call_args.kwargs["args"]
                    self.assert_component(args.unique_token)
                    self.assertTrue(args.unique_token.endswith("20260102_030405_123456"))
                    self.assertEqual(config, original)
                    self.assertEqual(args.name, name)
                    self.assertEqual(args.env_args, {field: environment})
                    self.assertEqual(logger.setup_wandb.call_args.args[2], environment)
                    namespace["time"].sleep.assert_not_called()
                    plot = namespace["plot_single_experiment_results"]
                    plot.assert_called_once_with(
                        observer.dir,
                        algo_name=name,
                        env_name=environment,
                        results_data=logger.sacred_info,
                    )
                    snapshot = plot.call_args.kwargs["results_data"]
                    for key, history in logger.sacred_info.items():
                        self.assertIsNot(snapshot[key], history)
                    if enabled:
                        path = Path(logger.setup_tb.call_args.args[0])
                        self.assertTrue(path.is_dir())
                        self.assertEqual(path.parent, checkout / "results/tb_logs")
                        self.assertEqual(path.name, args.unique_token)
                    else:
                        logger.setup_tb.assert_not_called()

                    for phase, error in (
                        ("run_sequential", RuntimeError("update failed")),
                        ("run_sequential", KeyboardInterrupt()),
                        ("plot_single_experiment_results", OSError("plot failed")),
                    ):
                        with self.subTest(phase=phase, error=type(error).__name__):
                            logger.finish_tb.reset_mock()
                            logger.finish_wandb.reset_mock()
                            with mock.patch.dict(sys.modules, modules), mock.patch.dict(
                                namespace, {phase: mock.Mock(side_effect=error)}
                            ), self.assertRaises(type(error)) as raised:
                                namespace["run"](run, config, mock.Mock())
                            self.assertIs(raised.exception, error)
                            logger.finish_tb.assert_called_once_with()
                            logger.finish_wandb.assert_called_once_with(exit_code=1)

    def test_wandb_and_learner_receive_one_resolved_checkpoint(self) -> None:
        """Bind both consumers to a single selection even if a newer model appears.

        Returns:
            None. Invalid W&B flags and unapproved MPE objectives stop startup
            before contacting any logging service or selecting a checkpoint.
        """
        models = self.root / "models"
        (models / "00050").mkdir(parents=True)
        (models / "100").mkdir()
        (models / ".saving-150").mkdir()
        observer = DirectoryObserver(str(self.root / "observer"))
        observers = ModuleType("sacred.observers")
        observers.FileStorageObserver = DirectoryObserver
        modules = {"sacred": ModuleType("sacred"), "sacred.observers": observers}
        config = dict(
            name="qmix",
            seed=7,
            env="gymma",
            env_args={"key": "fixture"},
            allow_mpe_combined_reward=False,
            use_cuda=False,
            use_cuda_cnn_modules=False,
            use_tensorboard=False,
            checkpoint_path=str(models),
            render=False,
            save_model=False,
            save_replay_buffer=False,
            load_step=0,
            evaluate=False,
            save_replay=False,
            save_video=False,
            wandb={"enable": True, "resume": False},
        )
        logger = mock.Mock(sacred_info={})
        namespace = {
            "prepare_sacred_import": mock.Mock(),
            "Logger": mock.Mock(return_value=logger),
            "args_sanity_check": mock.Mock(return_value=config),
            "SN": SimpleNamespace,
            "pprint": pprint,
            "datetime": datetime,
            "safe_path_component": safe_path_component,
            "validate_run_settings": validate_run_settings,
            "select_checkpoint": mock.Mock(wraps=select_checkpoint),
            "run_sequential": mock.Mock(),
            "time": mock.Mock(),
            "plot_single_experiment_results": mock.Mock(),
        }
        load_functions(ROOT / "pymarlzooplus/run.py", ("run",), namespace)
        run = SimpleNamespace(observers=[observer])
        with mock.patch.dict(sys.modules, modules):
            for field in ("enable", "resume"):
                with mock.patch.dict(config["wandb"], {field: "False"}):
                    with self.assertRaisesRegex(ValueError, "wandb." + field):
                        namespace["run"](run, config, mock.Mock())
            with mock.patch.dict(config, checkpoint_path="", evaluate="False"):
                with self.assertRaisesRegex(ValueError, "evaluate"):
                    namespace["run"](run, config, mock.Mock())
            with mock.patch.dict(config, checkpoint_path="", save_video=True):
                with self.assertRaisesRegex(ValueError, "checkpoint_path"):
                    namespace["run"](run, config, mock.Mock())
            with mock.patch.dict(config, checkpoint_path="", env_args={"key": "mpe:SimpleTag-v0"}):
                with self.assertRaisesRegex(ValueError, "allow_mpe_combined_reward=True"):
                    namespace["run"](run, config, mock.Mock())
            namespace["select_checkpoint"].assert_not_called()
            logger.setup_tb.assert_not_called()
            with self.assertRaisesRegex(ValueError, "wandb.resume=True"):
                namespace["run"](run, config, mock.Mock())
            logger.setup_wandb.assert_not_called()
            namespace["run_sequential"].assert_not_called()
            config["wandb"]["resume"] = True
            for requested, selected in ((0, "100"), (51, "00050")):
                config["load_step"] = requested
                logger.setup_wandb.reset_mock()
                namespace["run"](run, config, mock.Mock())
                actual = str(models / selected)
                # The mocked learner has yet to confirm restoration. A newer step
                # becoming visible before that confirmation must not change the ID.
                logger.setup_wandb.assert_not_called()
                execution = namespace["run_sequential"].call_args.kwargs
                self.assertEqual(execution["model_path"], actual)
                execution["args"].env_args["given_observation_space"] = object()
                (models / "150").mkdir(exist_ok=True)
                execution["resume_wandb"]()
                logger.setup_wandb.assert_called_once()
                recorded = logger.setup_wandb.call_args.args[1]
                self.assertEqual(recorded["env_args"], {"key": "fixture"})
                self.assertEqual(logger.setup_wandb.call_args.kwargs["checkpoint"], actual)
            self.assertEqual(namespace["select_checkpoint"].call_count, 2)

    def test_sacred_api_and_cli_paths_preserve_original_environment_identifiers(self) -> None:
        """Execute complete API/CLI configuration loading with real observer-directory creation.

        Returns:
            None: Preset labels remain unchanged while their output components
                are encoded. The supplied caller directory, including braces, remains literal.
        """
        presets = self.root / "presets"
        for directory in (presets / "config/envs", presets / "config/algs"):
            directory.mkdir(parents=True)
        sacred = ModuleType("sacred")
        sacred.SETTINGS = {}
        observers = ModuleType("sacred.observers")
        observers.FileStorageObserver = DirectoryObserver
        for api in (False, True):
            for field in ("map_name", "key"):
                for label in ("fixture", "lbforaging:task", "a/b", "CON", "Δοκιμή", "name. "):
                    with self.subTest(api=api, field=field, label=label):
                        name = "trial:Δ"
                        settings = {
                            "name": name,
                            "local_results_path": "results",
                            "search_id": None,
                            "search_sacred_path": "",
                            "seed": 7,
                            "batch_size_run": 1,
                            "test_nepisode": 20,
                            "use_cuda": False,
                            "use_cuda_cnn_modules": False,
                        }
                        environment = {"env_args": {field: label}}
                        for path, content in (
                            ("default.yaml", settings),
                            ("envs/task.yaml", environment),
                            ("algs/qmix.yaml", {}),
                        ):
                            (presets / "config" / path).write_text(
                                json.dumps(content), encoding="utf-8"
                            )
                        experiment = mock.Mock(sources=())
                        sacred.Experiment = mock.Mock(return_value=experiment)
                        caller = self.root / "caller{literal}"
                        namespace: Dict[str, Any] = {
                            "__file__": str(presets / "main.py"),
                            "CONFIG_ROOT": presets / "config",
                            "collections": collections,
                            "os": os,
                            "yaml": SimpleNamespace(
                                load=load_json_yaml, FullLoader=object(), YAMLError=ValueError
                            ),
                            "prepare_sacred_import": mock.Mock(),
                            "get_caller_path": mock.Mock(return_value=str(caller)),
                            "logger": mock.Mock(),
                            "captured_filter": mock.Mock(),
                            "my_main": mock.Mock(),
                            "resolve_devices": mock.Mock(),
                            "safe_path_component": safe_path_component,
                        }
                        # The Windows path checks run without NumPy and PyTorch.
                        # Load the count logic separately from the random streams.
                        load_functions(
                            ROOT / "pymarlzooplus/utils/runtime/evaluation.py",
                            ("evaluation_batch_count", "resolve_evaluation_episodes"),
                            namespace,
                        )
                        load_functions(
                            ROOT / "pymarlzooplus/utils/runtime/presets.py",
                            (
                                "_read_preset",
                                "_get_config",
                                "recursive_dict_update",
                                "load_presets",
                            ),
                            namespace,
                        )
                        load_functions(
                            ROOT / "pymarlzooplus/main.py",
                            ("format_params", "pymarlzooplus"),
                            namespace,
                        )
                        params = (
                            {"config": "qmix", "env-config": "task"}
                            if api
                            else ["main.py", "--config=qmix", "--env-config=task"]
                        )
                        with mock.patch.dict(
                            sys.modules, {"sacred": sacred, "sacred.observers": observers}
                        ):
                            namespace["pymarlzooplus"](params)
                        experiment.add_config.assert_called_once_with(dict(settings, **environment))
                        experiment.run_commandline.assert_called_once()
                        # Sacred calls the registered hook after merging overrides and
                        # before taking the observer list for this run.
                        configure = experiment.config_hook.call_args.args[0]
                        configure(dict(settings, **environment), "my_main", mock.Mock())
                        saved = Path(experiment.observers[0].dir)
                        self.assertTrue(saved.is_dir())
                        self.assertEqual(
                            saved,
                            caller
                            / "results/sacred"
                            / safe_path_component(name)
                            / safe_path_component(label),
                        )


if __name__ == "__main__":
    unittest.main()
