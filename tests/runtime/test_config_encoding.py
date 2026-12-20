from __future__ import annotations

import argparse
import builtins
import collections.abc
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import ModuleType
from typing import IO, Any, Callable, Dict, Iterator, Optional, Union
from unittest import mock

import yaml
from click.testing import CliRunner

from pymarlzooplus import search
from pymarlzooplus.utils.runtime.path_utils import safe_path_component
from tests.helpers.import_helpers import load_functions
from tests.helpers.search_launcher_child import load_child_presets

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "pymarlzooplus" / "main.py"
PLOTS = ROOT / "pymarlzooplus" / "utils" / "plotting" / "__main__.py"
UNICODE_VALUE = "café δοκιμή"


@contextmanager
def file_encoding(encoding: Optional[str]) -> Iterator[None]:
    """Exercise native text decoding or a legacy locale without changing explicit encodings.

    Args:
        encoding: None leaves native file operations untouched; cp1252 substitutes only
            the implicit text-file encoding, making the Windows regression portable.

    Yields:
        None: Real files and codecs are used throughout; the patch is restored on exit.
            Native Windows CI also runs these cases with Python UTF-8 mode disabled.
    """
    if encoding is None:
        yield
        return
    original_open = builtins.open

    def locale_open(
        file: Union[str, bytes, int, os.PathLike],
        mode: str = "r",
        buffering: int = -1,
        encoding: Optional[str] = None,
        errors: Optional[str] = None,
        newline: Optional[str] = None,
        closefd: bool = True,
        opener: Optional[Callable[[str, int], int]] = None,
    ) -> IO[Any]:
        """Forward the open interface while defaulting text streams to the test locale.

        Args:
            file: Path or descriptor accepted by builtins.open.
            mode: Text or binary open mode; binary streams remain unchanged.
            buffering: Buffer-size policy forwarded to the real file implementation.
            encoding: Explicit decoder, which always takes precedence over the locale.
            errors: Codec error policy forwarded unchanged.
            newline: Text newline policy forwarded unchanged.
            closefd: Whether closing the stream closes its descriptor.
            opener: Optional descriptor factory forwarded unchanged.

        Returns:
            IO[Any]: Owned real text or binary stream, with its normal lifetime and errors.
        """
        if "b" not in mode and encoding is None:
            encoding = legacy_encoding
        return original_open(file, mode, buffering, encoding, errors, newline, closefd, opener)

    legacy_encoding = encoding
    with mock.patch("builtins.open", locale_open):
        yield


class TestConfigEncoding(unittest.TestCase):
    """Check real YAML decoding and consumers independently of simulator dependencies.

    Attributes:
        root: Owned temporary directory with Unicode characters and spaces in its name.
        namespace: Globals for the unchanged training configuration functions; Sacred
            execution is replaced at the boundary after configuration merging.
    """

    def setUp(self) -> None:
        """Create isolated paths and load the production configuration functions.

        Returns:
            None: Registers cleanup for every file and directory created by this test.
        """
        temporary = tempfile.TemporaryDirectory(prefix="configuration ")
        self.addCleanup(temporary.cleanup)
        self.root: Path = Path(temporary.name) / "ρυθμίσεις με κενά"
        self.root.mkdir()
        self.namespace: Dict[str, Any] = {
            "__file__": str(MAIN),
            "CONFIG_ROOT": MAIN.parent / "config",
            "collections": collections,
            "os": os,
            "yaml": yaml,
            "safe_path_component": safe_path_component,
        }
        load_functions(
            MAIN.parent / "utils" / "runtime" / "presets.py",
            ("_read_preset", "_get_config", "recursive_dict_update", "load_presets"),
            self.namespace,
        )
        load_functions(MAIN, ("format_params", "pymarlzooplus"), self.namespace)

    def write_yaml(self, path: Path, settings: Dict[str, Any]) -> str:
        """Write literal Unicode YAML rather than escaped ASCII test data.

        Args:
            path: Destination within the owned temporary tree.
            settings: Heterogeneous mapping consumed by a production YAML reader.

        Returns:
            str: Exact YAML text, also usable as the search command's standard input.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(settings, allow_unicode=True)
        path.write_text(text, encoding="utf-8")
        return text

    def test_environment_seed_round_trip_through_public_arguments(self) -> None:
        """Retain the distinction between generated, zero and explicit positive seeds."""
        for seed in (None, 0, 7):
            invocation = {
                "config": "qmix",
                "env-config": "gymma",
                "env_args": {"key": "sample", "seed": seed},
            }
            params, _ = self.namespace["format_params"](invocation)
            preset = self.namespace["_get_config"](params, "--env-config", "envs")
            self.assertEqual(preset["env_args"]["seed"], seed)


    def test_bundled_pettingzoo_preset(self) -> None:
        """Load the supplied Unicode comments and preserve selector/seed handling.

        Returns:
            None: Verifies the actual bundled file under native and cp1252 defaults.
        """
        for encoding in (None, "cp1252"):
            with self.subTest(encoding=encoding), file_encoding(encoding):
                params = ["--env-config=pettingzoo", "with", "env_args.seed=17"]
                config = self.namespace["_get_config"](params, "--env-config", "envs")
                self.assertEqual(config["env"], "pettingzoo")
                self.assertEqual(config["env_args"]["seed"], 17)
                self.assertEqual(params, ["with", "env_args.seed=17"])

    def test_presets_preserve_unicode_values_and_names(self) -> None:
        """Reject silent mojibake in both environment and algorithm presets.

        Returns:
            None: Unicode values and nested collections must survive loading exactly.
        """
        self.namespace["CONFIG_ROOT"] = self.root / "config"
        expected = {"label": UNICODE_VALUE, "env_args": {"key": [UNICODE_VALUE]}}
        for subfolder, selector in (("envs", "--env-config"), ("algs", "--config")):
            self.write_yaml(self.root / "config" / subfolder / "δοκιμή.yaml", expected)
            for encoding in (None, "cp1252"):
                with self.subTest(folder=subfolder, encoding=encoding), file_encoding(encoding):
                    result = self.namespace["_get_config"](
                        [selector + "=δοκιμή"],
                        selector,
                        subfolder,
                    )
                    self.assertEqual(result, expected)

    def test_default_lbf_and_environment_override(self) -> None:
        """Check the default Foraging task and an explicit environment replacement.

        Returns:
            None. Both API and CLI paths give Gymma the same 50-step LBF horizon
            with or without the explicit preset. PettingZoo keeps its own arguments.
        """
        self.namespace.update(
            prepare_sacred_import=mock.Mock(),
            get_caller_path=mock.Mock(return_value=str(self.root)),
            logger=mock.Mock(),
            captured_filter=mock.Mock(),
            my_main=mock.Mock(),
        )
        sacred = ModuleType("sacred")
        sacred.SETTINGS = {}
        observers = ModuleType("sacred.observers")
        observers.FileStorageObserver = mock.Mock()
        with mock.patch.dict(sys.modules, {"sacred": sacred, "sacred.observers": observers}):
            for args in (
                {"config": "qmix", "env_args": {"seed": 0}},
                {"config": "qmix", "env-config": "gymma", "env_args": {"seed": 0}},
                ["main.py", "--config=qmix", "with", "env_args.seed=0"],
                ["main.py", "--config=qmix", "--env-config=gymma", "with", "env_args.seed=0"],
            ):
                exp = mock.Mock(sources=())
                sacred.Experiment = mock.Mock(return_value=exp)
                self.namespace["pymarlzooplus"](args)
                cfg = exp.add_config.call_args.args[0]
                self.assertEqual(cfg["env"], "gymma")
                self.assertEqual(
                    cfg["env_args"]["key"], "lbforaging:Foraging-4s-11x11-3p-2f-coop-v2"
                )
                self.assertEqual(cfg["env_args"]["time_limit"], 50)
                self.assertEqual(cfg["env_args"]["seed"], 0)
                self.assertEqual(cfg["image_memory_limit_mib"], 8192)

            exp = mock.Mock(sources=())
            sacred.Experiment = mock.Mock(return_value=exp)
            self.namespace["pymarlzooplus"]({"config": "qmix", "env-config": "pettingzoo"})
            cfg = exp.add_config.call_args.args[0]
            self.assertEqual(cfg["env"], "pettingzoo")
            self.assertNotIn("render", cfg["env_args"])
            self.assertIsNone(cfg["env_args"]["key"])
            self.assertEqual(cfg["image_memory_limit_mib"], 8192)

    def test_default_configuration_and_merge_order(self) -> None:
        """Read Unicode defaults through the API and CLI, retaining layer precedence.

        Returns:
            None: Checks the exact merged mapping handed to Sacred without starting training.
        """
        self.namespace.update(
            CONFIG_ROOT=self.root / "config",
            prepare_sacred_import=mock.Mock(),
            get_caller_path=mock.Mock(return_value=str(self.root)),
            logger=mock.Mock(),
            captured_filter=mock.Mock(),
            my_main=mock.Mock(),
        )
        config_root = self.root / "config"
        self.write_yaml(
            config_root / "default.yaml",
            {
                "name": "fixture",
                "default_label": UNICODE_VALUE,
                "nested": {"default": 1, "winner": "default"},
            },
        )
        self.write_yaml(
            config_root / "envs" / "fixture.yaml",
            {
                "env_args": {"key": UNICODE_VALUE},
                "nested": {"environment": 2, "winner": "environment"},
            },
        )
        self.write_yaml(
            config_root / "algs" / "fixture.yaml",
            {
                "algorithm_label": UNICODE_VALUE,
                "nested": {"algorithm": 3, "winner": "algorithm"},
            },
        )
        sacred = ModuleType("sacred")
        sacred.SETTINGS = {}
        observers = ModuleType("sacred.observers")
        observers.FileStorageObserver = mock.Mock()
        for encoding in (None, "cp1252"):
            for api in (False, True):
                with self.subTest(encoding=encoding, api=api), file_encoding(encoding):
                    experiment = mock.Mock(sources=())
                    sacred.Experiment = mock.Mock(return_value=experiment)
                    if api:
                        params = {
                            "config": "fixture",
                            "env-config": "fixture",
                            "algo_args": {"nested": {"winner": "api"}},
                        }
                    else:
                        params = ["main.py", "--config=fixture", "--env-config=fixture"]
                    with mock.patch.dict(
                        sys.modules,
                        {"sacred": sacred, "sacred.observers": observers},
                    ):
                        self.namespace["pymarlzooplus"](params)
                    experiment.add_config.assert_called_once_with({
                        "name": "fixture",
                        "default_label": UNICODE_VALUE,
                        "algorithm_label": UNICODE_VALUE,
                        "env_args": {"key": UNICODE_VALUE},
                        "nested": {
                            "default": 1,
                            "environment": 2,
                            "algorithm": 3,
                            "winner": "api" if api else "algorithm",
                        },
                    })
                    experiment.run_commandline.assert_called_once_with(
                        ["pymarlzooplus/main.py" if api else "main.py"],
                    )

    def test_search_unicode_files_and_stdin_reach_real_children(self) -> None:
        """Preserve Unicode search values and paths through both command variants.

        Returns:
            None: Real child-process records verify argument values from files and stdin.
        """
        child = ROOT / "tests" / "helpers" / "search_launcher_child.py"
        for encoding in (None, "cp1252"):
            for stdin in (False, True):
                for command in (("single", "0"), ("locally", "--cpus", "1")):
                    with self.subTest(encoding=encoding, stdin=stdin, command=command):
                        output = self.root / str(encoding) / str(stdin) / command[0]
                        path = self.root / "αναζήτηση.yaml"
                        text = self.write_yaml(
                            path,
                            {
                                "grid-search": {
                                    "--config": "qmix",
                                    "label": UNICODE_VALUE,
                                    "output": str(output),
                                },
                                "grid-search-groups": {"environment": [{"--env-config": "gymma"}]},
                            },
                        )
                        with file_encoding(encoding), mock.patch.object(
                            search,
                            "MAIN_PY_PATH",
                            str(child),
                        ), mock.patch.object(search, "load_presets", load_child_presets):
                            result = CliRunner().invoke(
                                search.cli,
                                [
                                    "run",
                                    "--config",
                                    "-" if stdin else str(path),
                                    "--seeds",
                                    "1",
                                    "--no-shuffle",
                                    "--yes",
                                    "--no-plot",
                                    *command,
                                ],
                                input=text.encode("utf-8") if stdin else None,
                            )
                        self.assertEqual(
                            result.exit_code,
                            0,
                            result.output + repr(result.exception),
                        )
                        records = list(output.glob("*.json"))
                        self.assertEqual(len(records), 1)
                        record = json.loads(records[0].read_text(encoding="utf-8"))
                        self.assertIn("label=" + UNICODE_VALUE, record["arguments"])
                        self.assertIn("output=" + str(output), record["arguments"])
                        self.assertIn("ended", record)

    def test_plot_configs_preserve_unicode_and_expand_paths(self) -> None:
        """Load explicit and default plot YAML before dispatching each supported mode.

        Returns:
            None: Plot labels, Unicode paths and existing home expansion reach the renderer.
        """
        plot_mode = mock.Mock()
        # Model a package installed outside the caller's working directory.
        package = self.root.resolve() / "installed" / "pymarlzooplus"
        namespace = {
            "__file__": str(package / "utils" / "plotting" / "__main__.py"),
            "Path": Path,
            "argparse": argparse,
            "os": os,
            "sys": sys,
            "yaml": yaml,
            "plot_mode": plot_mode,
        }
        load_functions(PLOTS, ("main",), namespace)
        settings = {
            "title": UNICODE_VALUE,
            "path_to_save": "~/δοκιμή",
            "paths_to_results": ["~/café", str(self.root)],
        }
        expected = {
            "title": UNICODE_VALUE,
            "path_to_save": os.path.expanduser("~/δοκιμή"),
            "paths_to_results": [os.path.expanduser("~/café"), str(self.root)],
        }
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.root)
        for mode in ("single", "multiple", "average"):
            for explicit in (False, True):
                path = (
                    Path("σχήμα.yaml")
                    if explicit
                    else package / "config" / "plots" / (mode + ".yaml")
                )
                self.write_yaml(path, settings)
                argv = [str(PLOTS), mode] + (["--config", str(path)] if explicit else [])
                for encoding in (None, "cp1252"):
                    with self.subTest(mode=mode, explicit=explicit, encoding=encoding):
                        plot_mode.reset_mock()
                        with file_encoding(encoding), mock.patch.object(sys, "argv", argv):
                            with redirect_stdout(io.StringIO()):
                                namespace["main"]()
                        plot_mode.assert_called_once_with(mode, str(path), expected)


if __name__ == "__main__":
    unittest.main()
