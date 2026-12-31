from __future__ import annotations

import importlib
import importlib.machinery
import json
import math
import os
import pkgutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any, Dict
from unittest import mock

from pymarlzooplus.utils.runtime.sacred_utils import _find_loader, prepare_sacred_import
from tests.helpers.paths import REPO_ROOT


class TestSacredLookup(unittest.TestCase):
    """Check loader lookup semantics without importing Sacred or optional backends."""

    def test_existing_lookup_is_preserved(self) -> None:
        """Leave native implementations and caller-installed replacements untouched.

        Returns:
            None: Assertions fail if preparation replaces an existing attribute.
        """
        existing = getattr(pkgutil, "find_loader", object())
        with mock.patch.object(pkgutil, "find_loader", existing, create=True):
            prepare_sacred_import()
            self.assertIs(pkgutil.find_loader, existing)

    def test_missing_lookup_is_restored_once(self) -> None:
        """Install the bridge only when missing, and preserve its identity on reuse.

        Returns:
            None: The original pkgutil namespace is restored after the test.
        """
        with mock.patch.dict(pkgutil.__dict__):
            pkgutil.__dict__.pop("find_loader", None)
            prepare_sacred_import()
            self.assertIs(pkgutil.find_loader, _find_loader)
            prepare_sacred_import()
            self.assertIs(pkgutil.find_loader, _find_loader)

    def test_existing_builtin_and_missing_modules(self) -> None:
        """Return real loaders for available modules and None for an absent module.

        Returns:
            None: Assertions distinguish loaders from ModuleSpec objects.
        """
        for name in ("sys", "json", "json.decoder"):
            with self.subTest(module=name):
                self.assertIs(_find_loader(name), importlib.util.find_spec(name).loader)
        self.assertIsNone(_find_loader("_pymarl_sacred_missing_dependency_"))

    def test_discovery_does_not_execute_target(self) -> None:
        """Locate a module containing failing code without executing that code.

        Returns:
            None: Temporary import paths and files are released after discovery.
        """
        with tempfile.TemporaryDirectory() as directory:
            name = "_pymarl_sacred_unexecuted_"
            Path(directory, name + ".py").write_text("raise RuntimeError('executed')\n")
            with mock.patch.object(sys, "path", [directory] + sys.path):
                importlib.invalidate_caches()
                self.assertIsNotNone(_find_loader(name))
                self.assertNotIn(name, sys.modules)

    def test_namespace_and_custom_loader_results(self) -> None:
        """Preserve None namespace loaders and the identity of extension loaders.

        Returns:
            None: Assertions check the loader field rather than spec truthiness.
        """
        for loader in (None, object()):
            spec = importlib.machinery.ModuleSpec("extension", loader)
            with self.subTest(loader=loader), mock.patch(
                "importlib.util.find_spec",
                return_value=spec,
            ):
                self.assertIs(_find_loader("extension"), loader)

    def test_lookup_errors_are_chained_as_import_errors(self) -> None:
        """Retain the error category Sacred catches for optional package discovery.

        Returns:
            None: Every translated exception preserves its original cause.
        """
        for error_type in (ImportError, AttributeError, TypeError, ValueError):
            error = error_type("probe failure")
            with self.subTest(error=error_type), mock.patch(
                "importlib.util.find_spec",
                side_effect=error,
            ):
                with self.assertRaisesRegex(ImportError, "probe failure") as raised:
                    _find_loader("extension")
                self.assertIs(raised.exception.__cause__, error)

    def test_cached_module_without_spec(self) -> None:
        """Match pkgutil's ImportError for legacy modules with no import metadata.

        Returns:
            None: The temporary cached module is removed after the assertion.
        """
        name = "_pymarl_sacred_no_spec_"
        with mock.patch.dict(sys.modules, {name: ModuleType(name)}):
            with self.assertRaises(ImportError) as raised:
                _find_loader(name)
            self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_relative_names_and_unrelated_errors(self) -> None:
        """Reject relative names without swallowing unexpected finder failures.

        Returns:
            None: Assertions preserve the legacy failure boundaries.
        """
        with self.assertRaisesRegex(ImportError, "Relative module name"):
            _find_loader(".relative")
        with mock.patch("importlib.util.find_spec", side_effect=RuntimeError("finder")):
            with self.assertRaisesRegex(RuntimeError, "finder"):
                _find_loader("extension")


class TestSacredRuntime(unittest.TestCase):
    """Exercise first imports and persistent experiments in fresh bounded processes."""

    def test_evaluation_counts_match_sacred_and_logger_configuration(self) -> None:
        """Check effective evaluation counts after preset, API and CLI overrides.

        Returns:
            None. The real Sacred observer, W&B setup and experiment arguments agree
            on the number of episodes per pass and retain the original request.
            LBF mask, placement and loading overrides appear only on their own run.
        """
        child = """
import json
import sys
from pathlib import Path
from unittest.mock import patch

from pymarlzooplus import main

commands = [
    [
        "main.py",
        "--config=commformer",
        "--env-config=gymma",
        "with",
        "env_args.key=lbforaging:Foraging-2s-11x11-3p-2f-coop-v3",
        "env_args.lbf_action_mask=native",
        "env_args.lbf_food_placement=exact",
        "env_args.lbf_v3_loading=joint",
    ],
    ["main.py", "--config=magic", "--env-config=gymma"],
    ["main.py", "--config=ices", "--env-config=gymma"],
    ["main.py", "--config=ices", "with", "test_nepisode=27", "batch_size_run=10"],
    {"config": "magic", "algo_args": {"test_nepisode": 3, "batch_size_run": 8}},
    ["main.py", "--config=commformer", "with", "test_nepisode=32"],
]
with patch.object(main, "get_caller_path", return_value=sys.argv[1]), patch(
    "pymarlzooplus.run.run_sequential"
) as execute, patch("pymarlzooplus.run.Logger.setup_wandb") as setup:
    for command in commands:
        main.pymarlzooplus(command)
    assert execute.call_count == setup.call_count == len(commands)
    results = zip(execute.call_args_list, setup.call_args_list)
    for index, (call, backend) in enumerate(results):
        args = call.kwargs["args"]
        config = backend.args[1]
        saved = json.loads((Path(args.results_path) / "config.json").read_bytes())
        assert args.test_nepisode == config["test_nepisode"] == saved["test_nepisode"]
        mode = "native" if index == 0 else "all"
        assert saved["env_args"]["lbf_action_mask"] == args.env_args["lbf_action_mask"] == mode
        assert config["env_args"]["lbf_action_mask"] == mode
        placement = "exact" if index == 0 else "native"
        assert saved["env_args"]["lbf_food_placement"] == placement
        assert args.env_args["lbf_food_placement"] == placement
        assert config["env_args"]["lbf_food_placement"] == placement
        loading = "joint" if index == 0 else "native"
        assert saved["env_args"]["lbf_v3_loading"] == loading
        assert args.env_args["lbf_v3_loading"] == loading
        assert config["env_args"]["lbf_v3_loading"] == loading
        requested = saved["requested_test_nepisode"]
        assert args.requested_test_nepisode == config["requested_test_nepisode"] == requested
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", child, directory],
                capture_output=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            paths = Path(directory).rglob("config.json")
            configs = [json.loads(path.read_bytes()) for path in paths]
            self.assertCountEqual(
                [
                    (
                        config["name"],
                        config["batch_size_run"],
                        config["requested_test_nepisode"],
                        config["test_nepisode"],
                    )
                    for config in configs
                ],
                [
                    ("commformer", 16, 100, 96),
                    ("magic", 16, 100, 96),
                    ("ices", 8, 100, 96),
                    ("ices", 10, 27, 20),
                    ("magic", 8, 3, 8),
                    ("commformer", 16, 32, 32),
                ],
            )

    def test_pettingzoo_encoder_matches_sacred_and_logger_configuration(self) -> None:
        """Check effective encoder settings after preset, CLI, grid and API overrides.

        Returns:
            None. A real Sacred observer writes the same settings as those supplied
            to the W&B logger and training, without starting a simulator or a service.
        """
        child = """
import json
import sys
from pathlib import Path
from unittest.mock import patch

from pymarlzooplus import main

key = "pistonball_v6"
field = "centralized_image_encoding"
base = ["main.py", "--config=mappo", "--env-config=pettingzoo", "with"]
parallel = [*base, "env_args.key=" + key]
mapping = {"key": key, "trainable_cnn": True, field: True, "kwargs": "('n_pistons',4),"}
api = {"config": "mappo", "env-config": "pettingzoo", "env_args": mapping}
# Sacred parses a dotted API value as a literal. The same text inside a
# dictionary stays a string. Both representations must reach the wrapper.
commands = [
    (["main.py", "--config=qmix", *parallel[2:]], False, False, ""),
    (parallel.copy(), False, True, ""),
    ([*parallel, "env_args.centralized_image_encoding=False"], False, False, ""),
    ([*parallel, "batch_size_run=1", "env_args.centralized_image_encoding=True"], False, False, ""),
    ([*parallel, "env_args.trainable_cnn=True"], True, False, ""),
    ([*base, "env_args=" + repr(mapping)], True, False, mapping["kwargs"]),
    (api, True, False, [["n_pistons", 4]]),
]
with patch.object(main, "get_caller_path", return_value=sys.argv[1]), patch(
    "pymarlzooplus.run.run_sequential"
) as execute, patch("pymarlzooplus.run.Logger.setup_wandb") as setup:
    for command, trainable, shared, kwargs in commands:
        main.pymarlzooplus(command)
        args = execute.call_args.kwargs["args"]
        saved = json.loads((Path(args.results_path) / "config.json").read_bytes())
        observed = [saved["env_args"], setup.call_args.args[1]["env_args"], args.env_args]
        for env in observed:
            assert env["key"] == key and env[field] is shared, env
            assert env["trainable_cnn"] is trainable and env["kwargs"] == kwargs, env
    assert execute.call_count == setup.call_count == len(commands)
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", child, directory],
                capture_output=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_logger_first_import_and_lazy_package(self) -> None:
        """Exercise the logger as the first Sacred user with the old API removed.

        Returns:
            None: Child failure includes its captured output in the test report.
        """
        code = """
import pkgutil
import sys
pkgutil.__dict__.pop('find_loader', None)
import pymarlzooplus
from pymarlzooplus.utils.logger_utils import captured_filter
assert 'sacred' not in sys.modules
assert not hasattr(pkgutil, 'find_loader')
assert captured_filter('\\x1b[31mhello\\x1b[0m') == 'hello'
from sacred.utils import module_exists
from types import ModuleType
assert module_exists('json')
assert not module_exists('_pymarl_sacred_absent_')
sys.modules['_pymarl_sacred_cached_'] = ModuleType('_pymarl_sacred_cached_')
assert module_exists('_pymarl_sacred_cached_')
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_repeated_search_seeds_exit_cleanly_with_git_metadata(self) -> None:
        """Run two Sacred launches in one interpreter and check the shutdown exit code.

        Returns:
            None: Both saved seeds reach the training boundary with a common hypergroup.
            The observer must persist Gymma's reward reduction, RWARE message width,
            request replacement rule and effective CPU flags and honor custom roots.
            When running in a checkout, the saved revision must match Git HEAD.
        """
        child = """
import sys
from unittest.mock import patch

from pymarlzooplus import main, search

settings = {
    "seeds": [42, 123],
    "grid-search": {
        "--config": "qmix", "--env-config": "gymma",
        "env_args.key": "rware:rware-tiny-2ag-hard-v1", "env_args.msg_bits": 2,
        "env_args.rware_request_replacement": "original",
        "env_args.reward_scalarisation": "mean",
        "use_cuda": True, "use_cuda_cnn_modules": True, "local_results_path": "my results",
    },
    "grid-search-groups": {},
}
with patch.object(main, "get_caller_path", return_value=sys.argv[1]), patch.object(
    main, "run"
) as train, patch("torch.cuda.is_available", return_value=False):
    for combo in search._compute_combinations(settings, shuffle=False):
        main.pymarlzooplus(search._build_command(combo)[1:])
    assert [call.args[1]["seed"] for call in train.call_args_list] == [42, 123]
    modes = [call.args[1]["env_args"]["reward_scalarisation"] for call in train.call_args_list]
    assert modes == ["mean", "mean"]
    assert [call.args[1]["env_args"]["msg_bits"] for call in train.call_args_list] == [2, 2]
    for call in train.call_args_list:
        assert call.args[1]["env_args"]["rware_request_replacement"] == "original"
    assert all(not call.args[1]["use_cuda"] for call in train.call_args_list)
"""
        with tempfile.TemporaryDirectory() as directory:
            child_result = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-c", child, directory],
                capture_output=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=120,
            )
            self.assertEqual(
                child_result.returncode, 0, child_result.stdout + child_result.stderr
            )
            records = sorted(Path(directory).rglob("run.json"))
            self.assertEqual(len(records), 2)
            for path, seed in zip(records, (42, 123)):
                record = json.loads(path.read_bytes())
                config = json.loads((path.parent / "config.json").read_bytes())
                self.assertEqual(record["status"], "COMPLETED")
                self.assertEqual(config["hypergroup"], "hp_grp_0")
                self.assertEqual(config["env_args"]["reward_scalarisation"], "mean")
                self.assertEqual(config["env_args"]["msg_bits"], 2)
                self.assertEqual(config["env_args"]["rware_request_replacement"], "original")
                self.assertFalse(config["use_cuda"])
                self.assertFalse(config["use_cuda_cnn_modules"])
                root = Path(directory) / "my results"
                self.assertEqual(Path(config["local_results_path"]), root)
                task = "rware%3Arware-tiny-2ag-hard-v1"
                self.assertEqual(path.parent.parent, root / "sacred" / "qmix" / task)
                self.assertEqual(config["seed"], seed)
                self.assertEqual(config["env_args"]["seed"], seed)
                if (REPO_ROOT / ".git").exists():
                    revision = subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
                    ).strip()
                    repositories = record["experiment"]["repositories"]
                    self.assertIn(revision, [repo["commit"] for repo in repositories])

    def _train_with_mixer(self, name: str, mixer: str, *overrides: str) -> Dict[str, Any]:
        """Run the production CLI on two deterministic episodes with a different mixer.

        Args:
            name: Algorithm preset selected before Sacred parses the overrides.
            mixer: Mixer registry key to select instead of the preset default.
            overrides: Optional Sacred assignments for the mixer's architecture.

        Returns:
            The resolved experiment settings recorded by Sacred after verifying that
            training completed with two finite loss measurements.
        """
        # Replace only the simulator. The production entry point parses sys.argv,
        # validates the resolved settings and builds the real learner.
        child = """
import runpy
from unittest.mock import Mock

from pymarlzooplus.envs import REGISTRY
from tests.helpers.contract_environment import ContractEnvironment

REGISTRY["gymma"] = Mock(return_value=ContractEnvironment(seed=19))
runpy.run_module("pymarlzooplus.main", run_name="__main__", alter_sys=True)
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    child,
                    f"--config={name}",
                    "with",
                    f"mixer={mixer}",
                    *overrides,
                    "seed=19",
                    "t_max=8",
                    "batch_size=1",
                    "buffer_size=4",
                    "test_nepisode=1",
                    "test_interval=4",
                    "learner_log_interval=1",
                    "use_cuda=False",
                    "use_cuda_cnn_modules=False",
                    f"local_results_path={directory}",
                ],
                capture_output=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            (record,) = Path(directory).rglob("run.json")
            self.assertEqual(json.loads(record.read_bytes())["status"], "COMPLETED")
            config = json.loads((record.parent / "config.json").read_bytes())
            self.assertEqual(config["mixer"], mixer)
            loss = json.loads((record.parent / "metrics.json").read_bytes())["loss"]
            self.assertEqual(loss["steps"], [4, 8])
            self.assertEqual(len(loss["values"]), 2)
            self.assertTrue(all(math.isfinite(value) for value in loss["values"]))
            return config

    def test_qplex_qatten_cli_trains_from_preset(self) -> None:
        """Select Qatten through Sacred with only the mixer override for QPLEX.

        Returns:
            None. All attention settings must come from the QPLEX preset.
        """
        config = self._train_with_mixer("qplex", "qplex_qatten")
        self.assertTrue(config["use_advantage_attention"])
        self.assertEqual(config["adv_hypernet_layers"], 3)
        self.assertEqual(config["mixer_attention_heads"], 4)
        self.assertEqual(config["attention_logit_reg_coef"], 0.001)
        self.assertTrue(config["use_mixer_state_bias"])
        self.assertFalse(config["mask_inactive_agents_in_attention"])
        self.assertEqual(config["attention_key_mode"], "state")

    def test_qatten_cli_accepts_selected_q_keys(self) -> None:
        """Select nonlinear attention keys in a real Sacred training run.

        Returns:
            None. The recorded mode matches the override and both losses are finite.
        """
        config = self._train_with_mixer("qplex", "qplex_qatten", "attention_key_mode=selected_q")
        self.assertEqual(config["attention_key_mode"], "selected_q")

    def test_qmix_cli_accepts_preset_and_explicit_dimensions(self) -> None:
        """Train with a mixer-only override and with explicit QMIX settings.

        Returns:
            None. Sacred must accept and record all three architecture fields for
            both a shared IQL controller and a non-sharing VDN controller.
        """
        config = self._train_with_mixer("iql", "qmix")
        self.assertEqual(config["mixing_embed_dim"], 32)
        self.assertEqual(config["hypernet_layers"], 2)
        self.assertEqual(config["hypernet_hidden_dim"], 64)
        config = self._train_with_mixer(
            "vdn_ns",
            "qmix",
            "mixing_embed_dim=12",
            "hypernet_layers=2",
            "hypernet_hidden_dim=9",
        )
        self.assertEqual(config["mixing_embed_dim"], 12)
        self.assertEqual(config["hypernet_layers"], 2)
        self.assertEqual(config["hypernet_hidden_dim"], 9)

    def test_invalid_environment_fails_the_experiment_process(self) -> None:
        """Check that Sacred records the invalid backend even across Windows drives.

        Returns:
            None: The process must report the environment error and persist a failed
                run with a readable reference to the original or snapshotted source.
        """
        with tempfile.TemporaryDirectory() as directory:
            child = """
import sys
from pymarlzooplus import main
main.get_caller_path = lambda: sys.argv[1]
main.pymarlzooplus([
    "main.py",
    "--config=qmix",
    "--env-config=gymma",
    "--capture=no",
    "with",
    "env=unknown_backend",
    "env_args.key=fixture",
    "batch_size_run=1",
    "runner=episode",
    "use_cuda=False",
    "use_cuda_cnn_modules=False",
])
"""
            result = subprocess.run(
                [sys.executable, "-c", child, directory],
                capture_output=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=90,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unknown or unavailable environment", result.stdout + result.stderr)
            (record,) = Path(directory).rglob("run.json")
            run = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(run["status"], "FAILED")

            # Hosted Windows runners put the checkout on D: and temporary output on C:.
            # Sacred resolves each saved reference from the parent of the numbered run.
            results = record.parent.parent
            experiment = run["experiment"]
            original = Path(experiment["base_dir"]) / "main.py"
            saved = (results / dict(experiment["sources"])["main.py"]).resolve()
            if original.drive.casefold() == results.drive.casefold():
                self.assertEqual(saved, original.resolve())
            else:
                self.assertEqual(saved.parent, (results / "_sources").resolve())
                self.assertEqual(saved.read_bytes(), original.read_bytes())

    def test_real_experiments_and_qmix_training(self) -> None:
        """Check startup, metrics and learned weights for plain QMIX and all EOI modes.

        Returns:
            None: Both children train plain QMIX. The API selects EOI shaping and
                the CLI tests default exploration and explicit auxiliary gradients.
        """
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(os.environ.get("PYMARL_COMPAT_ARTIFACTS", temporary)) / "sacred"
            for mode in ("native", "missing"):
                with self.subTest(lookup=mode):
                    directory = base / mode
                    directory.mkdir(parents=True, exist_ok=True)
                    result = subprocess.run(
                        [sys.executable, "-m", "tests.helpers.sacred_smoke", str(directory), mode],
                        capture_output=True,
                        encoding="utf-8",
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                        timeout=180,
                    )
                    (directory / "smoke.log").write_text(
                        result.stdout + result.stderr,
                        encoding="utf-8",
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    report = json.loads((directory / "verified.json").read_text())
                    expected = "exploration" if mode == "missing" else "reward_shaping"
                    self.assertEqual(report["eoi_mode"], expected)
                    self.assertTrue(report["weights_changed"])
                    self.assertTrue(report["environment_closed"])
                    self.assertEqual(report["experiment_result"], 0.5)


if __name__ == "__main__":
    unittest.main()
