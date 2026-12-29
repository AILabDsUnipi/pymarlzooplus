from __future__ import annotations

import copy
import importlib.util
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple, Union
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import yaml

from tests.helpers.paths import REPO_ROOT
from tests.helpers.warning_checks import expect_warning

if TYPE_CHECKING:
    from numpy import ndarray


def load_plot_utils(path: str, name: str) -> ModuleType:
    """Load plotting utilities from the selected path under an isolated module name.

    Args:
        path (str): Filesystem path used to load or save the requested configuration, model,
            image, or result data.
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.

    Returns:
        ModuleType: Isolated plotting module loaded from the requested file.
    """
    # Keep the renderer under test separate from the reference version on main.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plot_utils = load_plot_utils(
    REPO_ROOT / "pymarlzooplus/utils/plotting/plot_utils.py",
    "plot_utils_under_test",
)


def make_results(style: str = "plain", offset: float = 0) -> Dict[str, Any]:
    """Create a run with equal episode lengths within each logging window.

    Args:
        style: Plain numbers, typed or untyped Sacred records, mixed records or arrays.
        offset: Amount added to every episode's raw return to distinguish runs.

    Returns:
        Raw and normalized histories with matching step arrays for both streams.
    """

    def encode(
        values: List[float],
    ) -> Union[Sequence[Union[float, Dict[str, Any]]], ndarray]:
        """Encode synthetic metric values in the requested test representation.

        Args:
            values: Three scalar observations in time order.

        Returns:
            Values encoded according to the requested style.
        """
        if style == "typed":
            return [{"value": value, "dtype": "float32"} for value in values]
        if style == "untyped":
            return [{"value": value} for value in values]
        if style == "mixed":
            return [values[0], {"value": values[1]}, values[2]]
        if style == "array":
            return np.array(values)
        return values

    series = {
        "return_mean": [2.0 + offset, 4.0 + offset, 8.0 + offset],
        "return_std": [0.2, 0.4, 0.8],
        "normalized_return_mean": [1.0 + offset / 2, 2.0 + offset / 2, 2.0 + offset / 4],
        "normalized_return_std": [0.1, 0.2, 0.2],
        "test_return_mean": [4.0 + offset, 6.0 + offset, 12.0 + offset],
        "test_return_std": [0.4, 0.6, 1.2],
        "test_normalized_return_mean": [2.0 + offset / 2, 2.0 + offset / 3, 3.0 + offset / 4],
        "test_normalized_return_std": [0.2, 0.2, 0.3],
        "ep_length_mean": [2.0, 2.0, 4.0],
        "test_ep_length_mean": [2.0, 3.0, 4.0],
        "loss": [3.0, 2.0, 1.0],
    }
    results = {}
    for key, values in series.items():
        results[key] = encode(values)
        results[key + "_T"] = [100, 200, 300]
    return results


def write_results(path: str, results: Dict[str, Any], metrics_format: bool = False) -> None:
    """Write synthetic experiment logs using the requested Sacred-compatible file layout.

    Args:
        path (str): Filesystem path used to load or save the requested configuration, model,
            image, or result data.
        results (Dict[str, Any]): Structured value whose concrete fields or element types
            are determined by the calling code.
        metrics_format (bool): Whether to write the fixture using the metrics-format schema
            instead of info.json. Defaults to ``False``.

    Returns:
        None: No value is returned.
    """
    path.mkdir(parents=True, exist_ok=True)
    (path / "run.json").write_text(json.dumps({"status": "COMPLETED"}), encoding="utf-8")
    (path / "config.json").write_text("{}", encoding="utf-8")
    if metrics_format:
        results = {
            key: {"values": value, "steps": results[key + "_T"]}
            for key, value in results.items()
            if not key.endswith("_T")
        }
    name = "metrics.json" if metrics_format else "info.json"
    (path / name).write_text(json.dumps(results), encoding="utf-8")


def write_benchmark_task(
    path: Path,
    env_name: str,
    scores: Sequence[Tuple[str, float]],
) -> str:
    """Write the fields consumed by average mode for two evaluation steps.

    Args:
        path: Temporary JSON aggregate, independent of the recorded task name.
        env_name: Environment identifier exported by multiple mode.
        scores: Ordered algorithm labels and constant returns. A sequence allows
            deliberately duplicated labels in malformed input.

    Returns:
        The input path for the benchmark plotter.
    """
    results = []
    for _, score in scores:
        series = [None] * 10
        series[5] = [score, score]
        series[9] = [100, 200]
        results.append(series)
    data = {
        "version": 1,
        "env_name": env_name,
        "algo_names": [name for name, _ in scores],
        "all_results_list": results,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


class TestMetricParsing(unittest.TestCase):
    """Verify supported metric encodings, missing values, and return normalization."""

    def test_corrupt_info_is_not_hidden_by_metrics(self) -> None:
        """Surface a malformed Sacred history even when an alternate export exists.

        Returns:
            None: The parser reports the error in the selected file.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_results(root, make_results(), metrics_format=True)
            source = root / "info.json"
            source.write_text("{", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                plot_utils.read_json(str(source))

    def test_numeric_sequences_and_zero_values(self) -> None:
        """Verify numeric sequences and zero values.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for sequence in (list, tuple, np.array):
            for values in ([1.0, 3.0, 5.0], [0.0]):
                with self.subTest(sequence=sequence, values=values):
                    data = {
                        "score_mean_T": list(range(len(values))),
                        "score_mean": sequence(values),
                        "score_std": sequence([0.0] * len(values)),
                    }
                    x, mean, std = plot_utils.get_mean_and_std_data(data, "score_mean")
                    np.testing.assert_array_equal(x, data["score_mean_T"])
                    np.testing.assert_array_equal(mean, values)
                    np.testing.assert_array_equal(std, [0.0] * len(values))

    def test_serialized_and_mixed_metrics(self) -> None:
        """Verify serialized and mixed metrics.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for style in ("plain", "typed", "untyped", "mixed"):
            with self.subTest(style=style):
                data = make_results(style)
                original = copy.deepcopy(data)
                _, mean, std = plot_utils.get_mean_and_std_data(data, "return_mean")
                np.testing.assert_allclose(mean, [2.0, 4.0, 8.0])
                np.testing.assert_allclose(std, [0.2, 0.4, 0.8])
                if style == "typed":
                    self.assertEqual(mean.dtype, np.dtype("float32"))
                    self.assertEqual(std.dtype, np.dtype("float32"))
                self.assertEqual(data, original)

    def test_empty_or_unrecorded_metrics_are_skipped(self) -> None:
        """Verify empty or unrecorded metrics are skipped.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for values in (None, [], np.array([]), [{}], [{"value": 1}, {}]):
            with self.subTest(values=values):
                data = {"loss_T": [], "loss": values}
                self.assertEqual(plot_utils.get_mean_and_std_data(data, "loss"), (None, None, None))

    def test_unavailable_standard_deviations_preserve_means(self) -> None:
        """Verify unavailable standard deviations preserve means.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for values in (None, [], np.array([]), [{}], [0.2], [0.2] * 4):
            with self.subTest(values=values):
                data = make_results()
                data["return_std"] = values
                _, mean, std = plot_utils.get_mean_and_std_data(data, "return_mean")
                np.testing.assert_array_equal(mean, [2.0, 4.0, 8.0])
                self.assertIsNone(std)
        data.pop("return_std")
        self.assertIsNone(plot_utils.get_mean_and_std_data(data, "return_mean")[2])

    def test_normalized_returns(self) -> None:
        """Verify normalized returns.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for style in ("plain", "typed", "untyped", "mixed", "array"):
            with self.subTest(style=style):
                values = plot_utils.get_return_data(make_results(style))
                np.testing.assert_allclose(values[6], [1.0, 2.0, 2.0])
                np.testing.assert_allclose(values[7], [0.1, 0.2, 0.2])
                np.testing.assert_allclose(values[8], [2.0, 2.0, 3.0])
                np.testing.assert_allclose(values[9], [0.2, 0.2, 0.3])

    def test_raw_and_normalized_deviations_are_independent(self) -> None:
        """Omit only the band whose measurements are missing or misaligned.

        Returns:
            None. All means and the remaining deviations retain their logged values.
        """
        bands = {
            "return_std": 2,
            "test_return_std": 5,
            "normalized_return_std": 7,
            "test_normalized_return_std": 9,
        }
        for key, index in bands.items():
            for invalid in (None, [], [{}], [0.2], [0.2] * 4, "misaligned"):
                with self.subTest(key=key, invalid=invalid):
                    data = make_results()
                    if invalid == "misaligned":
                        data[key + "_T"] = [100, 200, 400]
                    else:
                        data[key] = invalid
                    values = plot_utils.get_return_data(data)
                    self.assertIsNone(values[index])
                    for other, position in bands.items():
                        if position != index:
                            np.testing.assert_allclose(values[position], data[other])
                    np.testing.assert_allclose(values[6], [1.0, 2.0, 2.0])
                    np.testing.assert_allclose(values[8], [2.0, 2.0, 3.0])
        data = make_results()
        for key in bands:
            del data[key], data[key + "_T"]
        values = plot_utils.get_return_data(data)
        for index in bands.values():
            self.assertIsNone(values[index])

    def test_return_histories_require_aligned_normalized_means(self) -> None:
        """Reject legacy or incomplete streams even when training is optional.

        Returns:
            None. Episode length averages cannot substitute for a missing series.
        """
        for prefix in ("", "test_"):
            key = prefix + "normalized_return_mean"
            for field, value in (
                (key, None),
                (key, []),
                (key, [1.0]),
                (key + "_T", None),
                (key + "_T", [100, 250, 300]),
            ):
                with self.subTest(field=field, value=value):
                    data = make_results()
                    if value is None:
                        del data[field]
                    else:
                        data[field] = value
                    with self.assertRaises(ValueError):
                        plot_utils.get_return_data(data, require_train=False)

    def test_older_sacred_logs_are_rejected_by_both_plot_modes(self) -> None:
        """Reject each Sacred file format when it only contains raw returns and lengths.

        Returns:
            None. Plotting fails with a message identifying the required metric.
        """
        for metrics_format in (False, True):
            with self.subTest(metrics=metrics_format), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = {k: v for k, v in make_results().items() if "normalized_" not in k}
                write_results(root / "1", data, metrics_format=metrics_format)
                with self.assertRaisesRegex(ValueError, "normalized_return_mean"):
                    plot_utils.plot_single_experiment_results(str(root / "1"), "QMIX", "fixture")
                with self.assertRaisesRegex(ValueError, "normalized_return_mean"):
                    plot_utils.plot_multiple_experiment_results(
                        [root],
                        ["QMIX"],
                        "fixture",
                        str(root / "plots"),
                        plot_train=False,
                        plot_legend_bool=False,
                    )

    @unittest.skipUnless(
        os.environ.get("PYMARLZOOPLUS_PLOT_BASELINE"),
        "Set PYMARLZOOPLUS_PLOT_BASELINE to compare against main",
    )
    def test_valid_logs_match_main(self) -> None:
        """Verify equal-length episode windows still match the original calculation.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        baseline = load_plot_utils(os.environ["PYMARLZOOPLUS_PLOT_BASELINE"], "plot_utils_baseline")
        for style in ("plain", "typed", "array"):
            with self.subTest(style=style):
                expected = baseline.get_return_data(make_results(style))
                actual = plot_utils.get_return_data(make_results(style))
                for old_values, new_values in zip(expected, actual):
                    np.testing.assert_allclose(new_values, old_values)
        for algo, color in baseline.PREDEFINED_MAP_ALGO_COLORS.items():
            self.assertEqual(plot_utils.PREDEFINED_MAP_ALGO_COLORS[algo], color)


class TestPlotRendering(unittest.TestCase):
    """Verify plot artifacts and independent uncertainty bands for metric series."""

    def tearDown(self) -> None:
        """Close figures so rendering tests do not leak plotting state.

        Returns:
            None: No value is returned.
        """
        plot_utils.plt.close("all")

    def assert_nonempty_files(self, directory: str, names: Sequence[str]) -> None:
        """Assert that every expected rendered artifact exists and contains data.

        Args:
            directory (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.
            names (Sequence[str]): Names selecting algorithms, environments, output files, or
                labels in the supplied order.

        Returns:
            None: No value is returned.
        """
        for name in names:
            path = directory / name
            self.assertTrue(path.is_file(), str(path))
            self.assertGreater(path.stat().st_size, 0)

    def test_module_loads_each_bundled_preset(self) -> None:
        """Run the package entry point for all modes without requiring saved training runs."""
        package = "pymarlzooplus.utils.plotting"
        for mode in ("single", "multiple", "average"):
            with self.subTest(mode=mode):
                preset = REPO_ROOT / "pymarlzooplus" / "config" / "plots" / f"{mode}.yaml"
                expected = yaml.safe_load(preset.read_text(encoding="utf-8"))
                with patch.object(sys, "argv", [package, mode]), patch(
                    f"{package}.plot_utils.plot_mode"
                ) as dispatch:
                    runpy.run_module(package, run_name="__main__")
                dispatch.assert_called_once_with(mode, str(preset), expected)

    def test_auxiliary_returns_have_distinct_plot_names(self) -> None:
        """Generate each train/test reward plot once and keep both learner metrics.

        Returns:
            None. No individual evaluation plot replaces or duplicates a combined figure.
        """
        with tempfile.TemporaryDirectory() as directory:
            data = make_results()
            for key in ("magic_target_return_mean", "returns_mean"):
                data[key] = [1.0, 2.0, 3.0]
                data[key + "_T"] = [100, 200, 300]
            write_results(Path(directory), data)
            with patch.object(plot_utils, "create_plot") as draw:
                plot_utils.plot_single_experiment_results(directory, "fixture", "env")
            names = [Path(call.args[3]).name for call in draw.call_args_list]
            for key in (
                "return_mean",
                "normalized_return_mean",
                "magic_target_return_mean",
                "returns_mean",
            ):
                self.assertEqual(names.count(key), 1, names)
            self.assertNotIn("test_return_mean", names)
            self.assertNotIn("test_normalized_return_mean", names)

    def test_uniform_skill_evaluation_has_separate_return_plots(self) -> None:
        """Check the MAVEN uniform pass independently of ordinary evaluation.

        Returns:
            None. The uniform policy gets its own pair of plots and must supply
            its own normalized history even when ordinary evaluation has one.
        """
        data = make_results()
        for key, value in (
            ("return_mean", 15.0),
            ("return_std", 5.0),
            ("normalized_return_mean", 1.25),
            ("normalized_return_std", 0.75),
        ):
            data["test_uni_" + key] = [value]
            data["test_uni_" + key + "_T"] = [300]
        with tempfile.TemporaryDirectory() as tmp, patch.object(plot_utils, "create_plot") as draw:
            plot_utils.plot_single_experiment_results(tmp, "MAVEN", "env", results_data=data)
            plots = {Path(call.args[3]).name: call for call in draw.call_args_list}
            labels = plots["normalized_return_mean"].kwargs["legend_labels"]
            self.assertEqual(labels, ["Train", "Test"])
            np.testing.assert_allclose(plots["test_uni_return_mean"].args[1], [[15.0]])
            uniform = plots["test_uni_normalized_return_mean"]
            np.testing.assert_allclose(uniform.args[1], [[1.25]])
            np.testing.assert_allclose(uniform.args[2], [[0.75]])
            del data["test_uni_normalized_return_mean"]
            with self.assertRaisesRegex(ValueError, "test_uni_normalized_return_mean"):
                plot_utils.plot_single_experiment_results(tmp, "MAVEN", "env", results_data=data)

    def test_happo_agent_metrics_are_distinct_plot_files(self) -> None:
        """Render the team loss and both agent losses from the same Sacred step.

        Returns:
            None. Each metric produces one file directly under the plots directory.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            data = {}
            losses = (("critic_loss", 2), ("agent_0/critic_loss", 1), ("agent_1/critic_loss", 3))
            for key, loss in losses:
                data[key] = [float(loss)]
                data[key + "_T"] = [100]
            write_results(path, data)
            plot_utils.plot_single_experiment_results(directory, "HAPPO", "fixture")
            self.assert_nonempty_files(
                path / "plots",
                ["critic_loss.png", "agent_0%2Fcritic_loss.png", "agent_1%2Fcritic_loss.png"],
            )

    def test_automatic_plots_use_the_final_history_before_sacred_writes_it(self) -> None:
        """Render a short evaluation and a training run whose last heartbeat is stale.

        Returns:
            None. Check the actual return timelines, per-step rewards and final duration
            without reading Sacred files or changing the supplied snapshot.
        """
        for evaluation in (True, False):
            with self.subTest(evaluation=evaluation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                if evaluation:
                    data = {
                        "test_return_mean": [np.float64(12)],
                        "test_return_mean_T": [200],
                        "test_normalized_return_mean": [3.5],
                        "test_normalized_return_mean_T": [200],
                    }
                else:
                    data = make_results()
                    write_results(root, {key: values[:1] for key, values in data.items()})
                    data.update(training_time_seconds=[1.5], training_time_seconds_T=[300])

                original = copy.deepcopy(data)
                with patch.object(plot_utils, "read_json") as read, patch.object(
                    plot_utils, "create_plot", wraps=plot_utils.create_plot
                ) as draw:
                    plot_utils.plot_single_experiment_results(tmp, "QMIX", "env", results_data=data)
                read.assert_not_called()
                self.assertEqual(data, original)
                plots = {Path(call.args[3]).name: call for call in draw.call_args_list}
                steps = [[200]] if evaluation else [[100, 200, 300], [100, 200, 300]]
                rewards = [[3.5]] if evaluation else [[1.0, 2.0, 2.0], [2.0, 2.0, 3.0]]
                np.testing.assert_array_equal(plots["return_mean"].args[0], steps)
                np.testing.assert_allclose(plots["normalized_return_mean"].args[1], rewards)
                if not evaluation:
                    np.testing.assert_array_equal(plots["training_time_seconds"].args[0], [[300]])
                    self.assert_nonempty_files(root / "plots", ["training_time_seconds.png"])

    def test_empty_snapshot_does_not_load_an_older_history(self) -> None:
        """Keep an explicitly empty run distinct from a request to replot saved data.

        Returns:
            None. Only the manual call renders the saved metrics.
        """
        with tempfile.TemporaryDirectory() as tmp:
            write_results(Path(tmp), make_results())
            with patch.object(plot_utils, "create_plot") as draw:
                plot_utils.plot_single_experiment_results(tmp, "QMIX", "env", results_data={})
                draw.assert_not_called()
                plot_utils.plot_single_experiment_results(tmp, "QMIX", "env")
                self.assertTrue(draw.called)

    def test_standalone_evaluation_draws_the_checkpoint_and_its_deviation(self) -> None:
        """Render a single checkpoint with and without a logged deviation.

        Returns:
            None. Inspect the saved plots' markers, evaluation labels and error bar
            bounds on both the episodic and per-step scales.
        """
        for with_std in (True, False):
            with self.subTest(with_std=with_std), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                # The two episodes earn 20 in 10 steps and 10 in 20 steps.
                data = {
                    "test_return_mean": [15.0],
                    "test_return_mean_T": [50000],
                    "test_normalized_return_mean": [1.25],
                    "test_normalized_return_mean_T": [50000],
                    "test_ep_length_mean": [15.0],
                    "test_ep_length_mean_T": [50000],
                    "episode": [20],
                    "episode_T": [50000],
                }
                if with_std:
                    data.update(
                        test_return_std=[5.0],
                        test_return_std_T=[50000],
                        test_normalized_return_std=[0.75],
                        test_normalized_return_std_T=[50000],
                    )
                write_results(root, data, metrics_format=not with_std)
                axes = {}
                save = plot_utils.plt.savefig

                def record(path: str) -> None:
                    """Retain the axes before the renderer closes the figure.

                    Args:
                        path: Output filename supplied to Matplotlib.

                    Returns:
                        None. The original renderer still writes the PNG.
                    """
                    axes[Path(path).stem] = plot_utils.plt.gca()
                    save(path)

                with patch.object(plot_utils.plt, "savefig", side_effect=record):
                    plot_utils.plot_single_experiment_results(tmp, "QMIX", "fixture")
                self.assert_nonempty_files(
                    root / "plots", ["return_mean.png", "normalized_return_mean.png"]
                )
                self.assertNotIn("test_return_mean", axes)
                self.assertNotIn("test_normalized_return_mean", axes)
                self.assertEqual(plot_utils.plt.get_fignums(), [])
                for metric, mean, width in (
                    ("return_mean", 15.0, 5.0 * 1.15),
                    ("normalized_return_mean", 1.25, 0.75 * 1.15),
                ):
                    axis = axes[metric]
                    self.assertEqual(axis.get_legend_handles_labels()[1], ["Test"])
                    markers = [line for line in axis.lines if line.get_marker() == "o"]
                    self.assertEqual(len(markers), 1)
                    np.testing.assert_array_equal(markers[0].get_xdata(), [50000])
                    np.testing.assert_allclose(markers[0].get_ydata(), [mean])
                    self.assertEqual(len(axis.collections), int(with_std))
                    if with_std:
                        np.testing.assert_allclose(
                            axis.collections[0].get_segments(),
                            [[[50000, mean - width], [50000, mean + width]]],
                        )

    def test_training_only_plots_use_the_training_timeline(self) -> None:
        """Plot a run without any evaluation episodes.

        Returns:
            None. Both return plots contain exactly the measured training series.
            A comparison requiring evaluation still rejects this input.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {k: v for k, v in make_results().items() if not k.startswith("test_")}
            write_results(root, data, metrics_format=True)
            with patch.object(plot_utils, "create_plot", wraps=plot_utils.create_plot) as draw:
                plot_utils.plot_single_experiment_results(tmp, "QMIX", "fixture")
            self.assert_nonempty_files(
                root / "plots", ["return_mean.png", "normalized_return_mean.png", "loss.png"]
            )
            plots = {Path(call.args[3]).name: call for call in draw.call_args_list}
            for metric, values in (
                ("return_mean", [2.0, 4.0, 8.0]),
                ("normalized_return_mean", [1.0, 2.0, 2.0]),
            ):
                call = plots[metric]
                self.assertEqual(call.kwargs["legend_labels"], ["Train"])
                np.testing.assert_array_equal(call.args[0], [[100, 200, 300]])
                np.testing.assert_allclose(call.args[1], [values])
            with self.assertRaisesRegex(ValueError, "evaluation"):
                plot_utils.get_return_data(data)

    def test_single_experiment_log_formats(self) -> None:
        """Verify single experiment log formats.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for algo, style, metrics_format in (
            ("QMIX", "plain", False),
            ("MAA2C", "typed", False),
            ("QPLEX", "untyped", True),
            ("MAPPO", "mixed", False),
        ):
            with self.subTest(algo=algo, style=style), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                results = make_results(style)
                results.update({"empty_metric": [], "empty_metric_T": []})
                write_results(path, results, metrics_format)
                plot_utils.plot_single_experiment_results(str(path), algo, "test_env")
                self.assert_nonempty_files(
                    path / "plots", ["return_mean.png", "normalized_return_mean.png", "loss.png"]
                )
                self.assertFalse((path / "plots/empty_metric.png").exists())
                self.assertEqual(plot_utils.plt.get_fignums(), [])

    def test_single_experiment_with_partial_standard_deviations(self) -> None:
        """Verify single experiment with partial standard deviations.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for key in ("return_std", "test_return_std"):
            for invalid in (None, [], [0.2]):
                with self.subTest(key=key, invalid=invalid), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp)
                    results = make_results()
                    results[key] = invalid
                    write_results(path, results)
                    plot_utils.plot_single_experiment_results(str(path), "QMIX", "test_env")
                    self.assert_nonempty_files(
                        path / "plots", ["return_mean.png", "normalized_return_mean.png"]
                    )

    def test_error_bands_are_independent_for_each_series(self) -> None:
        """Verify error bands are independent for each series.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for stds in ([None, [0.1, 0.2]], [[0.1, 0.2], None]):
            with self.subTest(stds=stds), tempfile.TemporaryDirectory() as tmp:
                with patch.object(
                    plot_utils.plt, "fill_between", wraps=plot_utils.plt.fill_between
                ) as fill:
                    plot_utils.create_plot(
                        [[1, 2], [1, 2]],
                        [[2, 3], [4, 5]],
                        stds,
                        str(Path(tmp) / "partial.png"),
                        "Steps",
                        "Return",
                        "QMIX",
                    )
                    self.assertEqual(fill.call_count, 1)
                self.assert_nonempty_files(Path(tmp), ["partial.png"])

    def test_plot_train_requires_a_boolean(self) -> None:
        """Keep quoted strings from selecting different series in the charts and CSV.

        Returns:
            None: Invalid configuration fails before reading or writing files.
        """
        with self.assertRaisesRegex(ValueError, "plot_train"):
            plot_utils.plot_multiple_experiment_results(
                ["source"], ["QMIX"], "fixture", "output", "false", False
            )

    def test_comparison_uses_normalized_means_and_spread_across_runs(self) -> None:
        """Distinguish variation between runs from variation within each run.

        Returns:
            None. Identical raw summaries give different per-step curves when the
            same two returns are paired with different episode lengths.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "plots"
            # Run 1 earns 10/10 and 20/20. Run 2 earns 20/10 and 10/20.
            for run, mean, std in (("1", 1.0, 0.0), ("2", 1.25, 0.75)):
                data = make_results()
                for prefix in ("", "test_"):
                    data[prefix + "return_mean"] = [15.0] * 3
                    data[prefix + "return_std"] = [5.0] * 3
                    data[prefix + "ep_length_mean"] = [15.0] * 3
                    data[prefix + "normalized_return_mean"] = [mean] * 3
                    data[prefix + "normalized_return_std"] = [std] * 3
                write_results(root / run, data, metrics_format=run == "2")
            with patch.object(plot_utils, "create_multiple_exps_plot"):
                plot_utils.plot_multiple_experiment_results(
                    [root],
                    ["QMIX"],
                    "paired",
                    str(output),
                    plot_train=True,
                    plot_legend_bool=False,
                )
            path = output / "all_results_env=paired.json"
            curves = json.loads(path.read_text(encoding="utf-8"))["all_results_list"][0]
            csv = pd.read_csv(output / "best_rewards_env=paired.csv", index_col=0)["QMIX"]
            for split, index in (("train", 2), ("test", 7)):
                self.assertEqual(curves[index], [1.125] * 3)
                self.assertEqual(curves[index + 1], [0.125] * 3)
                # The CSV reports two decimal places. JSON retains full precision.
                self.assertEqual(csv[f"{split}_norm_overall_mean_max_reward"], 1.12)
                self.assertEqual(csv[f"{split}_norm_overall_std_max_reward"], 0.12)

    def test_normalized_maximum_and_value_at_raw_maximum_are_separate(self) -> None:
        """Check distinct raw and normalized peaks through the whole CSV pipeline.

        Returns:
            None: Both train and evaluation rows identify the right points even when
            a higher return takes many more steps to earn.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = make_results()
            results["return_mean"] = [5.0, 12.0, 4.0]
            results["ep_length_mean"] = [1.0, 6.0, 2.0]
            results["normalized_return_mean"] = [5.0, 2.5, 2.0]
            results["test_return_mean"] = [10.0, 9.0, 3.0]
            results["test_ep_length_mean"] = [10.0, 1.0, 1.0]
            results["test_normalized_return_mean"] = [1.25, 9.0, 3.0]
            write_results(root / "1", results)
            output = root / "plots"
            with patch.object(plot_utils, "create_multiple_exps_plot"):
                plot_utils.plot_multiple_experiment_results(
                    [root], ["QMIX"], "peaks", str(output), True, False
                )
            csv = pd.read_csv(output / "best_rewards_env=peaks.csv", index_col=0)["QMIX"]
            for window in ("overall", "last_values"):
                self.assertEqual(csv[f"test_{window}_mean_max_reward"], 10)
                self.assertEqual(csv[f"train_{window}_mean_max_reward"], 12)
                self.assertEqual(csv[f"test_norm_{window}_mean_max_reward"], 9)
                self.assertEqual(csv[f"train_norm_{window}_mean_max_reward"], 5)
                self.assertEqual(csv[f"test_norm_{window}_mean_reward_at_raw_max"], 1.25)
                self.assertEqual(csv[f"train_norm_{window}_mean_reward_at_raw_max"], 2.5)

    def test_last_window_selects_each_runs_raw_peak_before_aggregation(self) -> None:
        """Check per-run selection, tie breaking and statistics on a shorter tail.

        Returns:
            None: Ties use the first raw maximum within each window. Normalized
            maxima and paired values are summarized independently across seeds.
        """
        raw = np.array([[30, 8, 8], [5, 6, 12]], dtype=float)
        normalized = np.array([[15, 2, 8], [5, 3, 1]], dtype=float)
        histories = [None] * 11 + [raw, normalized, raw, normalized]
        with tempfile.TemporaryDirectory() as tmp:
            plot_utils.calculate_mean_best_reward_over_multiple_experiments(
                [histories], tmp, ["QMIX"], "tail", n_last_values=2, plot_train=True
            )
            csv = pd.read_csv(Path(tmp) / "best_rewards_env=tail.csv", index_col=0)["QMIX"]
            self.assertTrue(csv.index.is_unique)
            for split in ("test", "train"):
                self.assertEqual(csv[f"{split}_norm_overall_mean_max_reward"], 10)
                self.assertEqual(csv[f"{split}_norm_overall_mean_reward_at_raw_max"], 8)
                self.assertEqual(csv[f"{split}_last_values_mean_max_reward"], 10)
                prefix = f"{split}_norm_last_values_"
                self.assertEqual(csv[prefix + "mean_max_reward"], 5.5)
                self.assertEqual(csv[prefix + "std_max_reward"], 2.5)
                for stat, expected in (
                    ("mean", 1.5),
                    ("std", 0.5),
                    ("median", 1.5),
                    ("25_percentile", 1.25),
                    ("75_percentile", 1.75),
                    ("min", 1.0),
                    ("max", 2.0),
                ):
                    self.assertEqual(csv[f"{prefix}{stat}_reward_at_raw_max"], expected)

    def test_training_time_csv_summarizes_runs_with_available_timings(self) -> None:
        """Aggregate one final duration per run and keep missing durations out of statistics.

        Returns:
            None: Checks CSV means, population standard deviations, counts, and reward rows
                using both Sacred log formats, including serialized scalars and zero time.
        """
        histories = {
            "QMIX": [[999.0, 10.0], [{"value": 30.0, "dtype": "float64"}], None],
            "MAA2C": [[0.0], [], [-1.0], [float("nan")], [float("inf")]],
            "QPLEX": [None, [], [{}]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for algo, runs in histories.items():
                for seed, durations in enumerate(runs, start=1):
                    results = make_results()
                    if durations is not None:
                        results["training_time_seconds"] = durations
                        results["training_time_seconds_T"] = [300] * len(durations)
                    write_results(root / algo / str(seed), results, metrics_format=seed % 2 == 0)
            output = root / "plots"
            # CSV generation still executes in full; figure rendering has separate tests.
            with patch.object(plot_utils, "create_multiple_exps_plot"):
                plot_utils.plot_multiple_experiment_results(
                    [root / algo for algo in histories],
                    list(histories),
                    "timing",
                    str(output),
                    plot_train=False,
                    plot_legend_bool=False,
                )
            data = pd.read_csv(output / "best_rewards_env=timing.csv", index_col=0)
            self.assertFalse(any(row.startswith("train_") for row in data.index))
            self.assertIn("test_norm_last_values_mean_reward_at_raw_max", data.index)
            for algo, mean, std, count in (("QMIX", 20.0, 10.0, 2), ("MAA2C", 0.0, 0.0, 1)):
                self.assertEqual(data.loc["training_time_mean_seconds", algo], mean)
                self.assertEqual(data.loc["training_time_std_seconds", algo], std)
                self.assertEqual(data.loc["training_time_num_runs", algo], count)
            self.assertTrue(pd.isna(data.loc["training_time_mean_seconds", "QPLEX"]))
            self.assertTrue(pd.isna(data.loc["training_time_std_seconds", "QPLEX"]))
            self.assertEqual(data.loc["training_time_num_runs", "QPLEX"], 0)
            np.testing.assert_array_equal(data.loc["test_overall_mean_max_reward"], 12.0)

    def test_only_completed_matching_settings_contribute_to_aggregates(self) -> None:
        """Filter before reading metrics and isolate unrelated groups and searches.

        Returns:
            None. Every skipped run has a warning identifying the exclusion reason.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run, group, search in [(1, "a", "new"), (2, "b", "new"), (3, "a", "old")]:
                path = root / str(run)
                write_results(path, make_results(offset=run))
                config = {"hypergroup": group, "search_id": search, "seed": run}
                (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            failed = root / "4"
            failed.mkdir()
            (failed / "run.json").write_text('{"status":"FAILED"}', encoding="utf-8")
            write_results(root / "5", make_results())
            (root / "5" / "run.json").unlink()
            with expect_warning(UserWarning, "FAILED"):
                groups = plot_utils._group_completed_runs(root, "A", "new", None)
            self.assertEqual(groups, {"A [a]": [root / "1"], "A [b]": [root / "2"]})
            with expect_warning(UserWarning, "different hypergroup"):
                chosen = plot_utils._group_completed_runs(root, "A", "new", "a")
            self.assertEqual(chosen, {"A": [root / "1"]})
            with expect_warning(UserWarning, r"run\.json"):
                groups = plot_utils._group_completed_runs(root, "A", None, None)
            self.assertNotIn(root / "5", [run for runs in groups.values() for run in runs])
            (root / "1" / "config.json").unlink()
            with expect_warning(UserWarning, r"config\.json"):
                remaining = plot_utils._group_completed_runs(root, "A", "new", None)
            self.assertEqual(list(remaining.values()), [[root / "2"]])

    def test_grouping_uses_effective_evaluation_counts(self) -> None:
        """Group repetitions by how many episodes they actually evaluate.

        Returns:
            None. Equivalent requests share a curve and duplicate-seed checks.
            A larger evaluation sample still represents a different setting.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run, seed, requested, effective in (
                (1, 42, 100, 96),
                (2, 43, 96, 96),
                (3, 42, 112, 112),
            ):
                path = root / str(run)
                write_results(path, make_results())
                config = {
                    "seed": seed,
                    "batch_size_run": 16,
                    "test_nepisode": effective,
                    "requested_test_nepisode": requested,
                }
                (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            groups = plot_utils._group_completed_runs(root, "MAGIC", None, None)
            self.assertCountEqual(list(groups.values()), [[root / "1", root / "2"], [root / "3"]])

            retry = root / "2" / "config.json"
            config = json.loads(retry.read_bytes())
            config["seed"] = 42
            retry.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate seed 42"):
                plot_utils._group_completed_runs(root, "MAGIC", None, None)

    def test_wandb_metadata_preserves_repetition_statistics(self) -> None:
        """Pool distinct seeds even when each run has different W&B metadata.

        Returns:
            None. The curve and CSV summarize all three runs in one group.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "plots"
            for seed in (1, 2, 3):
                path = root / str(seed)
                write_results(path, make_results(offset=seed))
                config = {
                    "seed": seed,
                    "wandb": {
                        "enable": True,
                        "resume": False,
                        "run_name": f"trial-{seed}",
                        "id": f"id-{seed}",
                        "notes": f"seed {seed}",
                        "tags": [f"tag-{seed}"],
                        "project": f"project-{seed}",
                        "entity": f"team-{seed}",
                        "save_dir": f"logs/{seed}",
                    },
                }
                (path / "config.json").write_text(json.dumps(config), encoding="utf-8")

            plot_utils.plot_multiple_experiment_results(
                [root],
                ["QMIX"],
                "fixture",
                str(output),
                plot_train=False,
                plot_legend_bool=True,
            )
            portable = output / "all_results_env=fixture.json"
            payload = json.loads(portable.read_text(encoding="utf-8"))
            self.assertEqual(payload["run_ids"], {"QMIX": ["1", "2", "3"]})
            (series,) = payload["all_results_list"]
            np.testing.assert_allclose(series[5], [6.0, 8.0, 14.0])
            np.testing.assert_allclose(series[6], np.std([1.0, 2.0, 3.0]))
            csv = pd.read_csv(output / "best_rewards_env=fixture.csv", index_col=0)
            self.assertEqual(list(csv.columns), ["QMIX"])
            self.assertEqual(csv.loc["test_overall_mean_max_reward", "QMIX"], 14.0)

    def test_wandb_grouping_preserves_settings_and_rejects_retries(self) -> None:
        """Reject a repeated seed even when a retry adds W&B notes.

        Returns:
            None. Logging controls and learning rates separate runs with the same seed.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = (
                {},
                {"lr": 0.0001},
                {"wandb": {"enable": True, "resume": False}},
                {"wandb": {"enable": False, "resume": False}},
                {"wandb": {"enable": True, "resume": True}},
            )
            for run, overrides in enumerate(settings, 1):
                path = root / str(run)
                write_results(path, make_results())
                config = {"seed": 42, "lr": 0.0005, **overrides}
                (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            groups = plot_utils._group_completed_runs(root, "QMIX", None, None)
            self.assertEqual(len(groups), len(settings))

            # A metadata-only W&B section still describes a retry of the first run.
            retry = root / "6"
            write_results(retry, make_results())
            config = {"seed": 42, "lr": 0.0005, "wandb": {"notes": "retry"}}
            (retry / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate seed 42"):
                plot_utils._group_completed_runs(root, "QMIX", None, None)

    def test_duplicate_effective_seed_cannot_bias_the_average(self) -> None:
        """A fixed environment seed overrides distinct launcher seeds in historical logs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run in (1, 2):
                path = root / str(run)
                write_results(path, make_results())
                config = {"seed": run, "env_args": {"seed": 42}, "hypergroup": "hp_grp_0"}
                (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate seed 42"):
                plot_utils.plot_multiple_experiment_results(
                    [root], ["QMIX"], "fixture", str(root / "plots"), False, False
                )
            # Reusing a seed across different settings is necessary for paired comparisons.
            config["hypergroup"] = "hp_grp_1"
            (root / "2" / "config.json").write_text(json.dumps(config), encoding="utf-8")
            groups = plot_utils._group_completed_runs(root, "A", None, None)
            self.assertEqual(len(groups), 2)

    def test_csv_and_portable_export_keep_last_shared_step(self) -> None:
        """A longer second history contributes its endpoint to both the CSV and plot."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "plots"
            histories = [([100, 200, 300], [0, 0, 0]), ([50, 100, 200, 300], [0, 0, 0, 100])]
            for index, (steps, values) in enumerate(histories, 1):
                results = make_results()
                for key in results:
                    if key.endswith("_T"):
                        results[key] = steps
                    else:
                        results[key] = values if "return_mean" in key else [1.0] * len(steps)
                write_results(root / str(index), results)
            with patch.object(plot_utils, "create_multiple_exps_plot"):
                plot_utils.plot_multiple_experiment_results(
                    [root], ["IPPO"], "fixture", str(output), False, False
                )
            csv = pd.read_csv(output / "best_rewards_env=fixture.csv", index_col=0)
            self.assertEqual(csv.loc["test_overall_mean_max_reward", "IPPO"], 50)
            portable = output / "all_results_env=fixture.json"
            payload = json.loads(portable.read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], 1)
            self.assertEqual(payload["run_ids"], {"IPPO": ["1", "2"]})
            self.assertEqual(payload["all_results_list"][0][5], [0, 0, 50])
            average = plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark
            average([str(portable)], "portable", str(output), False)
            obsolete = portable.with_suffix(".pkl")
            self.assertFalse(obsolete.exists())
            # Even a valid adjacent JSON file must not make an obsolete path work.
            with self.assertRaisesRegex(ValueError, "json aggregate"):
                average([str(obsolete)], "portable", str(output), False)
            for invalid in ({}, {"version": 0}, {"version": True}):
                portable.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Unknown plot format"):
                    average([str(portable)], "portable", str(output), False)

    def test_evaluation_only_comparison_without_shared_training_steps(self) -> None:
        """Preserve both evaluation curves if training is missing or disjoint.

        Returns:
            None. Verify the CSV and aligned JSON, plus strict training-mode checks.
        """
        for missing in (False, True):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                output = root / "plots"
                for seed in (1, 2):
                    data = make_results(offset=seed)
                    for metric in (
                        "return_mean",
                        "return_std",
                        "normalized_return_mean",
                        "normalized_return_std",
                        "ep_length_mean",
                    ):
                        if missing and seed == 2:
                            del data[metric], data[metric + "_T"]
                        else:
                            data[metric + "_T"] = [seed * 10 + i for i in range(3)]
                    write_results(root / str(seed), data)
                compare = plot_utils.plot_multiple_experiment_results
                compare([root], ["QMIX"], "fixture", str(output), False, False)
                csv = pd.read_csv(output / "best_rewards_env=fixture.csv", index_col=0)
                self.assertEqual(csv.loc["test_overall_mean_max_reward", "QMIX"], 13.5)
                self.assertFalse(any(row.startswith("train_") for row in csv.index))
                path = output / "all_results_env=fixture.json"
                curves = json.loads(path.read_text(encoding="utf-8"))["all_results_list"][0]
                self.assertEqual(curves[4], [])
                self.assertEqual(curves[5], [5.5, 7.5, 13.5])
                self.assertEqual(curves[10], 2)
                self.assertEqual(curves[11], [[], []])
                with self.assertRaisesRegex(ValueError, "training"):
                    compare([root], ["QMIX"], "fixture", str(output), True, False)

    def test_alignment_retains_brackets_and_handles_disjoint_ranges(self) -> None:
        """Cover both seed orders, a shared endpoint, and an empty intersection."""
        align = plot_utils.calculate_mean_and_std_of_multiple_exps
        for order in (1, -1):
            means, std, steps, count = align(
                [[1, 11], [1, 6]][::order],
                [[0, 10], [0, 5]][::order],
            )
            self.assertEqual(count, 2)
            np.testing.assert_array_equal(steps, [1, 6])
            np.testing.assert_array_equal(means, [0, 5])
            np.testing.assert_array_equal(std, [0, 0])
        means, std, steps, count = align([[5], [7]], [[2], [3]])
        self.assertEqual((len(means), len(std), len(steps), count), (0, 0, 0, 2))

    def test_benchmark_rejects_incomplete_coverage_in_either_order(self) -> None:
        """Require the same algorithm labels for all environments before rendering.

        Returns:
            None. Diagnostics identify the incomplete task even if it is listed first.
            A substituted algorithm also fails when the two label counts match.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "plots"
            scores = [("QMIX", 10), ("VDN", 9), ("IQL", 0)]
            first = write_benchmark_task(root / "a.json", "task_a", scores)
            second = write_benchmark_task(root / "b.json", "task_b", [("VDN", 10), ("IQL", 0)])
            third = write_benchmark_task(root / "c.json", "task_c", [("MAPPO", 5), *scores[1:]])
            average = plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark
            with patch.object(plot_utils.plt, "figure", wraps=plot_utils.plt.figure) as figure:
                for paths in ([first, second], [second, first], [first, third]):
                    with self.subTest(paths=paths):
                        with self.assertRaises(ValueError) as error:
                            average(paths, "incomplete", str(output), False)
                        if third in paths:
                            self.assertRegex(str(error.exception), "task_a.*MAPPO")
                            self.assertRegex(str(error.exception), "task_c.*QMIX")
                        else:
                            self.assertRegex(str(error.exception), "task_b.*QMIX")
                figure.assert_not_called()
            self.assertFalse(output.exists())

    def test_benchmark_rejects_duplicate_environments_and_labels(self) -> None:
        """Prevent repeated tasks or algorithm rows from changing benchmark weights.

        Returns:
            None. The environment name identifies a duplicate even in a renamed file.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = [("QMIX", 10), ("VDN", 9)]
            first = write_benchmark_task(root / "a.json", "task_a", scores)
            copy_path = write_benchmark_task(root / "copy.json", "task_a", scores)
            repeated = write_benchmark_task(root / "b.json", "task_b", [*scores, ("QMIX", 0)])
            average = plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark
            for other in (first, copy_path):
                with self.subTest(other=other), self.assertRaisesRegex(
                    ValueError, "Duplicate environment.*task_a"
                ):
                    average([first, other], "duplicate", tmp, False)
            with self.assertRaisesRegex(ValueError, "Duplicate algorithm.*QMIX.*task_b"):
                average([first, repeated], "duplicate", tmp, False)
            self.assertFalse((root / "benchmark=duplicate.png").exists())

    def test_benchmark_requires_identifiable_tasks_and_curves(self) -> None:
        """Reject unnamed tasks, invalid labels and rows without evaluation results.

        Returns:
            None. Each malformed aggregate fails before any output is written.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "task.json"
            source = write_benchmark_task(path, "task", [("QMIX", 1)])
            original = json.loads(path.read_text(encoding="utf-8"))
            average = plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark
            for field, value, reason in (
                ("env_name", None, "env_name"),
                ("env_name", "  ", "env_name"),
                ("algo_names", [""], "algorithm label"),
                ("algo_names", [None], "algorithm label"),
                ("all_results_list", [[]], "evaluation data"),
                ("all_results_list", [[[]] * 10], "evaluation steps and scores"),
            ):
                with self.subTest(field=field, value=value):
                    data = {**original, field: value}
                    path.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, reason):
                        average([source], "invalid", tmp, False)
            self.assertFalse((Path(tmp) / "benchmark=invalid.png").exists())

    def test_benchmark_matches_reordered_algorithms_by_label(self) -> None:
        """Average each algorithm over exactly two tasks regardless of row order.

        Returns:
            None. QMIX contributes 1 and 0, VDN contributes 0.9 and 1, and IQL
            contributes zero in both tasks. Each label appears once in the plot.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = [("QMIX", 10), ("VDN", 9), ("IQL", 0)]
            second = [("IQL", 0), ("VDN", 10), ("QMIX", 0)]
            paths = [
                write_benchmark_task(root / "a.json", "task_a", first),
                write_benchmark_task(root / "b.json", "task_b", second),
            ]
            average = plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark
            with patch.object(plot_utils.plt, "plot", wraps=plot_utils.plt.plot) as lines:
                average(paths, "complete", tmp, False)
            curves = {call.kwargs["label"]: call.args[1] for call in lines.call_args_list}
            self.assertEqual(lines.call_count, 3)
            np.testing.assert_allclose(curves["QMIX"], [0.5, 0.5])
            np.testing.assert_allclose(curves["VDN"], [0.95, 0.95])
            np.testing.assert_allclose(curves["IQL"], [0.0, 0.0])

    def test_task_averages_use_common_step_values(self) -> None:
        """Align different evaluation intervals by step regardless of input order.

        Returns:
            None. Both orders produce the same interpolated mean on the shared interval.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for last in (10, 100):
                path = root / f"task-{last}.json"
                series = [None] * 10
                series[5] = np.array([0.0, 1.0])
                series[9] = np.array([1, last])
                data = {
                    "version": 1,
                    "env_name": f"task-{last}",
                    "all_results_list": [series],
                    "algo_names": ["QMIX"],
                }
                path.write_text(json.dumps(data, default=np.ndarray.tolist), encoding="utf-8")
                paths.append(str(path))
            for order in (1, -1):
                with patch.object(plot_utils.plt, "plot", wraps=plot_utils.plt.plot) as lines:
                    plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark(
                        paths[::order],
                        "benchmark:example",
                        str(root),
                        plot_legend_bool=False,
                    )
                steps, values = lines.call_args.args
                np.testing.assert_array_equal(steps, [1, 10])
                np.testing.assert_allclose(values, [0, (1 + 9 / 99) / 2])

    def test_unicode_json_and_portable_plot_files(self) -> None:
        """Read UTF-8 logs and verify real files including suffixes on Windows."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = {"title": "\u03b1\u03b2\U0001f601"}
            source = root / "labels.json"
            for escaped in (False, True):
                source.write_text(json.dumps(labels, ensure_ascii=escaped), encoding="utf-8")
                self.assertEqual(plot_utils.base_read_json(str(source)), labels)
            write_results(root / "qmix" / "1", make_results())
            output = root / "plots"
            plot_utils.plot_multiple_experiment_results(
                [str(root / "qmix")],
                ["QMIX"],
                "lbforaging:example",
                str(output),
                plot_train=True,
                plot_legend_bool=False,
            )
            names = {path.name for path in output.iterdir()}
            for metric in ("return_mean", "normalized_return_mean"):
                filename = f"{metric}_env=lbforaging%3Aexample.png"
                self.assertIn(filename, names)
                self.assertEqual((output / filename).read_bytes()[:4], b"\x89PNG")
            csv_path = output / "best_rewards_env=lbforaging%3Aexample.csv"
            self.assertIn("QMIX", pd.read_csv(csv_path).columns)
            aggregate = output / "all_results_env=lbforaging%3Aexample.json"
            data = json.loads(aggregate.read_text(encoding="utf-8"))
            self.assertEqual(data["env_name"], "lbforaging:example")


    def test_benchmark_constant_task_and_distinct_evaluation_steps(self) -> None:
        """Average constant and varying tasks on each algorithm's own evaluation axis.

        The plot integration search evaluates QPLEX at steps 25 and 125 and MAA2C
        at step 250. All Cooperative Pong evaluations can score exactly 200.

        Returns:
            None: Real aggregate files must produce finite plotted means and bands.
                The constant task contributes zero to each two-task average.
        """
        evaluations = {
            "QPLEX": ([25, 125], [30.0, 10.0]),
            "MAA2C": ([250], [20.0]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_paths = []
            for task in ("pistonball", "pong"):
                for algorithm, (steps, scores) in evaluations.items():
                    results = make_results()
                    results["test_return_mean_T"] = steps
                    results["test_return_mean"] = (
                        scores if task == "pistonball" else [200.0] * len(steps)
                    )
                    results["test_return_std"] = [0.0] * len(steps)
                    results["test_return_std_T"] = steps
                    results["test_normalized_return_mean"] = [
                        score / 25 for score in results["test_return_mean"]
                    ]
                    results["test_normalized_return_mean_T"] = steps
                    results["test_normalized_return_std"] = [0.0] * len(steps)
                    results["test_normalized_return_std_T"] = steps
                    results["test_ep_length_mean"] = [25.0] * len(steps)
                    results["test_ep_length_mean_T"] = steps
                    results["training_time_seconds"] = [10.0]
                    write_results(root / task / algorithm / "1", results)
                output = root / task / "plots"
                with patch.object(plot_utils, "create_multiple_exps_plot"):
                    plot_utils.plot_multiple_experiment_results(
                        [str(root / task / name) for name in evaluations],
                        list(evaluations),
                        task,
                        str(output),
                        plot_train=False,
                        plot_legend_bool=False,
                    )
                json_paths.append(str(output / f"all_results_env={task}.json"))

            draw_lines = patch.object(plot_utils.plt, "plot", wraps=plot_utils.plt.plot)
            draw_bands = patch.object(
                plot_utils.plt,
                "fill_between",
                wraps=plot_utils.plt.fill_between,
            )
            with draw_lines as lines, draw_bands as bands:
                plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark(
                    json_paths,
                    "PettingZoo",
                    str(root),
                    plot_legend_bool=False,
                )
            curves = {call.kwargs["label"]: call.args for call in lines.call_args_list}
            x_qplex, y_qplex = curves["QPLEX"]
            x_maa2c, y_maa2c = curves["MAA2C"]
            np.testing.assert_allclose(x_qplex[[0, -1]], [25, 125])
            np.testing.assert_allclose(x_maa2c[[0, -1]], [250, 250])
            np.testing.assert_allclose(y_qplex, np.interp(x_qplex, [25, 125], [0.5, 0.0]))
            np.testing.assert_allclose(y_maa2c, 0.25)
            self.assertEqual(bands.call_count, 2)
            for band in bands.call_args_list:
                self.assertTrue(np.isfinite(band.args[1]).all())
                self.assertTrue(np.isfinite(band.args[2]).all())

    def test_multiple_algorithms_and_benchmark_plots(self) -> None:
        """Verify multiple algorithms and benchmark plots.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_paths = []
            for env_index, env in enumerate(("task_a", "task_b")):
                algo_paths = []
                for algo_index, (algo, style) in enumerate((("QMIX", "plain"), ("MAA2C", "typed"))):
                    algo_path = root / env / algo
                    algo_paths.append(str(algo_path))
                    for seed in (1, 2):
                        results = make_results(style, offset=seed + algo_index + env_index)
                        write_results(algo_path / str(seed), results, metrics_format=seed == 2)
                output = root / env / "plots"
                plot_utils.plot_multiple_experiment_results(
                    algo_paths,
                    ["QMIX", "MAA2C"],
                    env,
                    str(output),
                    plot_train=True,
                    plot_legend_bool=True,
                )
                json_name = "all_results_env=" + env + ".json"
                self.assert_nonempty_files(
                    output,
                    [
                        "return_mean_env=" + env + ".png",
                        "normalized_return_mean_env=" + env + ".png",
                        "best_rewards_env=" + env + ".csv",
                        json_name,
                    ],
                )
                json_paths.append(str(output / json_name))
            benchmark_output = root / "benchmark"
            benchmark_output.mkdir()
            plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark(
                json_paths, "Regression benchmark", str(benchmark_output), True
            )
            pngs = list(benchmark_output.glob("*.png"))
            self.assertTrue(pngs)
            self.assertTrue(all(path.stat().st_size > 0 for path in pngs))
            self.assertEqual(plot_utils.plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
