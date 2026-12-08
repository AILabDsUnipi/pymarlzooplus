"""Plotting regressions that run without training agents or importing PyTorch."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import numpy as np


def load_plot_utils(path, name):
    """Load plotting utilities from the selected path under an isolated module name."""
    # Import the plotting file directly: the package initializer loads training
    # dependencies that these tests do not need.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plot_utils = load_plot_utils(
    Path(__file__).resolve().parents[1] / "pymarlzooplus/utils/plot_utils.py",
    "plot_utils_under_test",
)


def make_results(style="plain", offset=0):
    """Create representative metric histories in the requested plain or serialized format."""

    def encode(values):
        """Encode synthetic metric values in the requested test representation."""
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
        "test_return_mean": [4.0 + offset, 6.0 + offset, 12.0 + offset],
        "test_return_std": [0.4, 0.6, 1.2],
        "ep_length_mean": [2.0, 2.0, 4.0],
        "test_ep_length_mean": [2.0, 3.0, 4.0],
        "loss": [3.0, 2.0, 1.0],
    }
    results = {}
    for key, values in series.items():
        results[key] = encode(values)
        results[key + "_T"] = [100, 200, 300]
    return results


def write_results(path, results, metrics_format=False):
    """Write synthetic experiment logs using the requested Sacred-compatible file layout."""
    path.mkdir(parents=True, exist_ok=True)
    if metrics_format:
        results = {
            key: {"values": value, "steps": results[key + "_T"]}
            for key, value in results.items()
            if not key.endswith("_T")
        }
    name = "metrics.json" if metrics_format else "info.json"
    (path / name).write_text(json.dumps(results), encoding="utf-8")


class TestMetricParsing(unittest.TestCase):
    """Verify supported metric encodings, missing values, and return normalization."""

    def test_numeric_sequences_and_zero_values(self):
        """Verify numeric sequences and zero values."""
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

    def test_serialized_and_mixed_metrics(self):
        """Verify serialized and mixed metrics."""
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

    def test_empty_or_unrecorded_metrics_are_skipped(self):
        """Verify empty or unrecorded metrics are skipped."""
        for values in (None, [], np.array([]), [{}], [{"value": 1}, {}]):
            with self.subTest(values=values):
                data = {"loss_T": [], "loss": values}
                self.assertEqual(plot_utils.get_mean_and_std_data(data, "loss"), (None, None, None))

    def test_unavailable_standard_deviations_preserve_means(self):
        """Verify unavailable standard deviations preserve means."""
        for values in (None, [], np.array([]), [{}], [0.2], [0.2] * 4):
            with self.subTest(values=values):
                data = make_results()
                data["return_std"] = values
                _, mean, std = plot_utils.get_mean_and_std_data(data, "return_mean")
                np.testing.assert_array_equal(mean, [2.0, 4.0, 8.0])
                self.assertIsNone(std)
        data.pop("return_std")
        self.assertIsNone(plot_utils.get_mean_and_std_data(data, "return_mean")[2])

    def test_normalized_returns(self):
        """Verify normalized returns."""
        for style in ("plain", "typed", "untyped", "mixed", "array"):
            with self.subTest(style=style):
                values = plot_utils.get_return_data(make_results(style))
                np.testing.assert_allclose(values[6], [1.0, 2.0, 2.0])
                np.testing.assert_allclose(values[7], [0.1, 0.2, 0.2])
                np.testing.assert_allclose(values[8], [2.0, 2.0, 3.0])
                np.testing.assert_allclose(values[9], [0.2, 0.2, 0.3])

    def test_return_normalization_without_valid_standard_deviations(self):
        """Verify return normalization without valid standard deviations."""
        for key, raw_index, normalized_index in (("return_std", 2, 7), ("test_return_std", 5, 9)):
            for invalid in (None, [], [{}], [0.2], [0.2] * 4):
                with self.subTest(key=key, invalid=invalid):
                    data = make_results()
                    data[key] = invalid
                    values = plot_utils.get_return_data(data)
                    self.assertIsNone(values[raw_index])
                    self.assertIsNone(values[normalized_index])
                    np.testing.assert_allclose(values[6], [1.0, 2.0, 2.0])
                    np.testing.assert_allclose(values[8], [2.0, 2.0, 3.0])
        data = make_results()
        del data["return_std"], data["test_return_std"]
        values = plot_utils.get_return_data(data)
        for index in (2, 5, 7, 9):
            self.assertIsNone(values[index])

    @unittest.skipUnless(
        os.environ.get("PYMARLZOOPLUS_PLOT_BASELINE"),
        "Set PYMARLZOOPLUS_PLOT_BASELINE to compare against main",
    )
    def test_valid_logs_match_main(self):
        """Verify valid logs match main."""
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

    def tearDown(self):
        """Close figures so rendering tests do not leak plotting state."""
        plot_utils.plt.close("all")

    def assert_nonempty_files(self, directory, names):
        """Assert that every expected rendered artifact exists and contains data."""
        for name in names:
            path = directory / name
            self.assertTrue(path.is_file(), str(path))
            self.assertGreater(path.stat().st_size, 0)

    def test_single_experiment_log_formats(self):
        """Verify single experiment log formats."""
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

    def test_single_experiment_with_partial_standard_deviations(self):
        """Verify single experiment with partial standard deviations."""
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

    def test_error_bands_are_independent_for_each_series(self):
        """Verify error bands are independent for each series."""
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

    def test_multiple_algorithms_and_benchmark_plots(self):
        """Verify multiple algorithms and benchmark plots."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pickle_paths = []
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
                pickle_name = "all_results_env=" + env + ".pkl"
                self.assert_nonempty_files(
                    output,
                    [
                        "return_mean_env=" + env + ".png",
                        "normalized_return_mean_env=" + env + ".png",
                        "best_rewards_env=" + env + ".csv",
                        pickle_name,
                    ],
                )
                pickle_paths.append(str(output / pickle_name))
            benchmark_output = root / "benchmark"
            benchmark_output.mkdir()
            plot_utils.plot_average_per_algo_for_all_tasks_of_a_benchmark(
                pickle_paths, "Regression benchmark", str(benchmark_output), True
            )
            pngs = list(benchmark_output.glob("*.png"))
            self.assertTrue(pngs)
            self.assertTrue(all(path.stat().st_size > 0 for path in pngs))
            self.assertEqual(plot_utils.plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
