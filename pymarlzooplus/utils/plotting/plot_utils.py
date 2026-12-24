from __future__ import annotations

import json
import os
import random
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from pymarlzooplus.utils.runtime.path_utils import safe_path_component

if TYPE_CHECKING:
    from numpy import ndarray


PREDEFINED_MAP_ALGO_COLORS = {
    "QMIX": "#4169E1",  # Royal blue
    "QPLEX": "#32CD32",  # Lime green
    "MAA2C": "#FF6347",  # Tomato
    "MAPPO": "#40E0D0",  # Turquoise
    "HAPPO": "#AFEEEE",  # Pale turquoise (more vibrant than pastel green)
    "MAT-DEC": "#000000",  # Black
    "COMA": "#9370DB",  # Medium purple (richer than plum)
    "EOI": "#FFD700",  # Gold (bright alternative to yellow)
    "MASER": "#C71585",  # Medium violet red (stronger than light red)
    "EMC": "#A9A9A9",  # Dark gray (more visible than light gray)
    "CDS": "#964B00",  # Brown
    "MAVEN": "#FF69B4",  # Pink
    "CommFormer": "#008000",  # Green
    "MAGIC": "#00A6D6",  # Cyan
    "IQL": "#FF8C00",  # Dark orange
}


def _plot_custom_legend() -> None:
    """Show labels and colors for the actual series below the current figure.

    Returns:
        None: No value is returned.
    """
    # Use the actual curves so distinct hypergroups have visible legend entries.
    handles, labels = plt.gca().get_legend_handles_labels()
    patches = [
        plt.Line2D(
            [0],
            [0],
            color=line.get_color(),
            marker="o",
            markersize=10,
            label=algo,
            linestyle="None",
            markeredgewidth=1.5,
        )
        for algo, line in zip(labels, handles)
    ]
    plt.legend(
        handles=patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=6,
        frameon=False,
        fontsize="small",
        handletextpad=0.5,
        columnspacing=1,
    )


def base_read_json(json_path: str) -> Any:
    """Decode a UTF-8 JSON file.

    Args:
        json_path: Path to the requested file.

    Returns:
        Decoded JSON payload. Callers validate the expected metric schema.

    Raises:
        OSError: The file is missing or unreadable.
        ValueError: The file contains invalid JSON.
    """
    with open(json_path, encoding="utf-8") as file:
        return json.load(file)


def read_json(json_path: str) -> Dict[str, Any]:
    """Read Sacred return histories from a run directory.

    Args:
        json_path: Path to the run's info.json file.

    Returns:
        Metrics and their step histories, including those from Sacred's metrics.json
        when the run has no info.json.

    Raises:
        ValueError: The path is invalid or the selected JSON file is malformed.
        OSError: The selected file cannot be read.
    """
    source = Path(json_path)
    if source.name != "info.json":
        raise ValueError(f"Expected a path to info.json, got {source}")
    if source.exists():
        return base_read_json(json_path)

    metrics = base_read_json(str(source.with_name("metrics.json")))
    data = {}
    for key, series in metrics.items():
        data[key] = series["values"]
        data[key + "_T"] = series["steps"]
    return data


def create_plot(
    x_data: Union[ndarray, Sequence[float], Sequence[ndarray]],
    y_data_mean: Union[ndarray, Sequence[float], Sequence[ndarray]],
    y_data_std: Union[ndarray, Sequence[Optional[Union[float, ndarray]]]],
    path_to_save: str,
    x_label: str,
    y_label: str,
    plot_title: str,
    legend_labels: Optional[Sequence[str]] = None,
) -> None:
    """Plot each series on its own timeline and close the figure after saving.

    Single checkpoints have no line segment or shaded area. Show a marker and,
    when available, an error bar with the same half-width as the single-run bands
    (1.15 times the logged standard deviation).

    Args:
        x_data: Environment steps for each series.
        y_data_mean: Mean values at the corresponding steps.
        y_data_std: Matching standard deviations, or None for a series without them.
        path_to_save: Output filename. Matplotlib supplies its default extension.
        x_label: Horizontal axis label.
        y_label: Vertical axis label.
        plot_title: Figure title.
        legend_labels: Names in series order. Omit to hide the legend.

    Returns:
        None. Writes one figure to disk.

    Raises:
        AssertionError: The numbers of timelines, means and deviations differ.
        OSError: The figure cannot be written.
    """

    assert len(x_data) == len(y_data_mean), (
        f"'len(x_data)': {len(x_data)}, 'len(y_data_mean)': {len(y_data_mean)}"
    )
    assert len(y_data_std) == len(y_data_mean), (
        f"'len(y_data_std)': {len(y_data_std)}, 'len(y_data_mean)': {len(y_data_mean)}"
    )

    figure = plt.figure()
    try:
        for index, (steps, means, std) in enumerate(zip(x_data, y_data_mean, y_data_std)):
            label = None if legend_labels is None else legend_labels[index]
            single = np.size(steps) == 1
            (line,) = plt.plot(steps, means, "o" if single else "-", label=label)
            if std is None:
                continue

            # Match the mean's color even if an earlier series had no deviation.
            spread = 1.15 * np.asarray(std)
            if single:
                plt.errorbar(
                    steps,
                    means,
                    yerr=spread,
                    fmt="none",
                    ecolor=line.get_color(),
                    capsize=4,
                )
            else:
                values = np.asarray(means)
                plt.fill_between(
                    steps,
                    values - spread,
                    values + spread,
                    color=line.get_color(),
                    alpha=0.2,
                )

        if legend_labels is not None:
            plt.legend()
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(plot_title)
        plt.tight_layout()
        plt.savefig(path_to_save)
    finally:
        plt.close(figure)


def _extract_metric_values(metric_data: Dict[str, Any]) -> Optional[ndarray]:
    """Decode plain or Sacred-serialized metric values into a NumPy array.

    Return None for empty metrics or entries without recorded values. Serialized dtype metadata
    is preserved when present; numeric zero remains a valid observation.

    Args:
        metric_data (Dict[str, Any]): Metric series or per-experiment summaries keyed by the
            names used in the results files.

    Returns:
        Optional[ndarray]: Decode plain or Sacred-serialized metric values into a NumPy
            array.
    """
    if metric_data is None or len(metric_data) == 0:
        return None
    values = []
    dtype = None
    for item in metric_data:
        if isinstance(item, dict):
            if "value" not in item:  # No values recorded, skip this metric
                return None
            dtype = dtype or item.get("dtype", None)
            values.append(item["value"])
        else:
            values.append(item)
    return np.array(values, dtype=dtype)


def get_mean_and_std_data(
    results_data: Dict[str, Any], results_type: str
) -> Tuple[Optional[Sequence[float]], Optional[ndarray], Optional[ndarray]]:
    """Return timestamps, decoded means, and an optional matching standard-deviation series.

    Empty means return three None values. Missing or misaligned deviations suppress
    only the uncertainty band, preserving the mean curve.

    Args:
        results_data (Dict[str, Any]): Metric series or per-experiment summaries keyed by
            the names used in the results files.
        results_type (str): Name of the mean series to decode.

    Returns:
        Timestamps, decoded means and an optional matching standard-deviation series.

    Raises:
        KeyError: The requested metric or its step history is absent.
    """

    # Mean values
    x_data = results_data[results_type + "_T"]
    mean_data = _extract_metric_values(results_data[results_type])
    if mean_data is None:
        return None, None, None

    # Std values
    std_data_key = "_".join(results_type.split("_")[:-1]) + "_std"
    std_data = (
        None
        if std_data_key not in results_data.keys()
        else _extract_metric_values(results_data[std_data_key])
    )
    # A partial deviation series cannot define a matching uncertainty band.
    # Keep the valid mean curve and omit only that band.
    std_steps = results_data.get(std_data_key + "_T")
    if std_data is not None and (
        len(std_data) != len(mean_data)
        or (std_steps is not None and not np.array_equal(std_steps, x_data))
    ):
        std_data = None

    return x_data, mean_data, std_data


def _return_history(
    data: Dict[str, Any],
    prefix: str,
    required: bool,
) -> Tuple[ndarray, ndarray, Optional[ndarray], ndarray, Optional[ndarray]]:
    """Read paired raw and per-episode normalized statistics for one timeline.

    The aggregate return and length histories cannot recover the distribution
    of individual episode rates. Require the runner's recorded normalized means
    at the same steps as the raw means, even when the stream itself is optional.

    Args:
        data: Sacred metric histories, including step arrays and optional deviations.
        prefix: Empty for training, ``test_`` for evaluation or ``test_uni_`` for
            MAVEN's additional uniform skill evaluation.
        required: Whether the stream must be present.

    Returns:
        Steps, raw means and deviations, then means and deviations per step. Missing
        optional histories have zero points and unavailable deviations are None.

    Raises:
        ValueError: A required history is absent or the two series are misaligned.
    """
    reward = prefix + "return_mean"
    normalized = prefix + "normalized_return_mean"
    label = "evaluation" if prefix else "training"
    if not required and reward not in data and normalized not in data:
        return np.empty(0), np.empty(0), None, np.empty(0), None

    for key in (reward, normalized):
        if key not in data or key + "_T" not in data:
            raise ValueError(f"Missing {label} metric {key} or its steps. Use current runner logs.")
    steps, means, std = get_mean_and_std_data(data, reward)
    norm_steps, norm_means, norm_std = get_mean_and_std_data(data, normalized)
    if steps is None or not len(steps) or means is None or norm_means is None:
        raise ValueError(f"Missing {label} values for {reward} or {normalized}")
    if len(steps) != len(means) or len(steps) != len(norm_means):
        raise ValueError(f"Inconsistent {label} return and step counts")
    if not np.array_equal(steps, norm_steps):
        raise ValueError(f"Mismatched {label} steps for {reward} and {normalized}")
    return np.asarray(steps), means, std, norm_means, norm_std


def get_return_data(
    results_data: Dict[str, Any],
    *,
    require_train: bool = True,
) -> Tuple[
    ndarray,
    ndarray,
    Optional[ndarray],
    ndarray,
    ndarray,
    Optional[ndarray],
    ndarray,
    Optional[ndarray],
    ndarray,
    Optional[ndarray],
]:
    """Collect training and evaluation summaries with independent timelines.

    Args:
        results_data: Metric histories keyed by their Sacred names.
        require_train: Require training data in addition to the evaluation series.
            Evaluation-only comparisons still export training data when available.

    Returns:
        Steps, means and optional deviations for training followed by evaluation,
        then normalized means and deviations in the same order.

    Raises:
        ValueError: A required history is missing or the series lengths disagree.
    """
    train = _return_history(results_data, "", require_train)
    test = _return_history(results_data, "test_", True)
    return (*train[:3], *test[:3], *train[3:], *test[3:])


def plot_single_experiment_results(
    path_to_results: str,
    algo_name: str,
    env_name: str,
    *,
    results_data: Optional[Dict[str, Sequence[float]]] = None,
) -> None:
    """Save raw and per-step returns for each available series in a single run.

    Training and ordinary evaluation share a figure when both are present.
    MAVEN's uniform skill pass keeps separate figures. A standalone checkpoint
    has only evaluation statistics at the restored training step.
    Other metrics are saved individually. Encode grouped names such as
    ``agent_0/critic_loss`` as single filenames while keeping their original log keys.

    Args:
        path_to_results: Existing run directory in which to create the plots directory.
        algo_name: Algorithm label for the plot titles.
        env_name: Environment label for the plot titles.
        results_data: Snapshot of scalar histories and matching ``<key>_T`` step lists.
            Use the supplied histories as-is, even when empty. Omit this argument
            to regenerate plots from Sacred's info.json or metrics.json on disk.

    Returns:
        None. Writes figures to the run's plots directory.

    Raises:
        AssertionError: The run directory does not exist.
        ValueError: The supplied histories are malformed or have inconsistent sizes.
        OSError: The metrics cannot be read or a figure cannot be written.
    """

    assert os.path.exists(path_to_results), (
        f"The provided path to results does not exist! \n'path_to_results': {path_to_results}"
    )

    if results_data is None:
        results_data = read_json(os.path.join(path_to_results, "info.json"))

    plot_title = "Algo: " + algo_name + ", Env: " + env_name
    path_to_save_results = os.path.join(path_to_results, "plots")
    # Validate each recorded stream before writing figures. Keep the two MAVEN
    # policies distinct and reserve their exact metric names so the auxiliary
    # metric loop cannot overwrite a combined plot with just its training curve.
    return_groups = {}
    return_keys = set()
    for prefix, label, file_prefix in (
        ("", "Train", ""),
        ("test_", "Test", ""),
        ("test_uni_", "Test (uniform skills)", "test_uni_"),
    ):
        history = _return_history(results_data, prefix, required=False)
        if history[0].size:
            return_groups.setdefault(file_prefix, {})[label] = history
            return_keys.update((prefix + "return_mean", prefix + "normalized_return_mean"))

    os.makedirs(path_to_save_results, exist_ok=True)
    for file_prefix, histories in return_groups.items():
        steps, means, stds, per_step, per_step_stds = zip(*histories.values())
        for name, ylabel, values, deviations in (
            ("return_mean", "Episodic Reward", means, stds),
            ("normalized_return_mean", "Per-Step Episodic Reward", per_step, per_step_stds),
        ):
            create_plot(
                steps,
                values,
                deviations,
                os.path.join(path_to_save_results, file_prefix + name),
                "Steps",
                ylabel,
                plot_title,
                legend_labels=list(histories),
            )

    for results_type in results_data:
        # Keep unrelated learner metrics such as magic_target_return_mean separate.
        if (
            "_T" in results_type
            or "_std" in results_type
            or "episode" in results_type
            or results_type in return_keys
        ):
            continue

        x_data, mean_data, std_data = get_mean_and_std_data(results_data, results_type)
        if mean_data is None:
            continue
        ylabel = " ".join(part for part in results_type.split("_") if part != "mean")
        create_plot(
            [x_data],
            [mean_data],
            [std_data],
            os.path.join(path_to_save_results, safe_path_component(results_type)),
            "Steps",
            ylabel,
            plot_title,
        )


def calculate_mean_and_std_of_multiple_exps(
    x_data_list: Union[ndarray, Sequence[float], Sequence[ndarray]],
    mean_data_list: Union[ndarray, Sequence[float], Sequence[ndarray]],
) -> Tuple[Union[float, ndarray], Union[float, ndarray], ndarray, int]:
    """Aggregate repeated runs over their shared time horizon.

    Use the union of measured steps inside the intersection of the runs' ranges.
    Retain both interpolation neighbors even if a bracket falls outside that range.
    Disjoint ranges yield empty arrays, since extrapolation would invent measurements.

    Args:
        x_data_list (Union[ndarray, Sequence[float], Sequence[ndarray]]): Numeric metric
            samples aligned with the corresponding environment-step coordinates.
        mean_data_list (Union[ndarray, Sequence[float], Sequence[ndarray]]): Numeric metric
            samples aligned with the corresponding environment-step coordinates.

    Returns:
        Tuple[Union[float, ndarray], Union[float, ndarray], ndarray, int]: Tuple containing
            ``mean_data``, ``std_data``, ``common_timeline``, ``n_samples`` in that order.

    Raises:
        ValueError: A curve is empty, misaligned or has decreasing step coordinates.
    """
    timeline, aligned = _align_runs(x_data_list, mean_data_list)
    return aligned.mean(axis=0), aligned.std(axis=0), timeline, len(aligned)


def _align_runs(
    x_data_list: Union[ndarray, Sequence[float], Sequence[ndarray]],
    mean_data_list: Union[ndarray, Sequence[float], Sequence[ndarray]],
) -> Tuple[ndarray, ndarray]:
    """Align the plots and per-run CSV statistics on the same step coordinates.

    Args:
        x_data_list: Ordered training steps per run, including duplicate records.
        mean_data_list: One scalar metric per recorded step.

    Returns:
        The union of steps in the shared interval and interpolated [run, step]
        values. Keep the final record for a duplicate and never extrapolate.

    Raises:
        ValueError: A timeline is empty, unordered or inconsistent with its values.
    """
    if not len(x_data_list) or len(x_data_list) != len(mean_data_list):
        raise ValueError("Expected one timeline per nonempty result series")
    curves = []
    for steps, values in zip(x_data_list, mean_data_list):
        x, y = np.asarray(steps), np.asarray(values)
        if x.ndim != 1 or x.shape != y.shape or not x.size or np.any(x[1:] < x[:-1]):
            raise ValueError("Expected matching, nonempty curves ordered by training step")
        # Sacred may record multiple values at a step. Keep the final observation.
        last = np.r_[x[1:] != x[:-1], True]
        curves.append((x[last], y[last]))

    start = max(x[0] for x, _ in curves)
    end = min(x[-1] for x, _ in curves)
    timeline = np.unique(np.concatenate([x for x, _ in curves]))
    timeline = timeline[(timeline >= start) & (timeline <= end)]
    aligned = np.stack([np.interp(timeline, x, y) for x, y in curves])
    return timeline, aligned


def create_multiple_exps_plot(
    all_results: Dict[str, Any],
    path_to_save: str,
    plot_title: str,
    legend_labels: Sequence[str],  # Algorithm names
    env_name: str,
    plot_train: bool = True,
    plot_legend_bool: bool = False,
) -> None:
    """Plot aggregate training and evaluation curves for multiple algorithms and save the
    comparison artifacts.

    Args:
        all_results (Dict[str, Any]): Metric series or per-experiment summaries keyed by the
            names used in the results files.
        path_to_save (str): Filesystem path used to load or save the requested
            configuration, model, image, or result data.
        plot_title (str): Text displayed on the corresponding plot axis, figure title, or
            image-slider control.
        legend_labels (Sequence[str]): Names to display or aggregate, in the same order as
            the supplied result series.
        env_name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        plot_train (bool): Whether to enable the named diagnostic, rendering, recomputation,
            or plotting behavior. Defaults to ``True``.
        plot_legend_bool (bool): Whether to enable the named diagnostic, rendering,
            recomputation, or plotting behavior. Defaults to ``False``.

    Returns:
        None: No value is returned.
    """
    # Font size configuration
    title_fontsize = 18
    label_fontsize = 16

    # Set global parameters for font sizes
    mpl.rcParams["xtick.labelsize"] = 14  # X-axis tick label font size
    mpl.rcParams["ytick.labelsize"] = 14  # Y-axis tick label font size

    # Create new figures, one for returns and another one for per-set returns.
    plt.figure(1)
    plt.xlabel("Steps", fontsize=label_fontsize)
    plt.ylabel("Episodic Reward", fontsize=label_fontsize)
    plt.title(plot_title, fontsize=title_fontsize)

    plt.figure(2)
    plt.xlabel("Steps", fontsize=label_fontsize)
    plt.ylabel("Per-step Episodic Reward", fontsize=label_fontsize)
    plt.title(plot_title, fontsize=title_fontsize)

    lines = []  # To keep track of plot lines for legend
    plot_legends = []  # To keep track of plot legends
    extra_lines = []  # To track lines not in PREDEFINED_MAP_ALGO_COLORS
    extra_plot_legends = []  # To track labels not in PREDEFINED_MAP_ALGO_COLORS

    for alg_idx in range(len(all_results)):
        mean_data = all_results[alg_idx][0]
        std_data = all_results[alg_idx][1]
        norm_mean_data = all_results[alg_idx][2]
        norm_std_data = all_results[alg_idx][3]
        common_timeline = all_results[alg_idx][4]
        test_mean_data = all_results[alg_idx][5]
        test_std_data = all_results[alg_idx][6]
        norm_test_mean_data = all_results[alg_idx][7]
        norm_test_std_data = all_results[alg_idx][8]
        test_common_timeline = all_results[alg_idx][9]
        n_samples = all_results[alg_idx][10]

        # Check data consistency
        assert len(mean_data) == len(norm_mean_data) == len(common_timeline), (
            f"'len(mean_data)': {len(mean_data)}, "
            f"\n'len(norm_mean_data)': {len(norm_mean_data)}, "
            f"\n'len(common_timeline)': {len(common_timeline)}, "
        )
        assert len(test_mean_data) == len(norm_test_mean_data) == len(test_common_timeline), (
            f"'len(test_mean_data)': {len(test_mean_data)}, "
            f"\n'len(norm_test_mean_data)': {len(norm_test_mean_data)}, "
            f"\n'len(test_common_timeline)': {len(test_common_timeline)}, "
        )
        if std_data is not None:
            assert len(std_data) == len(norm_std_data) == len(common_timeline), (
                f"'len(std_data)': {len(std_data)}, "
                f"'len(norm_std_data)': {len(norm_std_data)}, "
                f"'len(common_timeline)': {len(common_timeline)}"
            )
            assert len(test_std_data) == len(norm_test_std_data) == len(test_common_timeline), (
                f"'len(test_std_data)': {len(test_std_data)}, "
                f"'len(norm_test_std_data)': {len(norm_test_std_data)}, "
                f"'len(test_common_timeline)': {len(test_common_timeline)}"
            )

        data_for_plots = [
            [
                mean_data,
                std_data,
                common_timeline,
                test_mean_data,
                test_std_data,
                test_common_timeline,
            ],
            [
                norm_mean_data,
                norm_std_data,
                common_timeline,
                norm_test_mean_data,
                norm_test_std_data,
                test_common_timeline,
            ],
        ]

        # Define the label to plot in legend
        plot_legend = (
            legend_labels[alg_idx] if plot_train is False else legend_labels[alg_idx] + "-test"
        )

        # Retrieve color based on 'plot_legend', or generate a random color if label is not in color_map
        color = PREDEFINED_MAP_ALGO_COLORS.get(plot_legend, f"#{random.randint(0, 0xFFFFFF):06x}")

        # Keep the used plot_legend
        if plot_legend in PREDEFINED_MAP_ALGO_COLORS:
            plot_legends.append(plot_legend)
        else:
            extra_plot_legends.append(plot_legend)

        for data_for_plot_idx, data_for_plot in enumerate(data_for_plots):
            # Set which figure to update
            plt.figure(data_for_plot_idx + 1)

            # Plot the test data
            (line,) = plt.plot(data_for_plot[5], data_for_plot[3], label=plot_legend, color=color)

            # Append to either main or extra lines list
            if plot_legend in PREDEFINED_MAP_ALGO_COLORS:
                if data_for_plot_idx == 0:
                    lines.append([])
                lines[-1].append([line])
            else:
                if data_for_plot_idx == 0:
                    extra_lines.append([])
                extra_lines[-1].append([line])

            # Add std if available
            if data_for_plot[4] is not None:
                # Calculate the upper and lower bounds of the standard deviation
                std_upper = np.array(data_for_plot[3]) + 1.15 * np.array(
                    data_for_plot[4]
                ) / np.sqrt(n_samples)  # 75%
                std_lower = np.array(data_for_plot[3]) - 1.15 * np.array(
                    data_for_plot[4]
                ) / np.sqrt(n_samples)  # 75%

                # Add a shaded area for the standard deviation
                plt.fill_between(data_for_plot[5], std_lower, std_upper, alpha=0.2, color=color)

            # Plot the train data
            if plot_train is True:
                train_plot_legend = legend_labels[alg_idx] + "-train"
                train_color = f"#{random.randint(0, 0xFFFFFF):06x}"
                (line,) = plt.plot(
                    data_for_plot[2], data_for_plot[0], label=train_plot_legend, color=train_color
                )

                # Append to either main or extra lines list
                # based on the 'plot_legend' since 'train_plot_legend'
                # is not in 'PREDEFINED_MAP_ALGO_COLORS' by default
                if plot_legend in PREDEFINED_MAP_ALGO_COLORS:
                    lines[-1][-1].append(line)
                else:
                    extra_lines[-1][-1].append(line)

                # Add std if available
                if data_for_plot[1] is not None:
                    # Calculate the upper and lower bounds of the standard deviation
                    std_upper = np.array(data_for_plot[0]) + np.array(data_for_plot[1])
                    std_lower = np.array(data_for_plot[0]) - np.array(data_for_plot[1])
                    # Add a shaded area for the standard deviation
                    plt.fill_between(
                        data_for_plot[2], std_lower, std_upper, alpha=0.2, color=train_color
                    )

    ## Custom legend creation
    legend_order = list(PREDEFINED_MAP_ALGO_COLORS.keys())
    legend_lines_fig_1 = []
    legend_lines_fig_2 = []
    # At first, it should be the lines which are listed in 'legend_order'
    for __plot_legend in legend_order:
        if __plot_legend in plot_legends:
            # Find the index of '__plot_legend' in 'plot_legends'
            _plot_legend_idx = plot_legends.index(__plot_legend)
            # Add the lines for figure 1
            legend_lines_fig_1.extend(lines[_plot_legend_idx][0])
            # Add the lines for figure 2
            legend_lines_fig_2.extend(lines[_plot_legend_idx][1])
    # Then should be all the rest lines (of algorithms not listed in 'legend_order')
    for _lines in extra_lines:
        # Add the lines for figure 1
        legend_lines_fig_1.extend(_lines[0])
        # Add the lines for figure 2
        legend_lines_fig_2.extend(_lines[1])

    # Adding legend, save, and close
    plt.figure(1)
    plt.tight_layout()
    if plot_legend_bool:
        _plot_custom_legend()

    label = safe_path_component(env_name)
    path_to_save_plot = os.path.join(path_to_save, f"return_mean_env={label}.png")
    plt.savefig(path_to_save_plot, bbox_inches="tight")
    plt.close()

    plt.figure(2)
    plt.tight_layout()
    if plot_legend_bool:
        _plot_custom_legend()

    path_to_save_plot = os.path.join(path_to_save, f"normalized_return_mean_env={label}.png")
    plt.savefig(path_to_save_plot, bbox_inches="tight")
    plt.close()

    # Resetting the following parameters to their default values
    mpl.rcParams["xtick.labelsize"] = mpl.rcParamsDefault["xtick.labelsize"]
    mpl.rcParams["ytick.labelsize"] = mpl.rcParamsDefault["ytick.labelsize"]


def calculate_mean_best_reward_over_multiple_experiments(
    all_results: Sequence[Sequence[Any]],
    path_to_save: str,
    algo_names: Sequence[str],
    env_name: str,
    n_last_values: int = 50,
    training_times: Optional[Sequence[Sequence[float]]] = None,
    *,
    plot_train: bool,
) -> None:
    r"""Save return statistics and optional training-time summaries for each algorithm.

    Select each run's best values separately for each requested split, over the
    full aligned history and its final ``n_last_values`` points. Normalized ``max_reward``
    rows maximize return per step. Normalized ``reward_at_raw_max`` rows use the first
    point with the highest raw return in that window. This distinction matters when
    episode lengths vary. Aggregate the selected values across runs only afterwards.

    When durations are supplied, append their mean, population standard
    deviation (``ddof=0``), and count to the same CSV. For durations :math:`t_1,\ldots,t_N`,
    the mean is :math:`\bar{t}=N^{-1}\sum_i t_i` and the standard deviation is
    :math:`\sqrt{N^{-1}\sum_i(t_i-\bar{t})^2}`. An empty set produces blank time cells
    and a count of zero; a single duration has zero standard deviation.

    Args:
        all_results (Sequence[Sequence[Any]]): Algorithm summaries assembled by
            :func:`plot_multiple_experiment_results`, in the same order as ``algo_names``.
            Positions 11 through 14 contain the individual runs' training, normalized
            training, evaluation, and normalized evaluation return histories.
        path_to_save (str): Existing directory in which to write the CSV.
        algo_names (Sequence[str]): Algorithm names used as CSV columns.
        env_name (str): Environment identifier included in the CSV filename.
        n_last_values (int): Number of final points in each split included in the reported
            terminal-performance statistics. Defaults to ``50``.
        training_times (Optional[Sequence[Sequence[float]]]): Finite, nonnegative training
            durations in seconds, grouped in ``algo_names`` order. Each completed run
            contributes one duration. Missing durations are omitted from these groups.
            Defaults to ``None``, which omits the timing rows for direct callers.
        plot_train: Include training scores alongside evaluation scores. Durations
            are independent of this setting.

    Returns:
        None: Writes ``best_rewards_env=<env_name>.csv`` with metrics as rows.

    Raises:
        ValueError: Reward or training-time groups do not match the algorithm columns.
    """

    def summarize(values: ndarray) -> Dict[str, float]:
        """Aggregate one selected value per run.

        Args:
            values: One-dimensional array of returns for a single split and window.

        Returns:
            Dict[str, float]: Unrounded statistics across runs, using population deviation.
        """
        lower, upper = np.percentile(values, [25, 75])
        return {
            "mean": np.mean(values),
            "std": np.std(values),
            "median": np.median(values),
            "25_percentile": lower,
            "75_percentile": upper,
            "min": np.min(values),
            "max": np.max(values),
        }

    if len(all_results) != len(algo_names):
        raise ValueError("Expected one reward history group per algorithm column")
    windows = (("overall", slice(None)), ("last_values", slice(-n_last_values, None)))
    columns: Dict[str, Dict[str, float]] = {}
    for name, results in zip(algo_names, all_results):
        # Each pair shares one aligned timeline. Train and test can have different lengths.
        train, train_norm, test, test_norm = (np.asarray(results[i]) for i in range(11, 15))
        metrics: Dict[str, float] = {}

        # Keep raw and normalized scores separate from the independent timing rows.
        for prefix, values, ranking, suffix in (
            ("test", test, test, "max_reward"),
            ("train", train, train, "max_reward"),
            ("test_norm", test_norm, test_norm, "max_reward"),
            ("train_norm", train_norm, train_norm, "max_reward"),
            ("test_norm", test_norm, test, "reward_at_raw_max"),
            ("train_norm", train_norm, train, "reward_at_raw_max"),
        ):
            if not plot_train and prefix in ("train", "train_norm"):
                continue
            for window, span in windows:
                # Apply the same slice before indexing so tail indices stay relative to the tail.
                best = np.argmax(ranking[:, span], axis=1)
                selected = values[:, span][np.arange(len(best)), best]
                for stat, value in summarize(selected).items():
                    metrics[f"{prefix}_{window}_{stat}_{suffix}"] = round(value, 2)
        columns[name] = metrics
    df = pd.DataFrame(columns)

    if training_times is not None:
        if len(training_times) != len(algo_names):
            raise ValueError("Training-time groups must match the algorithm columns")
        # Allocate the rows before assignment. Some logs have no timing metric,
        # and pandas versions differ in type inference when appending all-NaN rows.
        df = df.reindex(
            list(df.index) + [
                "training_time_mean_seconds",
                "training_time_std_seconds",
                "training_time_num_runs",
            ]
        )
        df.loc["training_time_mean_seconds"] = [
            np.mean(durations) if len(durations) else np.nan for durations in training_times
        ]
        df.loc["training_time_std_seconds"] = [
            np.std(durations, ddof=0) if len(durations) else np.nan for durations in training_times
        ]
        df.loc["training_time_num_runs"] = [len(durations) for durations in training_times]

    # Save reward and timing statistics together.
    file_path = os.path.join(path_to_save, f"best_rewards_env={safe_path_component(env_name)}.csv")
    df.to_csv(file_path)


def _group_completed_runs(
    root: Path,
    name: str,
    search_id: Optional[str],
    hypergroup: Optional[str],
) -> Dict[str, List[Path]]:
    """Select completed training repetitions and partition distinct experiments.

    Args:
        root: Sacred directory for one algorithm and environment.
        name: Base plot label.
        search_id: Restrict results to this search when supplied.
        hypergroup: Optional setting to select within a search.

    Returns:
        Labels and their ordered run directories. Runs that differ only in seeds,
        requested evaluation counts or W&B metadata share a curve. Effective
        episode counts and W&B enable and resume settings stay distinct.

    Raises:
        ValueError: No eligible training logs remain or a setting repeats a known seed.
    """
    groups: Dict[Tuple[str, str], List[Path]] = {}
    seen_seeds: Dict[Tuple[str, str, int], Path] = {}
    paths = [path for path in root.iterdir() if path.is_dir() and path.name.isdecimal()]
    for path in sorted(paths, key=lambda item: int(item.name)):
        record = path / "run.json"
        config_path = path / "config.json"
        reason = ""
        config = {}
        try:
            status = json.loads(record.read_text(encoding="utf-8")).get("status")
            if status != "COMPLETED":
                reason = f"status={status}"
            else:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    reason = "invalid config.json"
        except (OSError, ValueError, AttributeError) as error:
            reason = str(error)
        if not reason:
            if config.get("evaluate") or config.get("save_replay") or config.get("save_video"):
                reason = "evaluation or replay"
            elif search_id is not None and config.get("search_id") != search_id:
                reason = "different search"
            elif hypergroup is not None and config.get("hypergroup") != hypergroup:
                reason = "different hypergroup"
        if reason:
            warnings.warn(f"Excluded {path}: {reason}", stacklevel=2)
            continue

        # A manual launch can have no group label. Compare the effective
        # settings too, so different learning rates cannot share a curve.
        seed = config.pop("seed", None)
        if isinstance(config.get("env_args"), dict):
            seed = config["env_args"].pop("seed", seed)

        # Only the effective test_nepisode changes the evaluation sample size.
        config.pop("requested_test_nepisode", None)

        # Run labels and storage details can vary by seed. Remove them from this
        # in-memory copy so renaming a retry cannot bypass duplicate seed detection.
        wandb_config = config.get("wandb")
        if isinstance(wandb_config, dict):
            for field in ("run_name", "id", "notes", "tags", "project", "entity", "save_dir"):
                wandb_config.pop(field, None)
            if not wandb_config:
                config.pop("wandb")

        group = str(config.get("hypergroup") or "manual")
        key = (group, json.dumps(config, sort_keys=True))
        # A retry must not give one seed extra weight.
        if type(seed) is int:
            repetition = (*key, seed)
            if repetition in seen_seeds:
                raise ValueError(
                    f"Duplicate seed {seed} in {seen_seeds[repetition]} and {path}. "
                    "Select distinct repetitions for this setting."
                )
            seen_seeds[repetition] = path
        groups.setdefault(key, []).append(path)

    if not groups:
        raise ValueError(f"No matching completed training runs for {name} in {root}")
    selected = {}
    for (group, _), runs in groups.items():
        label = name if len(groups) == 1 else f"{name} [{group}]"
        if label in selected:
            label = f"{label} (run {runs[0].name})"
        selected[label] = runs
    return selected


def plot_multiple_experiment_results(
    paths_to_results: Sequence[Union[str, Path]],
    algo_names: Sequence[str],
    env_name: str,
    path_to_save: str,
    plot_train: bool,
    plot_legend_bool: bool,
    *,
    search_id: Optional[str] = None,
    hypergroup: Optional[str] = None,
) -> None:
    """Compare repeated runs and save return plots, a statistics CSV, and a JSON aggregate.

    Each numbered run needs ``config.json``, a ``COMPLETED`` status in ``run.json``,
    and paired raw and normalized histories in ``info.json`` or ``metrics.json``.
    Each run contributes one mean per aligned step. The comparison bands show
    the population deviation across runs, independent of within-run deviations.
    The CSV includes the mean and population standard deviation of
    ``training_time_seconds`` across runs, plus the number of available durations. Only
    each run's final duration contributes, provided it is finite and nonnegative. Completed runs
    without this metric still contribute return data. Failed runs are always excluded.

    Args:
        paths_to_results (Sequence[Union[str, Path]]): Algorithm result directories, each
            containing numbered run directories, in the same order as ``algo_names``.
        algo_names (Sequence[str]): Algorithm labels for plot legends and CSV columns.
        env_name (str): Environment identifier used in plot titles and output filenames.
        path_to_save (str): Output directory, created if it does not exist.
        plot_train (bool): Whether to include training returns alongside evaluation returns
            in the plots and CSV. Timing rows are always included.
        plot_legend_bool (bool): Whether to display the plot legend.
        search_id: Optional search identifier recorded by the local launcher.
        hypergroup: Limit each algorithm to this setting when supplied.

    Returns:
        None: Writes plots, ``best_rewards_env=<env_name>.csv``, and
            a versioned JSON aggregate including run IDs and both aligned histories.
            In evaluation-only mode an unavailable training history has an empty
            timeline and one empty row per run. Evaluation still uses every run.

    Raises:
        ValueError: Invalid plot settings, no eligible runs or incompatible histories.
    """
    if type(plot_train) is not bool:
        raise ValueError("plot_train must be true or false")
    if not paths_to_results or len(paths_to_results) != len(algo_names):
        raise ValueError("Provide one label per nonempty algorithm directory")
    selected = {}
    for path, name in zip(paths_to_results, algo_names):
        groups = _group_completed_runs(Path(path), name, search_id, hypergroup)
        if selected.keys() & groups.keys():
            raise ValueError("Algorithm and group labels must be unique")
        selected.update(groups)

    algo_names = list(selected)
    all_results = []
    all_training_times = []
    for label, path_to_exps in selected.items():
        x_return_data_list = []
        return_mean_data_list = []
        x_test_return_data_list = []
        test_return_mean_data_list = []
        normalized_return_mean_data_list = []
        test_normalized_return_mean_data_list = []
        training_times = []
        for path_to_exp in path_to_exps:
            # Get results
            path_to_info_json = os.path.join(path_to_exp, "info.json")
            results_data = read_json(path_to_info_json)

            # Use the final scalar once per run; Sacred's full run duration has a different
            # scope because it also includes initialization and post-training work.
            duration_values = _extract_metric_values(results_data.get("training_time_seconds"))
            if duration_values is not None:
                duration = float(duration_values[-1])
                if np.isfinite(duration) and duration >= 0:
                    training_times.append(duration)

            try:
                histories = get_return_data(results_data, require_train=plot_train)
            except ValueError as error:
                raise ValueError(f"Invalid return history in {path_to_exp}. {error}") from error
            (
                x_return_data,
                return_mean_data,
                _,
                x_test_return_data,
                test_return_mean_data,
                _,
                normalized_return_mean_data,
                _,
                test_normalized_return_mean_data,
                _,
            ) = histories

            # Keep returns to compute their mean and std
            x_return_data_list.append(x_return_data)
            return_mean_data_list.append(return_mean_data)
            x_test_return_data_list.append(x_test_return_data)
            test_return_mean_data_list.append(test_return_mean_data)
            normalized_return_mean_data_list.append(normalized_return_mean_data)
            test_normalized_return_mean_data_list.append(test_normalized_return_mean_data)

        all_training_times.append(training_times)
        if all(len(steps) for steps in x_return_data_list):
            common_timeline, train = _align_runs(x_return_data_list, return_mean_data_list)
            _, norm_train = _align_runs(x_return_data_list, normalized_return_mean_data_list)
        else:
            # Keep one empty row per seed. Averaging a subset would change the
            # population represented by the training and evaluation curves.
            common_timeline = np.empty(0)
            train = norm_train = np.empty((len(path_to_exps), 0))
        test_common_timeline, test = _align_runs(
            x_test_return_data_list, test_return_mean_data_list
        )
        _, norm_test = _align_runs(x_test_return_data_list, test_normalized_return_mean_data_list)
        if plot_train and not common_timeline.size:
            raise ValueError(f"No overlapping training steps for {label}")
        if not test_common_timeline.size:
            raise ValueError(f"No overlapping evaluation steps for {label}")
        all_results.append(
            [
                train.mean(axis=0),
                train.std(axis=0),
                norm_train.mean(axis=0),
                norm_train.std(axis=0),
                common_timeline,
                test.mean(axis=0),
                test.std(axis=0),
                norm_test.mean(axis=0),
                norm_test.std(axis=0),
                test_common_timeline,
                len(test),
                train,
                norm_train,
                test,
                norm_test,
            ]
        )

    # ---------------- Aggregate plots and benchmark exports ---------------- #
    plot_title = env_name
    if os.path.exists(path_to_save) is False:
        os.makedirs(path_to_save)
    create_multiple_exps_plot(
        all_results,
        path_to_save,
        plot_title,
        algo_names,
        env_name,
        plot_train=plot_train,
        plot_legend_bool=plot_legend_bool,
    )

    # Save return statistics and training-time mean, standard deviation, and run count.
    calculate_mean_best_reward_over_multiple_experiments(
        all_results,
        path_to_save,
        algo_names,
        env_name,
        training_times=all_training_times,
        plot_train=plot_train,
    )

    # Preserve the aligned histories and exact run selection for benchmark comparisons.
    label = safe_path_component(env_name)
    aggregate = Path(path_to_save) / f"all_results_env={label}.json"
    payload = {
        "version": 1,
        "all_results_list": all_results,
        "algo_names": algo_names,
        "env_name": env_name,
        "run_ids": {key: [path.name for path in runs] for key, runs in selected.items()},
        "search_id": search_id,
    }
    with aggregate.open("w", encoding="utf-8") as file:
        json.dump(payload, file, default=np.ndarray.tolist, allow_nan=False)
    # -------------- End Aggregate plots and benchmark exports -------------- #

    print(f"\nMultiple-experiment plots created successfully! \nSaved at: {path_to_save}")


def _load_benchmark_curves(
    paths_to_json_results: Sequence[str],
) -> Dict[str, List[Tuple[ndarray, ndarray]]]:
    """Collect one normalized evaluation curve per algorithm and distinct task.

    Args:
        paths_to_json_results: One versioned JSON aggregate per task, produced by
            ``plot_multiple_experiment_results``. Entries in ``all_results_list``
            follow ``algo_names``, with evaluation means at index 5 and steps at 9.

    Returns:
        Algorithm labels in first-file order, each mapped to (steps, scores) pairs
        in task order. Each pair keeps its own evaluation schedule.

    Raises:
        ValueError: Aggregates are invalid, repeat an environment or algorithm label,
            or cover different algorithms.
    """
    if not paths_to_json_results:
        raise ValueError("Provide at least one JSON aggregate in paths_to_json_results")
    curves: Dict[str, List[Tuple[ndarray, ndarray]]] = {}
    coverage: Dict[str, Set[str]] = {}
    for path in paths_to_json_results:
        source = Path(path)
        if source.suffix != ".json":
            raise ValueError(f"Expected a .json aggregate from multiple, got {source}")
        data = json.loads(source.read_text(encoding="utf-8"))
        version = data.get("version") if isinstance(data, dict) else None
        if type(version) is not int or version != 1:
            raise ValueError(f"Unknown plot format in {source}")

        # A renamed copy of a task must not count twice in the mean or its error band.
        env_name = data.get("env_name")
        if not isinstance(env_name, str) or not env_name.strip():
            raise ValueError(f"Expected a nonempty env_name in {source}")
        if env_name in coverage:
            raise ValueError(f"Duplicate environment {env_name!r} in {source}")

        all_algo_results = data.get("all_results_list")
        algo_names = data.get("algo_names")
        if (
            not isinstance(algo_names, list)
            or not algo_names
            or not isinstance(all_algo_results, list)
            or len(all_algo_results) != len(algo_names)
        ):
            raise ValueError(f"Expected one result per algorithm in {source}")

        # Pair each row with its own label before comparing files. Different tasks
        # may list the same algorithms in a different order.
        task: Dict[str, Tuple[ndarray, ndarray]] = {}
        for label, row in zip(algo_names, all_algo_results):
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Expected a nonempty algorithm label in {source}")
            if label in task:
                raise ValueError(
                    f"Duplicate algorithm label {label!r} for {env_name!r} in {source}"
                )
            if not isinstance(row, list) or len(row) < 10:
                raise ValueError(f"Missing evaluation data for {label!r} in {source}")
            steps, scores = np.asarray(row[9]), np.asarray(row[5])
            if scores.ndim != 1 or not scores.size or steps.shape != scores.shape:
                raise ValueError(
                    f"Expected paired evaluation steps and scores for {label!r} in {source}"
                )
            task[label] = steps, scores
        coverage[env_name] = set(task)

        # Use the full range across algorithms and steps within this task. A
        # constant task contributes zero while retaining its weight in the mean.
        low = min(scores.min() for _, scores in task.values())
        high = max(scores.max() for _, scores in task.values())
        for label, (steps, scores) in task.items():
            normalized = scores - low
            if high != low:
                normalized = normalized / (high - low)
            curves.setdefault(label, []).append((steps, normalized))

    # Compare against the union so an incomplete first file is diagnosed too.
    # Otherwise each algorithm's denominator could represent a different benchmark.
    problems = []
    for env_name, labels in coverage.items():
        missing = sorted(curves.keys() - labels)
        if missing:
            problems.append(f"Missing from {env_name!r}: {', '.join(missing)}")
    if problems:
        raise ValueError("Inconsistent benchmark algorithm coverage.\n" + "\n".join(problems))
    return curves


def plot_average_per_algo_for_all_tasks_of_a_benchmark(
    paths_to_json_results: Sequence[str],
    plot_title: str,
    path_to_save: str,
    plot_legend_bool: bool,
) -> None:
    """Plot each algorithm's mean normalized evaluation return across benchmark tasks.

    Every algorithm contributes one curve per task. Average those curves with equal
    weight over the step interval shared by that algorithm's evaluations.

    Args:
        paths_to_json_results: One aggregate from multiple mode per distinct environment.
            Each must contain the same unique algorithm labels in any order.
        plot_title: Benchmark title displayed in the figure and used in its filename.
        path_to_save: Directory for the benchmark figure, created when missing.
        plot_legend_bool: Whether to include the algorithm legend.

    Returns:
        None. Saves the plot and closes its figure.

    Raises:
        ValueError: Invalid aggregates, inconsistent coverage or no common evaluation steps.
    """
    curves = _load_benchmark_curves(paths_to_json_results)

    # Font size configuration
    title_fontsize = 18
    label_fontsize = 16

    # Set global parameters for font sizes
    mpl.rcParams["xtick.labelsize"] = 14  # X-axis tick label font size
    mpl.rcParams["ytick.labelsize"] = 14  # Y-axis tick label font size

    # All algorithms now cover the same tasks, each contributing once to the curve.
    plt.figure()
    plt.xlabel("Steps", fontsize=label_fontsize)
    plt.ylabel("Normalized Episodic Reward", fontsize=label_fontsize)
    plt.title(plot_title, fontsize=title_fontsize)

    lines = []  # To keep track of plot lines for legend
    plot_legends = []  # To keep track of plot legends
    extra_lines = []  # To track lines not in PREDEFINED_MAP_ALGO_COLORS
    extra_plot_legends = []  # To track labels not in PREDEFINED_MAP_ALGO_COLORS

    for alg_name, task_curves in curves.items():
        # Define the label to plot in legend
        plot_legend = alg_name

        # Retrieve color based on 'plot_legend', or generate a random color if label is not in color_map
        color = PREDEFINED_MAP_ALGO_COLORS.get(plot_legend, f"#{random.randint(0, 0xFFFFFF):06x}")

        # Keep the used plot_legend
        if plot_legend in PREDEFINED_MAP_ALGO_COLORS:
            plot_legends.append(plot_legend)
        else:
            extra_plot_legends.append(plot_legend)

        # Tasks can sample different evaluation steps even when their lengths agree.
        timelines, scores = zip(*task_curves)
        mean_alg_results, std_alg_results, timeline, n_samples = (
            calculate_mean_and_std_of_multiple_exps(timelines, scores)
        )
        if not timeline.size:
            plt.close()
            raise ValueError(f"No overlapping evaluation steps for {alg_name}")

        # Plot the test data
        (line,) = plt.plot(
            timeline,
            mean_alg_results,
            label=plot_legend,
            color=color,
        )

        # Append to either main or extra lines list
        if plot_legend in PREDEFINED_MAP_ALGO_COLORS:
            lines.append(line)
        else:
            extra_lines.append(line)

        ## Add std
        std_upper = mean_alg_results + 1.15 * std_alg_results / np.sqrt(n_samples)  # 75%
        std_lower = mean_alg_results - 1.15 * std_alg_results / np.sqrt(n_samples)  # 75%
        # Add a shaded area for the standard deviation
        plt.fill_between(
            timeline,
            std_lower,
            std_upper,
            alpha=0.2,
            color=color,
        )

    ## Custom legend creation
    legend_order = list(PREDEFINED_MAP_ALGO_COLORS.keys())
    legend_lines_fig = []
    # First, there should be the lines that are listed in 'legend_order'
    for _plot_legend in legend_order:
        if _plot_legend in plot_legends:
            # Find the index of '_plot_legend' in 'plot_legends'
            _plot_legend_idx = plot_legends.index(_plot_legend)
            # Add the lines for the figure
            legend_lines_fig.extend([lines[_plot_legend_idx]])
    # Then should be all the rest lines (of algorithms not listed in 'legend_order')
    for _line in extra_lines:
        # Add the lines for the figure
        legend_lines_fig.extend([_line])

    plt.tight_layout()
    if plot_legend_bool:
        _plot_custom_legend()

    # Save and close
    if os.path.exists(path_to_save) is False:
        os.makedirs(path_to_save)
    label = safe_path_component(plot_title)
    path_to_save_plot = os.path.join(path_to_save, f"benchmark={label}.png")
    plt.savefig(path_to_save_plot, bbox_inches="tight")
    plt.close()

    # Resetting the following parameters to their default values
    mpl.rcParams["xtick.labelsize"] = mpl.rcParamsDefault["xtick.labelsize"]
    mpl.rcParams["ytick.labelsize"] = mpl.rcParamsDefault["ytick.labelsize"]

    print(f"\nAverage plots created successfully! \nSaved at: {path_to_save_plot}")


def plot_mode(mode: str, config_path: str, config_data: dict) -> None:
    """Run the appropriate plotting function based on the selected mode.
    mode: str, one of 'single', 'multiple', 'average'.
    config_path: str, path to the config file.
    config_data: dict, the loaded config data from the YAML file.

    Args:
        mode (str): Operation or rendering mode selected by the caller.
        config_path (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.
        config_data (dict): Named configuration values passed to the selected component;
            supported keys depend on that component.

    Returns:
        None: No value is returned.
    """
    try:
        if mode == "single":
            print(f"Running in 'single' mode with config: {config_path}")
            plot_single_experiment_results(**config_data)

        elif mode == "multiple":
            print(f"Running in 'multiple' mode with config: {config_path}")
            plot_multiple_experiment_results(**config_data)

        elif mode == "average":
            print(f"Running in 'average' mode with config: {config_path}")
            plot_average_per_algo_for_all_tasks_of_a_benchmark(**config_data)
        else:
            print(
                f"Error: Unknown mode '{mode}'. Choose from 'single', 'multiple', or 'average'.",
                file=sys.stderr,
            )
            sys.exit(1)

    except TypeError as e:
        print(
            f"Error: Mismatch between config file keys and function arguments for mode '{mode}'.",
            file=sys.stderr,
        )
        print(f"Details: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}", file=sys.stderr)
        sys.exit(1)
