from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib as mpl
import numpy as np
import pandas as pd
import yaml
from matplotlib import pyplot as plt

from pymarlzooplus.utils.path_utils import safe_path_component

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
    """json_path: The path to a .json file

    Args:
        json_path (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        Any: Decoded JSON payload; callers validate the expected metric schema.
    """

    assert os.path.exists(json_path), (
        f"The provided path to json file does not exist! \n'json_path': {json_path}"
    )

    # Open the file for reading
    with open(json_path, "r", encoding="utf-8") as file:
        # Load data from the file into a Python dictionary
        data = json.load(file)

    return data


def read_json(json_path: str) -> Dict[str, Any]:
    """json_path: The path to info.json file

    Args:
        json_path (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        Dict[str, Any]: Structured value whose concrete fields or element types are
            determined by the calling code.
    """

    assert os.path.basename(json_path) == "info.json", (
        f"The provided path {json_path} is not a path of a info.json file!"
    )

    try:
        data = base_read_json(json_path)
    except:
        # In case that it fails to load info.json, try metrics.json
        json_base_path = os.path.dirname(json_path)
        json_metrics_path = os.path.join(json_base_path, "metrics.json")
        data = base_read_json(json_metrics_path)
        # Transform data in the form of info.json
        new_data = {}
        for data_key in data.keys():
            data_values = data[data_key]["values"]
            data_t = data[data_key]["steps"]
            new_data[data_key] = data_values
            new_data[data_key + "_T"] = data_t
        data = new_data

    return data


def create_plot(
    x_data: Union[ndarray, Sequence[float], Sequence[ndarray]],
    y_data_mean: Union[ndarray, Sequence[float], Sequence[ndarray]],
    y_data_std: Union[ndarray, Sequence[float], Sequence[ndarray]],
    path_to_save: str,
    x_label: str,
    y_label: str,
    plot_title: str,
    legend_labels: Optional[Sequence[str]] = None,
) -> None:
    """Write a metric plot with optional per-series uncertainty bands and legend labels.

    Args:
        x_data (Union[ndarray, Sequence[float], Sequence[ndarray]]): Numeric metric samples
            aligned with the corresponding environment-step coordinates.
        y_data_mean (Union[ndarray, Sequence[float], Sequence[ndarray]]): Numeric metric
            samples aligned with the corresponding environment-step coordinates.
        y_data_std (Union[ndarray, Sequence[float], Sequence[ndarray]]): Numeric metric
            samples aligned with the corresponding environment-step coordinates.
        path_to_save (str): Filesystem path used to load or save the requested
            configuration, model, image, or result data.
        x_label (str): Text displayed on the corresponding plot axis, figure title, or
            image-slider control.
        y_label (str): Text displayed on the corresponding plot axis, figure title, or
            image-slider control.
        plot_title (str): Text displayed on the corresponding plot axis, figure title, or
            image-slider control.
        legend_labels (Optional[Sequence[str]]): Names to display or aggregate, in the same
            order as the supplied result series. Defaults to ``None``.

    Returns:
        None: No value is returned.
    """

    assert len(x_data) == len(y_data_mean), (
        f"'len(x_data)': {len(x_data)}, 'len(y_data_mean)': {len(y_data_mean)}"
    )
    assert len(y_data_std) == len(y_data_mean), (
        f"'len(y_data_std)': {len(y_data_std)}, 'len(y_data_mean)': {len(y_data_mean)}"
    )

    # Create a new figure
    plt.figure()

    for data_idx in range(len(x_data)):
        # Plot the data
        plt.plot(
            x_data[data_idx],
            y_data_mean[data_idx],
            label=None if legend_labels is None else legend_labels[data_idx],
        )

        # Add std if available
        if y_data_std[data_idx] is not None:
            # Calculate the upper and lower bounds of the standard deviation
            std_upper = np.array(y_data_mean[data_idx]) + 1.15 * np.array(
                y_data_std[data_idx]
            )  # 75%
            std_lower = np.array(y_data_mean[data_idx]) - 1.15 * np.array(
                y_data_std[data_idx]
            )  # 75%
            # Add a shaded area for the standard deviation
            plt.fill_between(x_data[data_idx], std_lower, std_upper, alpha=0.2)

    if legend_labels is not None:
        # Adding legend
        plt.legend()

    # Add labels and title
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(plot_title)
    plt.tight_layout()

    # Save and close
    plt.savefig(path_to_save)
    plt.close()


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
) -> Union[Tuple[None, None, None], Tuple[Any, Optional[ndarray], None]]:
    """Return timestamps, decoded means, and an optional matching standard-deviation series.

    Missing means return three None values. Missing or length-mismatched deviations suppress
    only the uncertainty band, preserving the mean curve.

    Args:
        results_data (Dict[str, Any]): Metric series or per-experiment summaries keyed by
            the names used in the results files.
        results_type (str): Metric category selecting reward or success-rate series from the
            result dictionary.

    Returns:
        Union[Tuple[None, None, None], Tuple[Any, Optional[ndarray], None]]: timestamps,
            decoded means, and an optional matching standard-deviation series.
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
    if std_data is not None and len(std_data) != len(mean_data):
        std_data = None

    return x_data, mean_data, std_data


def get_return_data(
    results_data: Dict[str, Any],
) -> Tuple[Any, Any, Any, Any, Any, Any, ndarray, Optional[ndarray], ndarray, Optional[ndarray]]:
    """Extract training/evaluation returns and normalize them by mean episode length.

    Return both raw and normalized mean/deviation series with their timestamps. Missing standard
    deviations remain None instead of discarding valid mean returns.

    Args:
        results_data (Dict[str, Any]): Metric series or per-experiment summaries keyed by
            the names used in the results files.

    Returns:
        Tuple[Any, Any, Any, Any, Any, Any, ndarray, Optional[ndarray], ndarray, Optional[ndarray]]: Tuple
            containing ``x_return_data``, ``return_mean_data``, ``return_std_data``,
            ``x_test_return_data``, ``test_return_mean_data``, ``test_return_std_data``,
            ``normalized_return_mean_data``, ``normalized_return_std_data``,
            ``test_normalized_return_mean_data``, ``test_normalized_return_std_data`` in
            that order.
    """

    # Get "return" data for x and y axes
    x_return_data, return_mean_data, return_std_data = get_mean_and_std_data(
        results_data, "return_mean"
    )
    # Get "test_return" data for x and y axes
    x_test_return_data, test_return_mean_data, test_return_std_data = get_mean_and_std_data(
        results_data, "test_return_mean"
    )

    # Get "ep_length_mean" to divide "return_mean_data"
    _, ep_length_mean_data, _ = get_mean_and_std_data(results_data, "ep_length_mean")
    # Get "test_ep_length_mean" to divide "test_return_mean_data"
    _, test_ep_length_mean_data, _ = get_mean_and_std_data(results_data, "test_ep_length_mean")

    # Calculate the normalized returns
    assert len(return_mean_data) == len(ep_length_mean_data), (
        f"'len(return_mean_data)': {len(return_mean_data)}, "
        + f"'len(ep_length_mean_data)': {len(ep_length_mean_data)}"
    )
    normalized_return_mean_data = np.array(return_mean_data) / np.array(ep_length_mean_data)
    normalized_return_std_data = (
        None
        if return_std_data is None
        else np.array(return_std_data) / np.array(ep_length_mean_data)
    )
    assert len(test_return_mean_data) == len(test_ep_length_mean_data), (
        f"'len(test_return_mean_data)': {len(test_return_mean_data)}, "
        + f"'len(test_ep_length_mean_data)': {len(test_ep_length_mean_data)}"
    )
    test_normalized_return_mean_data = np.array(test_return_mean_data) / np.array(
        test_ep_length_mean_data
    )
    test_normalized_return_std_data = (
        None
        if test_return_std_data is None
        else np.array(test_return_std_data) / np.array(test_ep_length_mean_data)
    )

    return (
        x_return_data,
        return_mean_data,
        return_std_data,
        x_test_return_data,
        test_return_mean_data,
        test_return_std_data,
        normalized_return_mean_data,
        normalized_return_std_data,
        test_normalized_return_mean_data,
        test_normalized_return_std_data,
    )


def plot_single_experiment_results(path_to_results: str, algo_name: str, env_name: str) -> None:
    """path_to_results: str, a single path where inside there is the "info.json" file.
    algo_name: str, name of the algorithm, e.g., "qmix"
    env_name: str, name of the environment, e.g., "rware_v1:rware_v1-tiny-2ag-v1"

    Args:
        path_to_results (str): Filesystem path used to load or save the requested
            configuration, model, image, or result data.
        algo_name (str): Identifier selecting the environment, algorithm, component, or
            named resource used by this operation.
        env_name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.

    Returns:
        None: No value is returned.
    """

    assert os.path.exists(path_to_results), (
        f"The provided path to results does not exist! \n'path_to_results': {path_to_results}"
    )

    # Get results
    path_to_info_json = os.path.join(path_to_results, "info.json")
    results_data = read_json(path_to_info_json)

    plot_title = "Algo: " + algo_name + ", Env: " + env_name
    path_to_save_results = os.path.join(path_to_results, "plots")
    if not os.path.exists(path_to_save_results):
        os.mkdir(path_to_save_results)

    for results_type in results_data.keys():
        # Ignore "timesteps" and "std".
        # These are used only in combination with mean metric values.
        # Also, completely ignore "episode", and "test_return" since it will be plotted with "return".
        if (
            "_T" in results_type
            or "_std" in results_type
            or "episode" in results_type
            or "test_return" in results_type
        ):
            continue

        if "return" in results_type:
            # Get "returns" and normalized "returns" data
            (
                x_return_data,
                return_mean_data,
                return_std_data,
                x_test_return_data,
                test_return_mean_data,
                test_return_std_data,
                normalized_return_mean_data,
                normalized_return_std_data,
                test_normalized_return_mean_data,
                test_normalized_return_std_data,
            ) = get_return_data(results_data)

            # Create the plot for the unnormalized returns
            path_to_save = os.path.join(path_to_save_results, "return_mean")
            create_plot(
                [x_return_data, x_test_return_data],
                [return_mean_data, test_return_mean_data],
                [return_std_data, test_return_std_data],
                path_to_save,
                "Steps",
                "Episodic Reward",
                plot_title,
                legend_labels=["Train", "Test"],
            )

            # Create the plot for the normalized returns
            path_to_save = os.path.join(path_to_save_results, "normalized_return_mean")
            create_plot(
                [x_return_data, x_test_return_data],
                [normalized_return_mean_data, test_normalized_return_mean_data],
                [normalized_return_std_data, test_normalized_return_std_data],
                path_to_save,
                "Steps",
                "Per-Step Episodic Reward",
                plot_title,
                legend_labels=["Train", "Test"],
            )

        else:
            # Get data for x and y axes
            x_data, mean_data, std_data = get_mean_and_std_data(results_data, results_type)
            if mean_data is None:  # No values found, skip it
                continue
            # Define y_label
            results_type_for_y_axis_label = " ".join(
                [elem for elem in results_type.split("_") if elem != "mean"]
            )
            # Define where to save the plot
            path_to_save = os.path.join(path_to_save_results, results_type)
            # Create the plot
            create_plot(
                [x_data],
                [mean_data],
                [std_data],
                path_to_save,
                "Steps",
                results_type_for_y_axis_label,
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
) -> None:
    r"""Save return statistics and optional training-time summaries for each algorithm.

    Compare full-history maxima and the final ``n_last_values`` window using the aligned
    run summaries. When durations are supplied, append their mean, population standard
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
        n_last_values (int): Number of final evaluation points included in the reported
            terminal-performance statistics. Defaults to ``50``.
        training_times (Optional[Sequence[Sequence[float]]]): Finite, nonnegative training
            durations in seconds, grouped in ``algo_names`` order. Each completed run
            contributes one duration. Missing durations are omitted from these groups.
            Defaults to ``None``, which omits the timing rows for direct callers.

    Returns:
        None: Writes ``best_rewards_env=<env_name>.csv`` with metrics as rows.
    """

    def get_max_indices(
        _data: Union[ndarray, Sequence[float], Sequence[ndarray]],
    ) -> Tuple[ndarray, ndarray]:
        """Locate best mean-return indices over the full series and the configured final window.

        Args:
            _data (Union[ndarray, Sequence[float], Sequence[ndarray]]): Numeric metric samples
                aligned with the corresponding environment-step coordinates.

        Returns:
            Tuple[ndarray, ndarray]: Tuple containing ``all_values_best_idx``,
                ``last_values_best_idx`` in that order.
        """
        all_values_best_idx = np.argmax(_data, axis=1)
        last_values_best_idx = np.argmax(np.array(_data)[:, -n_last_values:], axis=1)
        return all_values_best_idx, last_values_best_idx

    def get_best_rewards(
        _data: Union[ndarray, Sequence[float], Sequence[ndarray]],
        all_values_best_idx: Dict[str, Any],
        last_values_best_idx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Collect mean and spread statistics at the selected full-history and final-window
        indices.

        Args:
            _data (Union[ndarray, Sequence[float], Sequence[ndarray]]): Numeric metric samples
                aligned with the corresponding environment-step coordinates.
            all_values_best_idx (Dict[str, Any]): Metric series or per-experiment summaries
                keyed by the names used in the results files.
            last_values_best_idx (Dict[str, Any]): Metric series or per-experiment summaries
                keyed by the names used in the results files.

        Returns:
            Dict[str, Any]: Collect mean and spread statistics at the selected full-history and
                final-window indices.
        """

        _best_rewards = {}

        row_indices = np.arange(_data.shape[0])
        _best_rewards["overall_mean_max_reward"] = np.mean(_data[row_indices, all_values_best_idx])
        _best_rewards["overall_std_max_reward"] = np.std(_data[row_indices, all_values_best_idx])
        _best_rewards["overall_median_max_reward"] = np.median(
            _data[row_indices, all_values_best_idx]
        )
        _best_rewards["overall_25_percentile_max_reward"] = np.percentile(
            _data[row_indices, all_values_best_idx], 25
        )
        _best_rewards["overall_75_percentile_max_reward"] = np.percentile(
            _data[row_indices, all_values_best_idx], 75
        )
        _best_rewards["overall_min_max_reward"] = np.min(_data[row_indices, all_values_best_idx])
        _best_rewards["overall_max_max_reward"] = np.max(_data[row_indices, all_values_best_idx])

        last_values_data = _data[:, -n_last_values:]
        _best_rewards["last_values_mean_max_reward"] = np.mean(
            last_values_data[row_indices, last_values_best_idx]
        )
        _best_rewards["last_values_std_max_reward"] = np.std(
            last_values_data[row_indices, last_values_best_idx]
        )
        _best_rewards["last_values_median_max_reward"] = np.median(
            last_values_data[row_indices, last_values_best_idx]
        )
        _best_rewards["last_values_25_percentile_max_reward"] = np.percentile(
            last_values_data[row_indices, last_values_best_idx], 25
        )
        _best_rewards["last_values_75_percentile_max_reward"] = np.percentile(
            last_values_data[row_indices, last_values_best_idx], 75
        )
        _best_rewards["last_values_min_max_reward"] = np.min(
            last_values_data[row_indices, last_values_best_idx]
        )
        _best_rewards["last_values_max_max_reward"] = np.max(
            last_values_data[row_indices, last_values_best_idx]
        )

        # Round the results
        for key, value in _best_rewards.items():
            _best_rewards[key] = round(value, 2)

        return _best_rewards

    # Prepare the csv columns and data. These metrics have the same order as the 'best_rewards'
    metrics = [
        "test_overall_mean_max_reward",
        "test_overall_std_max_reward",
        "test_overall_median_max_reward",
        "test_overall_25_percentile_max_reward",
        "test_overall_75_percentile_max_reward",
        "test_overall_min_max_reward",
        "test_overall_max_max_reward",
        "test_last_values_mean_max_reward",
        "test_last_values_std_max_reward",
        "test_last_values_median_max_reward",
        "test_last_values_25_percentile_max_reward",
        "test_last_values_75_percentile_max_reward",
        "test_last_values_min_max_reward",
        "test_last_values_max_max_reward",
        "train_overall_mean_max_reward",
        "train_overall_std_max_reward",
        "train_overall_median_max_reward",
        "train_overall_25_percentile_max_reward",
        "train_overall_75_percentile_max_reward",
        "train_overall_min_max_reward",
        "train_overall_max_max_reward",
        "train_last_values_mean_max_reward",
        "train_last_values_std_max_reward",
        "train_last_values_median_max_reward",
        "train_last_values_25_percentile_max_reward",
        "train_last_values_75_percentile_max_reward",
        "train_last_values_min_max_reward",
        "train_last_values_max_max_reward",
        "test_norm_overall_mean_max_reward",
        "test_norm_overall_std_max_reward",
        "test_norm_overall_median_max_reward",
        "test_norm_overall_25_percentile_max_reward",
        "test_norm_overall_75_percentile_max_reward",
        "test_norm_overall_min_max_reward",
        "test_norm_overall_max_max_reward",
        "test_norm_last_values_mean_max_reward",
        "test_norm_last_values_std_max_reward",
        "test_norm_last_values_median_max_reward",
        "test_norm_last_values_25_percentile_max_reward",
        "test_norm_last_values_75_percentile_max_reward",
        "test_norm_last_values_min_max_reward",
        "test_norm_last_values_max_max_reward",
        "train_norm_overall_mean_max_reward",
        "train_norm_overall_std_max_reward",
        "train_norm_overall_median_max_reward",
        "train_norm_overall_25_percentile_max_reward",
        "train_norm_overall_75_percentile_max_reward",
        "train_norm_overall_min_max_reward",
        "train_norm_overall_max_max_reward",
        "train_norm_last_values_mean_max_reward",
        "train_norm_last_values_std_max_reward",
        "train_norm_last_values_median_max_reward",
        "train_norm_last_values_25_percentile_max_reward",
        "train_norm_last_values_75_percentile_max_reward",
        "train_norm_last_values_min_max_reward",
        "train_norm_last_values_max_max_reward",
    ]
    # Create an empty DataFrame with metrics as the index
    df = pd.DataFrame(index=metrics, columns=algo_names)

    for alg_idx in range(len(all_results)):
        # Rows 11..14 are already aligned on the same train/test steps as the
        # curves. Never truncate unequal logging intervals by record count.
        data_for_reward_calculation = [
            np.stack(all_results[alg_idx][index]) for index in (13, 11, 14, 12)
        ]
        data_columns = ["test", "train", "norm test", "norm train"]

        test_all_values_best_idx = None
        test_last_values_best_idx = None
        train_all_values_best_idx = None
        train_last_values_best_idx = None
        algo_data_for_csv = np.zeros((len(metrics),), dtype=np.float64)
        for data_idx, (data, data_column) in enumerate(
            zip(data_for_reward_calculation, data_columns)
        ):
            # Get indices from all experiments of the best reward over the last "n_last_values" and over all values
            if data_column == "test":
                test_all_values_best_idx, test_last_values_best_idx = get_max_indices(data)
            elif data_column == "train":
                train_all_values_best_idx, train_last_values_best_idx = get_max_indices(data)

            # Get the best reward statistics
            best_rewards = None
            if "test" in data_column:
                best_rewards = get_best_rewards(
                    data, test_all_values_best_idx, test_last_values_best_idx
                )
            elif "train" in data_column:
                best_rewards = get_best_rewards(
                    data, train_all_values_best_idx, train_last_values_best_idx
                )
            else:
                raise ValueError(f"data_column: {data_column}")

            # Assign the statistics to the csv data
            algo_data_for_csv[
                (data_idx * len(best_rewards)) : ((data_idx + 1) * len(best_rewards))
            ] = list(best_rewards.values())

        # Assign the algo values to the dataframe
        df[algo_names[alg_idx]] = algo_data_for_csv.copy()

    if training_times is not None:
        if len(training_times) != len(algo_names):
            raise ValueError("Training-time groups must match the algorithm columns")
        # Allocate the rows before assignment. Some logs have no timing metric,
        # and pandas versions differ in type inference when appending all-NaN rows.
        df = df.reindex(
            metrics + [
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
    include_legacy: bool,
) -> Dict[str, List[Path]]:
    """Select completed training repetitions and partition distinct experiments.

    Args:
        root: Sacred directory for one algorithm and environment.
        name: Base plot label.
        search_id: Restrict results to this search when supplied.
        hypergroup: Optional setting to select within a search.
        include_legacy: Permit logs without Sacred metadata in a separate group.

    Returns:
        Labels and their ordered run directories. Configurations differing only
        in the run and environment seeds share a curve.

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
        legacy = not record.exists()
        try:
            if legacy:
                if not include_legacy:
                    reason = "missing run.json (set include_legacy=True for legacy data)"
            else:
                status = json.loads(record.read_text(encoding="utf-8")).get("status")
                if status != "COMPLETED":
                    reason = f"status={status}"
            if not reason and (not legacy or config_path.exists()):
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    reason = "invalid config.json"
        except (OSError, ValueError, AttributeError) as error:
            reason = str(error)
        if not reason:
            if config.get("evaluate") or config.get("save_replay"):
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
        group = "legacy" if legacy else str(config.get("hypergroup") or "manual")
        key = (group, json.dumps(config, sort_keys=True))
        # A retry must not give one seed extra weight. Legacy logs can lack
        # seed metadata, so check only runs with a known effective seed.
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
    include_legacy: bool = False,
) -> None:
    """Compare repeated runs and save return plots, a statistics CSV, and a benchmark pickle.

    Each algorithm directory contains numbered run directories with ``info.json`` or
    ``metrics.json``. The CSV includes the mean and population standard deviation of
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
            in the plots. The CSV always contains both return summaries.
        plot_legend_bool (bool): Whether to display the plot legend.
        search_id: Optional search identifier recorded by the local launcher.
        hypergroup: Limit each algorithm to this setting when supplied.
        include_legacy: Explicitly import separate logs that have no run.json.

    Returns:
        None: Writes plots, ``best_rewards_env=<env_name>.csv``, and
            a legacy pickle and a versioned JSON aggregate including run IDs.
    """

    if not paths_to_results or len(paths_to_results) != len(algo_names):
        raise ValueError("Provide one label per nonempty algorithm directory")
    selected = {}
    for path, name in zip(paths_to_results, algo_names):
        groups = _group_completed_runs(Path(path), name, search_id, hypergroup, include_legacy)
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

            # Get "returns" and normalized "returns" data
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
            ) = get_return_data(results_data)

            # Keep returns to compute their mean and std
            x_return_data_list.append(x_return_data)
            return_mean_data_list.append(return_mean_data)
            x_test_return_data_list.append(x_test_return_data)
            test_return_mean_data_list.append(test_return_mean_data)
            normalized_return_mean_data_list.append(normalized_return_mean_data)
            test_normalized_return_mean_data_list.append(test_normalized_return_mean_data)

        all_training_times.append(training_times)
        common_timeline, train = _align_runs(x_return_data_list, return_mean_data_list)
        _, norm_train = _align_runs(x_return_data_list, normalized_return_mean_data_list)
        test_common_timeline, test = _align_runs(
            x_test_return_data_list, test_return_mean_data_list
        )
        _, norm_test = _align_runs(x_test_return_data_list, test_normalized_return_mean_data_list)
        if not common_timeline.size or not test_common_timeline.size:
            raise ValueError(f"No overlapping seed steps for {label}")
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
                len(train),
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
        all_results, path_to_save, algo_names, env_name, training_times=all_training_times
    )

    ## Save 'all_results' to use them for extracting average plots per algorithm aver all tasks of each benchmark
    label = safe_path_component(env_name)
    pickle_file_path = os.path.join(path_to_save, f"all_results_env={label}.pkl")
    # Open a pickle file for writing
    payload = {
        "all_results_list": all_results,
        "algo_names": algo_names,
        "env_name": env_name,
        "run_ids": {key: [path.name for path in runs] for key, runs in selected.items()},
        "search_id": search_id,
    }
    with open(pickle_file_path, "wb") as file:
        pickle.dump(payload, file, protocol=4)
    # Python/NumPy versions need not share pickle module paths. Preserve the
    # established file and also export a portable, versioned numeric payload.
    portable = Path(pickle_file_path).with_suffix(".json")
    with portable.open("w", encoding="utf-8") as file:
        json.dump({"version": 1, **payload}, file, default=np.ndarray.tolist, allow_nan=False)
    # -------------- End Aggregate plots and benchmark exports -------------- #

    print(f"\nMultiple-experiment plots created successfully! \nSaved at: {path_to_save}")


def plot_average_per_algo_for_all_tasks_of_a_benchmark(
    paths_to_pickle_results: Sequence[str],
    plot_title: str,
    path_to_save: str,
    plot_legend_bool: bool,
) -> None:
    """Plot each algorithm's mean normalized evaluation return across benchmark tasks.

    Scale each task using the full range of evaluation means across its algorithms.
    A constant task contributes zero for every algorithm. Each curve uses measured
    evaluation steps in the interval shared by that algorithm's tasks.

    Args:
        paths_to_pickle_results: One versioned JSON or trusted pickle per task, produced by
            ``plot_multiple_experiment_results``. Entries in ``all_results_list``
            follow ``algo_names``, with evaluation means at index 5 and steps at 9.
        plot_title: Benchmark title displayed in the figure and used in its filename.
        path_to_save: Directory for the benchmark figure, created when missing.
        plot_legend_bool: Whether to include the algorithm legend.

    Returns:
        None: Saves the plot and closes its figure.

    Raises:
        AssertionError: A task has no usable score bounds.
        ValueError: The JSON version is unknown or tasks have no common evaluation steps.
    """

    all_results_dict = {}
    all_common_timelines_dict = {}
    for path_to_pickle_task_results in paths_to_pickle_results:
        # Prefer portable numeric data, including for existing pickle-based configs.
        source = Path(path_to_pickle_task_results)
        portable = source.with_suffix(".json")
        if portable.is_file():
            pickle_data = json.loads(portable.read_text(encoding="utf-8"))
            if pickle_data.get("version") != 1:
                raise ValueError(f"Unknown plot format in {portable}")
        else:
            # Backward compatibility for trusted local archives created before JSON export.
            with source.open("rb") as file:
                pickle_data = pickle.load(file)
        all_algo_results = pickle_data["all_results_list"]
        algo_names = pickle_data["algo_names"]

        temp_max = -np.inf
        temp_min = np.inf
        for algo_name_idx, algo_name in enumerate(algo_names):
            algo_mean_results = np.asarray(all_algo_results[algo_name_idx][5])  # test mean data
            # Keep min and max to normalize the values across different tasks
            algo_max = np.max(algo_mean_results)
            algo_min = np.min(algo_mean_results)
            if temp_max < algo_max:
                temp_max = algo_max
            if temp_min > algo_min:
                temp_min = algo_min

        assert temp_min != np.inf, f"temp_min: {temp_min}"
        assert temp_max != -np.inf

        ## Re-iterate over algo results and normalize the values
        for algo_name_idx, algo_name in enumerate(algo_names):
            if algo_name not in list(all_results_dict.keys()):
                all_results_dict[algo_name] = []
            if algo_name not in list(all_common_timelines_dict.keys()):
                all_common_timelines_dict[algo_name] = []
            algo_mean_results = np.asarray(all_algo_results[algo_name_idx][5])  # test mean data
            # With no performance spread, the centered scores are already all zero.
            norm_algo_mean_results = algo_mean_results - temp_min
            if temp_max != temp_min:
                norm_algo_mean_results = norm_algo_mean_results / (temp_max - temp_min)
            all_results_dict[algo_name].append(norm_algo_mean_results)
            # Episode and parallel runners can evaluate at different step counts.
            all_common_timelines_dict[algo_name].append(all_algo_results[algo_name_idx][9])

    # Font size configuration
    title_fontsize = 18
    label_fontsize = 16

    # Set global parameters for font sizes
    mpl.rcParams["xtick.labelsize"] = 14  # X-axis tick label font size
    mpl.rcParams["ytick.labelsize"] = 14  # Y-axis tick label font size

    # Create new figures, one for returns and another one for per-set returns.
    plt.figure()
    plt.xlabel("Steps", fontsize=label_fontsize)
    plt.ylabel("Normalized Episodic Reward", fontsize=label_fontsize)
    plt.title(plot_title, fontsize=title_fontsize)

    lines = []  # To keep track of plot lines for legend
    plot_legends = []  # To keep track of plot legends
    extra_lines = []  # To track lines not in PREDEFINED_MAP_ALGO_COLORS
    extra_plot_legends = []  # To track labels not in PREDEFINED_MAP_ALGO_COLORS

    for alg_name, alg_results in all_results_dict.items():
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
        mean_alg_results, std_alg_results, timeline, n_samples = (
            calculate_mean_and_std_of_multiple_exps(
                all_common_timelines_dict[alg_name],
                alg_results,
            )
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


def main() -> None:
    """Parse arguments, load UTF-8 YAML, and run the appropriate plotting function.

    Usage:
        python plot_utils.py <mode> --config <config_file.yaml>
    Modes:
        'single': Plot results for a single experiment run.
        'multiple': Plot aggregated results for multiple runs of multiple algorithms.
        'average': Plot average results across multiple tasks for a benchmark.

    Returns:
        None: No value is returned.
    """
    parser = argparse.ArgumentParser(description="Run plotting functions for MARL experiments.")
    parser.add_argument(
        "mode",
        choices=["single", "multiple", "average"],
        help=(
            "The plotting mode to run: \n"
            "'single': Plot results for a single experiment run.\n"
            "'multiple': Plot aggregated results for multiple runs of multiple algorithms.\n"
            "'average': Plot average results across multiple tasks for a benchmark.\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to the YAML config file containing arguments for the chosen mode.",
    )

    args = parser.parse_args()
    config_path = args.config
    if config_path is None:
        default_config_name = f"{args.mode}.yaml"
        config_path = os.path.join("config", "plots", default_config_name)
        print(f"No --config specified. Using default: {config_path}")

    config_path = os.path.expanduser(
        config_path
    )  # make the ~/file.yaml to /home/user/file.yaml as the full path is needed

    # Read config file
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Config file not found at {config_path}", file=sys.stderr)
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error: Could not decode YAML from {config_path}", file=sys.stderr)
        print(f"Details: {e}", file=sys.stderr)
        sys.exit(1)

    for key, value in config_data.items():
        if isinstance(value, str) and value.startswith("~/"):
            config_data[key] = os.path.expanduser(value)
        elif isinstance(value, list):
            config_data[key] = [
                os.path.expanduser(v) if isinstance(v, str) and v.startswith("~/") else v
                for v in value
            ]

    plot_mode(args.mode, config_path, config_data)


if __name__ == "__main__":
    main()
