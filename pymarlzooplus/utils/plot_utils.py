from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

# Direct invocation from pymarlzooplus/ should use this checkout's plotting package.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pymarlzooplus.utils.plotting.plot_utils import plot_mode


def main() -> None:
    """Parse arguments, load UTF-8 YAML, and run the appropriate plotting function.

    Usage:
        python utils/plot_utils.py <mode> --config <config_file.yaml>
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
