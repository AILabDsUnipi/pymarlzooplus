from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from .plot_utils import plot_mode


def main() -> None:
    """Load a bundled plotting preset or a user-supplied UTF-8 YAML file.

    Relative paths in either file are evaluated from the working directory.

    Returns:
        None: The selected mode writes plots and any requested metrics.
    """
    parser = argparse.ArgumentParser(
        prog="python -m pymarlzooplus.utils.plotting",
        description="Generate plots and metrics from saved MARL experiments.",
    )
    parser.add_argument(
        "mode",
        choices=["single", "multiple", "average"],
        help="Plot one run (single), compare algorithms (multiple), or average tasks (average).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help="Use a YAML file instead of the bundled config/plots/<mode>.yaml preset.",
    )

    args = parser.parse_args()
    if args.config is None:
        package = Path(__file__).resolve().parents[2]
        config_path = package / "config" / "plots" / f"{args.mode}.yaml"
    else:
        config_path = args.config.expanduser()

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

    plot_mode(args.mode, str(config_path), config_data)


if __name__ == "__main__":
    main()
