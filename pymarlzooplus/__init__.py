"""Expose the public PyMARLZoo+ experiment API."""

from typing import Any, Dict


def pymarlzooplus(params: Dict[str, Any]) -> None:
    """Run the public experiment entry point without eager simulator imports.

    Args:
        params (Dict[str, Any]): Experiment overrides accepted by the main API,
            including algorithm/environment configuration names and nested settings.

    Returns:
        None: Executes the experiment, including its configured logging and outputs.
        Runtime dependencies are imported only at invocation, so importing the
        package or individual algorithm components remains lightweight.
    """
    from pymarlzooplus.main import pymarlzooplus as run_experiment

    return run_experiment(params)
