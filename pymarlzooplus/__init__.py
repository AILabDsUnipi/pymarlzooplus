"""Expose the public PyMARLZoo+ experiment API."""

from typing import Any, Dict


def pymarlzooplus(params: Dict[str, Any]) -> None:
    """Run an experiment, loading its runtime dependencies only when requested."""
    from pymarlzooplus.main import pymarlzooplus as run_experiment

    return run_experiment(params)
