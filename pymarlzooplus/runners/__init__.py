"""Map configuration runner keys to single-environment and subprocess collectors."""

REGISTRY = {}

from .episode_runner import EpisodeRunner

REGISTRY["episode"] = EpisodeRunner

from .parallel_runner import ParallelRunner

REGISTRY["parallel"] = ParallelRunner
