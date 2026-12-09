"""Map configuration runner keys to single-environment and subprocess collectors."""

REGISTRY = {}

from pymarlzooplus.runners.episode_runner import EpisodeRunner

REGISTRY["episode"] = EpisodeRunner

from pymarlzooplus.runners.parallel_runner import ParallelRunner

REGISTRY["parallel"] = ParallelRunner
