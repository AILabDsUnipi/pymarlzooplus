from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Union

if TYPE_CHECKING:
    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.runners.parallel_runner import ParallelRunner
    from pymarlzooplus.utils.logger_utils import ConsoleHistory

    Runner = Union[EpisodeRunner, ParallelRunner]


class _MetricSource(Protocol):
    """Learner that schedules its own scalar reports in environment steps.

    Attributes:
        log_stats_t: Last report step. Before the first update the learner uses
            a negative sentinel derived from its configured logging interval.
    """

    log_stats_t: Union[int, float]


class TrainingProgress:
    """Track training reports and saves between completed collections.

    Args:
        name: Learner registry key.
        learner: Live learner, including any independently scheduled sublearners.

    Attributes:
        last_summary: Last episode count and console summary step, initially zero.
        last_save: Last published checkpoint step, or None before the first save.
        console: Bounded rolling values used only for the logger's next console tables.
    """

    def __init__(self, name: str, learner: Any) -> None:
        """Bind the clocks owned by the configured learner without copying the model.

        Args:
            name: Learner registry key.
            learner: Registered learner. HAPPO delegates to one learner per agent
                and EMC also trains a separate VDN curiosity model.

        Returns:
            None. The runner continues to own the unreported training episodes.
        """
        self.last_summary: int = 0
        self.last_save: Optional[int] = None
        self.console: ConsoleHistory = {}
        self._sources: Dict[str, _MetricSource]
        if name == "happo_learner":
            # The order in which HAPPO optimizes agents changes between updates.
            self._sources = {f"agent_{unit.agent_id}": unit for unit in learner.learners}
        else:
            self._sources = {"learner": learner}
            if name == "emc_learner":
                self._sources["curiosity"] = learner.vdn_learner

    def capture(self, runner: Runner) -> Dict[str, Any]:
        """Snapshot the next report's inputs after all logging for this collection.

        Args:
            runner: Training collector between episodes, with no pending actions.

        Returns:
            JSON-compatible clocks, paired episode returns and lengths in worker
            order, and accumulated environment totals. The step being written
            becomes the save clock only if the checkpoint is published.
        """
        # A first update can occur long after replay collection starts. Persist
        # absence, not a sentinel computed from an interval that may change.
        return {
            "step": runner.t_env,
            "summary": self.last_summary,
            "console": self.console.copy(),
            "runner": runner.log_train_stats_t if runner.log_train_stats_t >= 0 else None,
            "learners": {
                key: unit.log_stats_t if unit.log_stats_t >= 0 else None
                for key, unit in self._sources.items()
            },
            "returns": [float(value) for value in runner.train_returns],
            "lengths": list(runner.train_lengths),
            "stats": {key: float(total) for key, total in runner.train_stats.items()},
        }

    def restore(self, state: Dict[str, Any], runner: Runner) -> None:
        """Resume the saved clocks and the unfinished training report exactly once.

        Args:
            state: Reporting metadata from the selected full replay archive.
            runner: Fresh training collector positioned at the selected step.

        Returns:
            None. Restore only unreported episodes to the runner. The console
            history stays separate and no previous scalar is emitted again.
            Changed intervals are measured from the last actual reports.

        Raises:
            ValueError: A clock, learner identity or pending window is inconsistent
                with the selected checkpoint or the training collector.
        """
        keys = {"step", "summary", "console", "runner", "learners", "returns", "lengths", "stats"}
        if not isinstance(state, dict) or set(state) != keys:
            raise ValueError("Missing or invalid training reporting state")
        step, summary, last = state["step"], state["summary"], state["runner"]
        clocks = state["learners"]
        if (
            type(step) is not int
            or step != runner.t_env
            or type(summary) is not int
            or not 0 <= summary <= step
            or not isinstance(state["console"], dict)
            or not isinstance(clocks, dict)
            or clocks.keys() != self._sources.keys()
        ):
            raise ValueError("Invalid training reporting step or learner set")
        for clock in (last, *clocks.values()):
            if clock is not None and (type(clock) is not int or not 0 < clock <= step):
                raise ValueError("Invalid training reporting clock")

        # Each worker contributes one complete episode per collection. A parallel
        # batch can have different lengths, so use their sum to check the gap
        # since the last report. Replay itself may have evicted these episodes.
        returns, lengths, stats = state["returns"], state["lengths"], state["stats"]
        if (
            not isinstance(returns, list)
            or not isinstance(lengths, list)
            or len(returns) != len(lengths)
            or len(lengths) % runner.batch_size
            or any(type(n) is not int or not 0 < n <= runner.episode_limit for n in lengths)
            or sum(lengths) != step - (last or 0)
            or not isinstance(stats, dict)
            or (not lengths and stats)
            or any(type(x) is not float or not math.isfinite(x) for x in returns)
            or any(type(x) is not float or not math.isfinite(x) for x in stats.values())
        ):
            raise ValueError("Invalid pending training reporting window")

        self.last_save = step
        self.last_summary = summary
        self.console = state["console"].copy()
        if last is not None:
            runner.log_train_stats_t = last
        for key, clock in clocks.items():
            if clock is not None:
                self._sources[key].log_stats_t = clock
        runner.train_returns[:] = returns
        runner.train_lengths[:] = lengths
        runner.train_stats.clear()
        runner.train_stats.update(stats)
