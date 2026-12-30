from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Tuple, Union
from uuid import uuid4

import numpy as np
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.traceback import install as install_rich_traceback
from torch import Tensor

from pymarlzooplus.utils.runtime.evaluation import preserve_training_rng
from pymarlzooplus.utils.runtime.sacred_utils import prepare_sacred_import
from pymarlzooplus.utils.runtime.wandb_utils import (
    WandbCheckpoint,
    finish_wandb_run,
    init_wandb_run,
)

if TYPE_CHECKING:
    from numpy import ndarray
    from rich.console import Console
    from sacred.run import Run
    from torch.utils.tensorboard import SummaryWriter
    from wandb.sdk.wandb_run import Run as WandbRun


ConsoleHistory = Dict[str, List[Optional[float]]]
UpdateStats = Dict[Tuple[str, int], List[Tuple[float, bool]]]
_STAT_WINDOW = 5
_EPSILON_WINDOW = 1


class Logger:
    """Experiment logger retaining scalar histories and forwarding them to enabled output backends.

    Args:
        console_logger (logging.Logger): Standard-library logger used for human-readable
            progress and warnings.
    """

    def __init__(self, console_logger: logging.Logger) -> None:
        """Attach the console logger and initialize metric histories and backend flags.

        Args:
            console_logger (logging.Logger): Standard-library logger used for human-readable
                progress and warnings.

        Returns:
            None: Initializes the instance in place.
        """
        self.console_logger = console_logger

        self.use_tb = False
        self.use_sacred = False
        self.use_wandb = False
        self.use_hdf = False

        self._tb_writer: Optional[SummaryWriter] = None
        self.tb_logger: Optional[
            Callable[[str, Union[float, int, Tensor, ndarray], int], None]
        ] = None
        self._run_obj = None
        self.sacred_info = None
        self.wandb = None
        self._wandb_run: Optional[WandbRun] = None
        self._wandb_min_step: int = 0
        self._wandb_log_failures: int = 0
        self._wandb_consecutive_failures: int = 0

        self.stats = defaultdict(lambda: [])
        self._update_stats: Optional[UpdateStats] = None
        # Keep the display prefix separate. Only this invocation's new samples
        # belong in stats, Sacred, TensorBoard and W&B.
        self._previous: Dict[str, List[float]] = {}

    # Startup runs after seeding and before the networks are initialized.
    # Include lazy imports and writer construction in the same RNG boundary.
    @preserve_training_rng()
    def setup_tb(self, directory_name: str) -> None:
        """Open an independent TensorBoard writer for this experiment.

        Args:
            directory_name: Directory for this run's event files.

        Returns:
            None. Reusing the logger closes its previous writer first. Writers
            owned by other experiments in this interpreter remain open. Setup
            leaves model initialization and replay sampling streams unchanged.

        Raises:
            ImportError: TensorBoard is unavailable when explicitly enabled.
            OSError: The event directory or file could not be opened.
        """
        from torch.utils.tensorboard import SummaryWriter

        self.finish_tb()
        self._tb_writer = SummaryWriter(log_dir=directory_name)
        # Preserve the existing (key, value, step) callback. Its bound writer
        # keeps concurrent runs independent, including runs in the same process.
        self.tb_logger = self._tb_writer.add_scalar
        self.use_tb = True

    def finish_tb(self) -> None:
        """Flush pending scalars and close this experiment's TensorBoard writer.

        Returns:
            None. Closing an inactive logger is harmless. Shutdown errors are
            reported without replacing a training or evaluation exception.
        """
        writer = self._tb_writer
        if writer is None:
            return
        self.use_tb = False
        self.tb_logger = None
        self._tb_writer = None
        try:
            try:
                writer.flush()
            finally:
                # The background writer still needs closing if flushing fails.
                writer.close()
        except Exception as error:
            self.console_logger.warning(
                f"Failed to finalize TensorBoard events ({error}). Some metrics may be missing.",
                extra={"markup": False},
            )

    def setup_sacred(self, sacred_run_dict: Run) -> None:
        """Attach Sacred's run object and information dictionary for scalar history persistence.

        Args:
            sacred_run_dict (Run): Sacred run whose info dictionary receives the recorded scalar
                series.

        Returns:
            None: No value is returned.
        """
        self._run_obj = sacred_run_dict
        self.sacred_info = sacred_run_dict.info
        self.use_sacred = True

    @preserve_training_rng()
    def setup_wandb(
        self,
        args: SimpleNamespace,
        config: dict,
        map_name: str,
        results_dir: str,
        *,
        checkpoint: Optional[str] = None,
    ) -> None:
        """Start W&B for a new experiment or continue the selected training checkpoint.

        Evaluation and recording always start separately. Training resumes use the
        checkpoint's actual ID and step, independent of the new Sacred output directory.
        Unusable or already active history falls back to a new run. All metrics,
        checkpoint metadata and cleanup use the handle opened by this logger.
        Repeated setup keeps the current handle until finish_wandb releases it.
        Restore the caller's random streams even if initialization fails and
        training proceeds without logging. This covers fresh runs and standalone
        evaluation as well as a delayed checkpoint resume.

        Args:
            args (SimpleNamespace): SimpleNamespace produced from the experiment config.
            config (dict): the raw experiment config dict (``_config``).
            map_name (str): environment / map identifier used in the run name.
            results_dir (str): path to the Sacred results directory (used as the default base
                for wandb file storage).
            checkpoint: Resolved numeric model directory, or None for a fresh experiment.

        Returns:
            None. Owns the active SDK run until finish_wandb is called.

        Raises:
            ValueError: Explicit run identity options conflict with a training checkpoint.
        """
        wandb_cfg = args.wandb
        if not isinstance(wandb_cfg, dict) or not wandb_cfg.get("enable", False):
            return
        if self._wandb_run is not None:
            self.console_logger.warning("This logger already has an active W&B run.")
            return

        saved = None
        if checkpoint is not None and not (args.evaluate or args.save_replay or args.save_video):
            saved = WandbCheckpoint.load(checkpoint, wandb_cfg, self.console_logger)

        # W&B 0.19.11 installs a global dummy run in disabled mode even with
        # create_new. Skip init so the caller keeps its handle and no dummy ID
        # can enter a model checkpoint. Offline runs still have real local logs.
        if os.environ.get("WANDB_MODE", "").lower() == "disabled":
            return

        try:
            import wandb
        except Exception as e:
            self.console_logger.warning(f"wandb not available ({e}). Continuing without wandb.")
            self.use_wandb = False
            self.wandb = None
            return

        # ---- build wandb.init kwargs from the config ----
        wandb_kwargs: dict = {}

        # Run name
        if wandb_cfg.get("run_name"):
            wandb_kwargs["name"] = wandb_cfg["run_name"]
        else:
            alg_name = args.learner
            exp_name = config.get("name", "exp")
            seed = config.get("seed")
            seed_str = f"_seed{seed}" if seed is not None else ""
            wandb_kwargs["name"] = f"{exp_name}_{map_name}_{alg_name}{seed_str}"

        # Scalar optional fields
        for key in ("project", "entity", "notes", "tags"):
            value = wandb_cfg.get(key)
            if value is not None and value != "" and value != []:
                wandb_kwargs[key] = value

        if checkpoint is not None:
            # Never pass a training ID to evaluation or to a fallback run, even when
            # the user supplied one. The verified continuation overrides these locally.
            wandb_kwargs["resume"] = "never"
            if saved is not None:
                wandb_kwargs.update(entity=saved.entity, project=saved.project)
        else:
            if wandb_cfg.get("id"):
                wandb_kwargs["id"] = wandb_cfg["id"]
            resume = wandb_cfg.get("resume")
            if isinstance(resume, str):
                wandb_kwargs["resume"] = resume
            elif isinstance(resume, bool):
                # With no saved model, automatic SDK resume could append step zero
                # to a different experiment left in the same working directory.
                wandb_kwargs["resume"] = "never"

        # Keep the requested path available even if it cannot be resolved or created.
        wandb_dir = wandb_cfg.get("save_dir", "results/wandb")
        try:
            if not os.path.isabs(wandb_dir):
                wandb_dir = os.path.join(results_dir, wandb_dir)
            os.makedirs(wandb_dir, exist_ok=True)
            wandb_kwargs["dir"] = wandb_dir
        except Exception as error:
            self.console_logger.warning(
                f"Failed to create W&B directory '{wandb_dir}' "
                f"({type(error).__name__}: {error}). Using the SDK default directory.",
                extra={"markup": False},
            )

        # ---- init ----
        run = None
        first_step = 0
        if saved is not None:
            try:
                run, first_step = saved.resume(wandb, wandb_kwargs, config, self.console_logger)
            except Exception as error:
                self.console_logger.warning(
                    f"Cannot resume W&B run {saved.id} ({error}). Starting a separate W&B run.",
                    extra={"markup": False},
                )

        if run is None:
            try:
                # Omitting id lets the SDK inherit a launcher's training ID. Override
                # it only for separate runs without changing the caller's environment.
                if checkpoint is not None and os.environ.get("WANDB_RUN_ID"):
                    wandb_kwargs["id"] = uuid4().hex
                run = init_wandb_run(wandb, wandb_kwargs, config)
                if checkpoint is not None and (run.resumed or (saved and run.id == saved.id)):
                    raise ValueError("The SDK returned an existing run for a separate experiment")
            except Exception as error:
                if run is not None:
                    finish_wandb_run(run, exit_code=1, console=self.console_logger)
                self.console_logger.warning(
                    f"Failed to initialize wandb ({error}). Continuing without wandb.",
                    extra={"markup": False},
                )
                return

        self._wandb_min_step = first_step
        self.wandb = wandb
        self.use_wandb = True
        self._wandb_run = run

    def save_wandb_checkpoint(self, staging: str, step: int) -> None:
        """Publish the active run identity with the model's actual training step.

        Args:
            staging: Private directory shared with the model and replay writers.
            step: Environment transitions completed at this checkpoint.

        Returns:
            None. A missing client or metadata failure leaves the model usable.
        """
        run = self._wandb_run
        if not self.use_wandb or run is None:
            return
        try:
            WandbCheckpoint(run.id, run.project, run.entity, step).save(staging)
        except Exception as error:
            self.console_logger.warning(
                f"Cannot save wandb.json at step {step} ({error}). "
                "The model checkpoint will be saved without W&B continuation.",
                extra={"markup": False},
            )

    def finish_wandb(self, exit_code: int = 0) -> None:
        """Flush the active W&B run once and report the experiment outcome.

        Report the total number of failed metric calls, including failures before recovery.
        Warn on SDK shutdown errors so the original experiment exception can propagate.

        Args:
            exit_code (int): Zero for successful completion, nonzero for a failed or
                interrupted experiment.

        Returns:
            None: Releases the run even if the SDK fails. Repeated calls are harmless.
        """
        if self.use_wandb and self._wandb_run is not None:
            try:
                finish_wandb_run(self._wandb_run, exit_code, self.console_logger)
            finally:
                self.use_wandb = False
                self.wandb = None
                self._wandb_run = None
                self._wandb_min_step = 0
                failures = self._wandb_log_failures
                self._wandb_log_failures = 0
                self._wandb_consecutive_failures = 0
                if failures:
                    self.console_logger.warning(
                        f"W&B logging failed for {failures} metric "
                        f"{'update' if failures == 1 else 'updates'} during this run."
                    )

    @contextmanager
    def collect_update_stats(self) -> Iterator[None]:
        """Report repeated learner and explorer metrics at their true environment step.

        W&B accumulates one row per explicit step. Rewriting the same key replaces
        its previous value. Buffer only the scalars from this collection so all
        backends receive the same mean and one-based per-update series. Number
        each metric independently because ICES alternates its two world models.

        Yields:
            None. A single report keeps its original key. Empty replay draws
            contribute nothing. On exit, including an interruption, publish the
            reports received so far and release the buffer before the next step.

        Raises:
            RuntimeError: Another collection is already open on this logger.
        """
        if self._update_stats is not None:
            raise RuntimeError("Cannot nest training metric collections")
        pending: UpdateStats = {}
        self._update_stats = pending
        try:
            yield
        finally:
            # Resume normal dispatch before writing anything. A backend failure
            # must never leave the next collection attached to this one.
            self._update_stats = None
            for (key, step), reports in pending.items():
                if len(reports) == 1:
                    value, to_sacred = reports[0]
                    self.log_stat(key, value, step, to_sacred)
                    continue
                mean = sum(value for value, _ in reports) / len(reports)
                # Do not expose an opted-out scalar through the Sacred average.
                self.log_stat(key, mean, step, all(include for _, include in reports))
                for index, (value, to_sacred) in enumerate(reports, start=1):
                    self.log_stat(f"{key}_update_{index}", value, step, to_sacred)

    def log_stat(
        self,
        key: str,
        value: Union[float, int, Tensor, ndarray],
        t: int,
        to_sacred: bool = True,
    ) -> None:
        """Record a scalar at environment step t and forward it to enabled backends.

        Inside collect_update_stats, defer dispatch until the collection closes.
        TensorBoard records the original tag and step even when Sacred logging is
        disabled for this metric or W&B has already committed the step on resume.
        Sacred stores values and their matching key_T timestamps. If a W&B call fails,
        keep logging locally and try the next metric as usual. Report the first failure,
        every 100th consecutive failure and the first subsequent successful call.

        Args:
            key (str): Statistic name identifying the time series in each enabled logging
                backend.
            value (Union[float, int, Tensor, ndarray]): Scalar statistic, converted from tensor
                or NumPy representation before logging.
            t (int): Step associated with the metric.
            to_sacred (bool): Whether this statistic is also copied to the Sacred run
                information. Defaults to ``True``.

        Returns:
            None: No value is returned.
        """
        if self._update_stats is not None:
            # Never keep replay tensors, their storage or a gradient graph alive
            # across optimizer updates just to compute a scalar average.
            reports = self._update_stats.setdefault((key, t), [])
            reports.append((self._to_float(value), to_sacred))
            return
        self.stats[key].append((t, value))

        if self.use_tb and self.tb_logger is not None:
            self.tb_logger(key, value, t)

        if self.use_sacred and to_sacred:
            if key in self.sacred_info:
                # Automatic plots use these paired lists before Sacred's final write.
                # Manual replotting reads the same histories from the saved files.
                self.sacred_info["{}_T".format(key)].append(t)
                self.sacred_info[key].append(value)
            else:
                self.sacred_info["{}_T".format(key)] = [t]
                self.sacred_info[key] = [value]

            self._run_obj.log_scalar(key, value, t)

        # Count failed calls across all metrics. A single training step can emit many
        # metrics, so warning per key would flood the console during a service outage.
        # create_new leaves wandb.log bound to the caller's global run. Send each
        # metric to the same handle used for checkpoint identity and finalization.
        run = self._wandb_run
        if self.use_wandb and run is not None:
            try:
                # Keep metrics for already committed W&B steps local. Advancing
                # the step here would associate them with a different policy.
                step = int(t)
                if step < self._wandb_min_step:
                    self.console_logger.warning(
                        f"Keeping '{key}' at step {step} local. The resumed W&B run accepts "
                        f"steps from {self._wandb_min_step} onward.",
                        extra={"markup": False},
                    )
                    return
                run.log({key: float(self._to_float(value))}, step=step)
            except Exception as error:
                self._wandb_log_failures += 1
                self._wandb_consecutive_failures += 1
                count = self._wandb_consecutive_failures
                if count == 1 or count % 100 == 0:
                    self.console_logger.warning(
                        f"W&B failed to log '{key}' at step {t} (consecutive failure #{count}). "
                        f"{type(error).__name__}: {error}. Training will continue.",
                        extra={"markup": False},
                    )
            else:
                if self._wandb_consecutive_failures:
                    count = self._wandb_consecutive_failures
                    self._wandb_consecutive_failures = 0
                    self.console_logger.info(
                        f"W&B logging recovered after {count} failed "
                        f"{'call' if count == 1 else 'calls'}."
                    )

    @staticmethod
    def _to_float(x: Union[float, int, Tensor, ndarray]) -> float:
        """Robustly convert numpy/torch scalars to float (NaN on failure).

        Args:
            x (Union[float, int, Tensor, ndarray]): Scalar statistic, converted from tensor or
                NumPy representation before logging.

        Returns:
            A Python float, or NaN if the input cannot be converted to a scalar.
        """
        try:
            if isinstance(x, (Tensor, np.ndarray, np.generic)):
                return float(x.item())
            return float(np.asarray(x).reshape(-1)[0])
        except Exception:
            return float("nan")

    def _get_rich_console(self) -> Optional[Console]:
        """Return the Rich Console from RichHandler if present, else None.

        Returns:
            Optional[Console]: Console owned by the active Rich handler, or None when no Rich
                handler is installed.
        """

        candidates = [
            self.console_logger,
            self.console_logger.parent,
            logging.getLogger(),
        ]
        for lg in candidates:
            if not lg:
                continue
            for h in lg.handlers:
                if isinstance(h, RichHandler):
                    return h.console

        return None

    def _recent_values(self, key: str, window: int) -> List[float]:
        """Combine the saved prefix with the most recent local values for one row.

        Args:
            key: Scalar name in the console table.
            window: Maximum number of samples displayed for this metric.

        Returns:
            Values in logging order. Each new value displaces one previous value,
            including when saving again before a full window has accumulated.
        """
        local = self.stats.get(key, [])[-window:]
        prefix = self._previous.get(key, [])
        return (prefix + [self._to_float(value) for _, value in local])[-window:]

    def save_console_history(self, target: ConsoleHistory) -> None:
        """Copy the bounded display values into the pending training checkpoint.

        Args:
            target: JSON-compatible mapping owned by the training progress tracker.

        Returns:
            None. Replace the snapshot without retaining tensors or emitting any
            metrics. Unavailable values occupy their position as JSON null.
        """
        target.clear()
        for key in self._previous.keys() | self.stats.keys():
            if key in ("episode", "training_time_seconds"):
                continue
            window = _EPSILON_WINDOW if key.lower() == "epsilon" else _STAT_WINDOW
            recent = self._recent_values(key, window)
            if recent:
                target[key] = [value if np.isfinite(value) else None for value in recent]

    def restore_console_history(self, history: ConsoleHistory) -> None:
        """Seed the console display without replaying any old logger events.

        Args:
            history: Per-metric values saved with the full replay checkpoint.

        Returns:
            None. The next table may include metrics whose first new report
            is due later. Episode count and elapsed time come from the live run.

        Raises:
            ValueError: A row has an invalid name, length or scalar.
        """
        previous = {}
        for key, values in history.items():
            if not isinstance(key, str) or key in ("episode", "training_time_seconds"):
                raise ValueError(f"Invalid console history key {key!r}")
            window = _EPSILON_WINDOW if key.lower() == "epsilon" else _STAT_WINDOW
            if (
                not isinstance(values, list)
                or not 0 < len(values) <= window
                or any(
                    x is not None and (type(x) is not float or not np.isfinite(x))
                    for x in values
                )
            ):
                raise ValueError(f"Invalid console history for {key}")
            previous[key] = [float("nan") if x is None else x for x in values]
        self._previous = previous

    def print_recent_stats(
        self,
        default_window: int = _STAT_WINDOW,
        epsilon_window: int = _EPSILON_WINDOW,
    ) -> None:
        """Display rolling means and population deviations at the live episode count.

        Args:
            default_window: Number of most recent entries per ordinary metric.
            epsilon_window: Separate window for the exploration probability.

        Returns:
            None. A full resume includes up to the default window of previous
            samples per metric. Unavailable samples are omitted from reductions.
        """
        t_env, ep = self.stats["episode"][-1]
        items = []
        for k in sorted(self._previous.keys() | self.stats.keys()):
            if k == "episode":
                continue
            window = epsilon_window if k.lower() == "epsilon" else default_window
            vals = self._recent_values(k, window)
            mean_val = float(np.nanmean(vals)) if vals else float("nan")
            std_val = float(np.nanstd(vals)) if vals else float("nan")
            items.append((k, mean_val, std_val, window))

        # Render a nice table to the Rich console
        console = self._get_rich_console()
        assert console is not None, "Rich console not found in logger handlers."
        table = Table(show_header=True, header_style="bold")
        table.add_column("Metric", justify="left", no_wrap=True)
        table.add_column("Mean", justify="right")
        table.add_column("Std", justify="right")
        table.add_column("Average Window", justify="right")
        for name, mean_val, std_val, win in items:
            table.add_row(name, f"{mean_val:.4f}", f"{std_val:.4f}", f"{win}")
        header = f"Recent Stats  |  t_env: {t_env:,}  |  Episode: {ep}"
        console.print(Panel(table, title=header))


def get_logger(name: str = "pymarlzooplus", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve the named console logger with the configured severity and display
    handlers.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation. Defaults to ``'pymarlzooplus'``.
        level (int): Standard-library logging severity, such as logging.INFO. Defaults to
            ``logging.INFO``.

    Returns:
        logging.Logger: Configured standard-library logger, reusing an existing handler
            configuration when present.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    install_rich_traceback(show_locals=False)
    rh = RichHandler(rich_tracebacks=True, markup=True, show_path=False, enable_link_path=False)
    rh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(rh)
    logger.propagate = False

    return logger


# Use this for Sacred's captured_out_filter (cleans prints + Rich ANSI if they’re captured)
def captured_filter(text: str) -> str:
    """Remove ANSI color/control sequences from text captured by Sacred.

    Args:
        text (str): Captured console text to clean before it is stored by the experiment
            observer.

    Returns:
        str: Cleaned text. Sacred's filter is imported lazily after preparing its
            optional-dependency lookup, so standalone logger imports stay usable.
    """
    prepare_sacred_import()
    from sacred.utils import apply_backspaces_and_linefeeds

    text = apply_backspaces_and_linefeeds(text)
    return re.compile(r"\x1b\[[0-9;]*[mK]").sub("", text)
