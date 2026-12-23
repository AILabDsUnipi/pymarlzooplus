from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Set, Tuple

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run


# create_new leaves wandb.run pointing at the caller's run. Track our own live
# (entity, project, ID) paths too. The same ID can occur in different projects.
_owned_run_paths: Set[Tuple[Optional[str], str, str]] = set()
_run_lock = Lock()


def init_wandb_run(sdk: ModuleType, options: Dict[str, Any], config: dict) -> Run:
    """Open an independent handle for a new experiment or a verified continuation.

    Args:
        sdk: Lazily imported W&B client.
        options: SDK initialization options, including the desired history policy.
        config: Sacred configuration recorded with this run.

    Returns:
        A handle owned by this logger until finish_wandb_run releases it.

    Raises:
        ValueError: The requested or returned run is already active, or no run was opened.
        Exception: SDK initialization errors propagate to the optional logging boundary.
    """
    # Serialize the check and init so another logger cannot claim the same ID while
    # the SDK connects. A manual ID may come from the environment as well as YAML.
    with _run_lock:
        active = _owned_run_paths.copy()
        parent = sdk.run
        if parent is not None:
            active.add((parent.entity, parent.project, parent.id))
        requested = options.get("id") or os.environ.get("WANDB_RUN_ID")
        project = options.get("project") or os.environ.get("WANDB_PROJECT")
        entity = options.get("entity") or os.environ.get("WANDB_ENTITY")
        # An unspecified project or entity might resolve to the active one.
        if requested and any(
            requested == run_id
            and (not project or not active_project or project == active_project)
            and (not entity or not owner or entity == owner)
            for owner, active_project, run_id in active
        ):
            raise ValueError(f"W&B run {requested} is already active in this process")

        # resume selects the remote history. reinit controls how the SDK treats
        # other live handles in this process, even when resuming with "must".
        # The SDK's TensorBoard hook targets the global run and can discard explicit
        # steps. Logger.log_stat sends each scalar directly to both enabled backends.
        run = sdk.init(**options, config=config, reinit="create_new", sync_tensorboard=False)
        if run is None:
            raise ValueError("W&B did not return a run")
        path = (run.entity, run.project, run.id)
        if run is parent or path in active:
            # Never finish an existing run, even on a failed resume or fallback.
            raise ValueError(f"W&B returned an already active run {run.id}")
        _owned_run_paths.add(path)
        return run


def finish_wandb_run(run: Run, exit_code: int, console: logging.Logger) -> None:
    """Close an owned handle and release its ID even if the SDK reports an error.

    Args:
        run: Handle returned by init_wandb_run.
        exit_code: Zero for success, nonzero for a failed or rejected run.
        console: Receives shutdown warnings without masking a training or resume error.

    Returns:
        None. Another logger may claim the ID after shutdown completes.
    """
    path = (run.entity, run.project, run.id)
    try:
        run.finish(exit_code=exit_code)
    except Exception as error:
        console.warning(
            f"Failed to finalize W&B run with exit code {exit_code} "
            f"({type(error).__name__}: {error}).",
            extra={"markup": False},
        )
    finally:
        with _run_lock:
            _owned_run_paths.discard(path)


@dataclass(frozen=True)
class WandbCheckpoint:
    """Identify the W&B timeline associated with one published model checkpoint.

    Args:
        id: Resolved run ID assigned by the SDK, independent of the display name.
        project: Project containing the run.
        entity: Owning account or team.
        t_env: Training environment step of the saved model. Logging can be sparse,
            so this is not necessarily the last step present in W&B.
    """

    id: str
    project: str
    entity: str
    t_env: int

    def __post_init__(self) -> None:
        """Reject ambiguous API paths and invalid step types before using the identity.

        Raises:
            ValueError: A path component is empty or the step is not a nonnegative integer.
        """
        for field in (self.entity, self.project, self.id):
            if not isinstance(field, str) or not field.strip() or "/" in field:
                raise ValueError("Expected a complete W&B entity, project and run ID")
        if type(self.t_env) is not int or self.t_env < 0:
            raise ValueError("Expected a nonnegative W&B checkpoint step")

    def save(self, staging: str) -> None:
        """Write the identity beside the learner before the model directory is published.

        Args:
            staging: Private directory owned by the checkpoint writer.

        Returns:
            None. Only a complete write can become the optional wandb.json file.

        Raises:
            OSError: The caller must report a storage failure without losing model state.
        """
        path = Path(staging) / "wandb.json"
        temporary = path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(asdict(self)) + "\n", encoding="utf-8")
            temporary.replace(path)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise

    @classmethod
    def load(
        cls,
        model_path: str,
        options: Mapping[str, object],
        console: logging.Logger,
    ) -> Optional[WandbCheckpoint]:
        """Resolve the selected checkpoint's identity before importing or contacting W&B.

        Args:
            model_path: Numeric checkpoint directory chosen for the learner.
            options: W&B settings. Empty identity fields inherit the saved values.
            console: Receives warnings when the optional metadata cannot be used.

        Returns:
            Validated identity or None to start separately on missing or invalid metadata.

        Raises:
            ValueError: The user explicitly selected another run, project or entity.
        """
        path = Path(model_path) / "wandb.json"
        try:
            saved = cls(**json.loads(path.read_text(encoding="utf-8")))
            if saved.t_env != int(path.parent.name):
                raise ValueError(f"saved step {saved.t_env} differs from checkpoint directory")
        except (OSError, ValueError, TypeError) as error:
            console.warning(
                f"Cannot use W&B metadata in {path} ({error}). Starting a separate W&B run.",
                extra={"markup": False},
            )
            return None

        # Fail before any SDK calls when the request explicitly names a different run.
        for key, value in (("id", saved.id), ("project", saved.project), ("entity", saved.entity)):
            if options.get(key) not in (None, "", value):
                raise ValueError(f"wandb.{key} conflicts with {path}. Expected {value!r}.")
        return saved

    def resume(
        self,
        sdk: ModuleType,
        options: Dict[str, Any],
        config: dict,
        console: logging.Logger,
    ) -> Tuple[Run, int]:
        """Reopen only a verified history that the selected model can continue.

        Args:
            sdk: Lazily imported W&B client.
            options: Initialization arguments including the saved project and entity.
            config: Original Sacred configuration forwarded to the SDK.
            console: Receives diagnostics for sparse logging histories.

        Returns:
            The resumed run and the earliest writable environment step.

        Raises:
            ValueError: History is ahead of the checkpoint or continuation is unverified.
            Exception: SDK errors propagate to the logger for nonfatal fallback.
        """
        if os.environ.get("WANDB_MODE", "").lower() in ("offline", "dryrun", "disabled"):
            raise ValueError("W&B history cannot be verified in offline or disabled mode")

        # Opening a run can change its status or configuration. Check the last committed
        # row first so loading an older policy never reopens a known newer history.
        path = f"{self.entity}/{self.project}/{self.id}"
        last = sdk.Api(timeout=10).run(path).lastHistoryStep
        if type(last) is not int or last < -1:
            raise ValueError(f"Unknown last logged step for {path}")
        if last > self.t_env:
            raise ValueError(f"{path} has step {last} beyond checkpoint {self.t_env}")

        run = init_wandb_run(sdk, dict(options, id=self.id, resume="must"), config)
        try:
            # The history could advance between the API read and init. The live SDK
            # exposes the NEXT step, so N+1 is expected for a checkpoint logged at N.
            if not run.resumed or (run.entity, run.project, run.id) != (
                self.entity,
                self.project,
                self.id,
            ):
                raise ValueError(f"W&B did not resume {path}")
            next_step = run.step
            if type(next_step) is not int or next_step < 0:
                raise ValueError(f"Unknown next logging step for {path}")
            last = max(last, next_step - 1)
            if last > self.t_env:
                raise ValueError(f"{path} advanced to step {last} beyond checkpoint {self.t_env}")
        except Exception:
            # Only a handle we opened can reach this cleanup.
            finish_wandb_run(run, exit_code=1, console=console)
            raise

        if last < self.t_env:
            console.warning(
                f"W&B history ends at step {last}, behind checkpoint {self.t_env}. "
                "Continuing at the model's environment step without backfilling metrics."
            )
        return run, last + 1
