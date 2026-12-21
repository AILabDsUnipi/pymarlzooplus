from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union

import torch as th

from pymarlzooplus.components.optimizers import REGISTRY as OPTIMIZERS

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.optim import Optimizer

    from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.learning.learner_utils import TargetUpdateSchedule


@contextmanager
def checkpoint_directory(destination: str) -> Iterator[str]:
    """Publish a complete checkpoint with one rename on the same filesystem.

    Args:
        destination: New numeric step directory inside the run's models directory.

    Yields:
        A private directory with the final step name. All writers must finish and
        close their files before leaving the context. The nonnumeric parent keeps
        partial saves out of latest and nearest step selection, even after a crash.

    Raises:
        FileExistsError: A previously published checkpoint occupies this step.
        OSError: Directory creation, publication or cleanup failed.
    """
    final = Path(destination)
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError(f"Checkpoint already exists: {final}")
    with TemporaryDirectory(prefix=".saving-", dir=final.parent) as temp:
        staging = Path(temp) / final.name
        staging.mkdir()
        yield str(staging)
        staging.rename(final)


def save_states(
    path: Union[str, os.PathLike],
    components: Mapping[str, Union[Module, Optimizer, RunningMeanStd]],
) -> None:
    """Save named model, optimizer and running-moment states through their public APIs.

    Args:
        path (Union[str, os.PathLike]): Existing checkpoint directory; the caller
            creates it and controls when a checkpoint is taken.
        components: Relative filenames mapped to modules, optimizers or running normalizers
            exposing ``state_dict``. Running moments contain tensors and a scalar sample count.

    Returns:
        None: Writes one state file per component without changing model weights,
        optimizer state, running statistics, or device placement. Existing files are overwritten.

    Raises:
        OSError: A checkpoint file cannot be created or written.
    """
    for filename, component in components.items():
        th.save(component.state_dict(), os.path.join(path, filename))


def apply_optimizer_settings(
    group: Dict[str, Any],
    settings: Mapping[str, Any],
) -> List[str]:
    """Set effective hyperparameters without touching parameter IDs or moments.

    Args:
        group: Restored PyTorch group or a deferred Pyro group awaiting first use.
        settings: Active scalar settings and optional Adam beta pair for this group.

    Returns:
        Descriptions of changed values for logging. Callers with many per-parameter
        optimizers can report each distinct change once.
    """
    changes = [
        f"{key} from {group[key]} to {value}"
        for key, value in settings.items()
        if group[key] != value
    ]
    group.update(settings)
    return changes


def _optimizer_name(group: Mapping[str, Any], name: str) -> str:
    """Identify a saved or receiving optimizer before PyTorch replaces its groups.

    Args:
        group: PyTorch parameter group containing fixed options and parameter IDs.
        name: Component name or checkpoint filename for diagnostics.

    Returns:
        The registered optimizer key, even for checkpoints with no accumulated state.

    Raises:
        ValueError: The group has no recognizable or unique optimizer signature.
    """
    matches = [key for key, spec in OPTIMIZERS.items() if spec.group_key in group]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify a unique optimizer for {name}.")
    return matches[0]


def load_optimizer_state(optimizer: Optimizer, state: Dict[str, Any], name: str) -> None:
    """Restore optimizer history while retaining each group's configured hyperparameters.

    The receiving Adam or RMSprop optimizer already has the correct settings for
    its role. A single run can have separate rates for the actor, critic, graph
    and auxiliary models. Scheduled ICES world optimizers resume separately.

    Args:
        optimizer: Live optimizer bound to the receiving model's parameters.
        state: PyTorch state dictionary with per-parameter tensors, step counters
            and the checkpoint's parameter groups in model traversal order.
        name: Checkpoint filename or component name identifying changes in the log.

    Returns:
        None. Restores moments and counters on the live parameters and logs any
        differences between saved and configured settings.

    Raises:
        ValueError: The optimizer family or parameter groups are incompatible.
    """
    # Adam stores two moments, RMSprop a squared-gradient average. Restoring
    # one into the other can succeed in load_state_dict and fail only at step().
    # Check every group before modifying the receiving optimizer. A freshly
    # saved optimizer has no moments yet but still records its group options.
    current = _optimizer_name(optimizer.param_groups[0], name)
    for group in state["param_groups"]:
        saved = _optimizer_name(group, name)
        if saved != current:
            raise ValueError(
                f"Incompatible optimizer for {name}: saved={saved}, current={current}. "
                f"Select {saved} to restore this optimizer's history."
            )

    # load_state_dict replaces the groups as well as the moments. Capture the
    # settings per group before PyTorch maps saved IDs to live parameter objects.
    fixed = ("lr", "weight_decay", "eps", "betas", "alpha")
    requested = [
        {key: group[key] for key in fixed if key in group}
        for group in optimizer.param_groups
    ]
    optimizer.load_state_dict(state)
    for index, (group, settings) in enumerate(zip(optimizer.param_groups, requested)):
        changes = apply_optimizer_settings(group, settings)
        if changes:
            logging.getLogger(__name__).warning(
                "Restored %s group %d with configured overrides (%s)",
                name,
                index,
                ", ".join(changes),
            )


def load_states(
    path: Union[str, os.PathLike],
    components: Mapping[str, Union[Module, Optimizer, RunningMeanStd]],
) -> None:
    """Restore trusted local checkpoints through each component's public loading API.

    Args:
        path (Union[str, os.PathLike]): Directory containing the expected files.
        components: Required filenames mapped to constructed modules, optimizers or running
            normalizers with matching layouts. Missing normalization files have no fallback.

    Returns:
        None: Files are deserialized onto CPU before restoration on the live device.
        Optimizers retain the current run's fixed hyperparameters while restoring
        the saved per-parameter history.

    Raises:
        OSError: A required file is missing or unreadable.
        RuntimeError: A component rejects an incompatible checkpoint state.
        ValueError: Running moments or optimizer parameter groups are incompatible.
    """
    for filename, component in components.items():
        state = th.load(os.path.join(path, filename), map_location="cpu")
        if isinstance(component, th.optim.Optimizer):
            load_optimizer_state(component, state, f"{Path(path).name}/{filename}")
        else:
            component.load_state_dict(state)


def save_delayed_state(
    path: Union[str, os.PathLike],
    counters: Mapping[str, int],
    *,
    filename: str = "targets.th",
    **modules: Optional[Module],
) -> None:
    """Save lagged parameters separately from the established online checkpoints.

    Args:
        path: Existing learner checkpoint directory.
        counters: Learner update counters controlling the next target refresh.
        filename: Independent file for nested explorers sharing the checkpoint directory.
        modules: Named delayed modules. A disabled mixer is represented by None.

    Returns:
        None: Writes tensor state dictionaries and integer counters to the selected file.
    """
    targets = {key: obj.state_dict() for key, obj in modules.items() if obj is not None}
    th.save({"targets": targets, "counters": dict(counters)}, os.path.join(path, filename))


def load_delayed_state(
    path: Union[str, os.PathLike],
    *,
    counter_names: Tuple[str, ...],
    target_schedule: Optional[TargetUpdateSchedule] = None,
    filename: str = "targets.th",
    **modules: Optional[Module],
) -> Dict[str, int]:
    """Restore the saved target networks and their refresh schedule together.

    Args:
        path: Checkpoint directory.
        counter_names: Update counters required independently of the optional schedule.
        target_schedule: If present, validate its clock and restore the last hard copy.
            Soft interpolation restores the target weights and starts without a hard clock.
        filename: Independent file for nested explorers sharing the checkpoint directory.
        modules: Named delayed modules. Disabled modules have a value of None.

    Returns:
        Saved counters for scheduling the next update.

    Raises:
        FileNotFoundError: The target checkpoint is absent.
        ValueError: The checkpoint has incompatible networks or update counters.
        RuntimeError: Saved and active network parameters differ in shape or keys.
    """
    source = os.path.join(path, filename)
    state = th.load(source, map_location="cpu")
    active = {key: module for key, module in modules.items() if module is not None}
    if not isinstance(state, dict) or set(state) != {"targets", "counters"}:
        raise ValueError(f"Invalid target checkpoint in {source}")
    targets, counters = state["targets"], state["counters"]
    if not isinstance(targets, dict) or targets.keys() != active.keys():
        raise ValueError(f"Expected target networks {sorted(active)} in {source}")
    if target_schedule is not None:
        # Only one clock was saved. Earlier Q learners always stored learner
        # steps, even when their YAML comments described episodes.
        key = target_schedule.counter_name
        if isinstance(counters, dict) and key not in counters:
            for saved, unit in (
                ("last_target_update_step", "learner_updates"),
                ("last_target_update_episode", "episodes"),
                ("last_target_update_critic_step", "critic_updates"),
            ):
                if saved in counters:
                    if target_schedule.interval_or_tau > 1:
                        raise ValueError(
                            f"Target counter {saved} in {source} requires "
                            f"target_update_unit={unit} for hard copies."
                        )
                    # Soft interpolation uses the actual target weights on every
                    # update. Validate the saved marker but discard its age.
                    key = saved
        counter_names = (*counter_names, key)
    if (
        not isinstance(counters, dict)
        or set(counters) != set(counter_names)
        or any(type(value) is not int or value < 0 for value in counters.values())
    ):
        raise ValueError(f"Expected nonnegative integer counters {counter_names} in {source}")
    for key, module in active.items():
        module.load_state_dict(targets[key])
    if target_schedule is not None:
        target_schedule.last_update = (
            counters[target_schedule.counter_name] if target_schedule.interval_or_tau > 1 else 0
        )
    return counters


def hard_update(
    *target_source_pairs: Union[
        Tuple[Module, Module],
        Tuple[basicController, basicController],
        Tuple[maddpgController, maddpgController],
        Tuple[nonSharedController, nonSharedController],
    ],
) -> None:
    """Copy online state to compatible targets without replacing target objects.

    Args:
        *target_source_pairs: Ordered ``(target, source)`` pairs of modules or
            controllers. Module copies include parameters and registered buffers;
            controllers retain their algorithm-specific ``load_state`` contract.

    Returns:
        None: Mutates each target in place. Does not copy optimizer state, change
        update schedules, or connect source/target parameter storage.

    Raises:
        RuntimeError: A module's source and target state layouts are incompatible.
    """
    for target, source in target_source_pairs:
        if isinstance(target, th.nn.Module):
            target.load_state_dict(source.state_dict())
        else:
            target.load_state(source)
