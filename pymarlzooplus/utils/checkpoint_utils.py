from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict, Mapping, Optional, Tuple, Union

import torch as th

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.optim import Optimizer

    from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController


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
        None: Mutates the supplied components. Files are deserialized onto CPU,
        then each component's ``load_state_dict`` restores its own state/device
        behavior. Controller/explorer-specific loading remains with their callers.

    Raises:
        OSError: A required file is missing or unreadable.
        RuntimeError: A component rejects an incompatible checkpoint state.
        ValueError: Running moments are malformed or have incompatible feature dimensions.
    """
    for filename, component in components.items():
        state = th.load(os.path.join(path, filename), map_location="cpu")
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
    path: Union[str, os.PathLike], *, filename: str = "targets.th", **modules: Optional[Module]
) -> Dict[str, int]:
    """Restore delayed networks after the learner's legacy initialization.

    Args:
        path: Checkpoint directory. Older runs have no targets.th file.
        filename: Independent file for nested explorers sharing the checkpoint directory.
        modules: Same named target modules used when saving, on the learner device.

    Returns:
        Restored counters, or an empty mapping for legacy checkpoints. In that case
        the original per-learner target restoration remains in effect.

    Raises:
        KeyError: An enabled network is missing from a new checkpoint.
        RuntimeError: Saved and active network layouts differ.
    """
    filename = os.path.join(path, filename)
    if not os.path.isfile(filename):
        return {}
    state = th.load(filename, map_location="cpu")
    for key, module in modules.items():
        if module is not None:
            module.load_state_dict(state["targets"][key])
    return state["counters"]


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
