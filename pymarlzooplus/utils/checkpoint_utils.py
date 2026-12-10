"""Save named component states while preserving PyMARL checkpoint filenames."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Mapping, Tuple, Union

import torch as th

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.optim import Optimizer

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController


def save_states(
    path: Union[str, os.PathLike], components: Mapping[str, Union[Module, Optimizer]]
) -> None:
    """Save named module/optimizer states using the existing checkpoint filenames.

    Args:
        path (Union[str, os.PathLike]): Existing checkpoint directory; the caller
            creates it and controls when a checkpoint is taken.
        components (Mapping[str, Union[Module, Optimizer]]): Relative filenames
            mapped to objects exposing PyTorch's ``state_dict`` API.

    Returns:
        None: Writes one state file per component without changing model weights,
        optimizer state, or device placement. Existing files are overwritten.

    Raises:
        OSError: A checkpoint file cannot be created or written.
    """
    for filename, component in components.items():
        th.save(component.state_dict(), os.path.join(path, filename))


def load_states(
    path: Union[str, os.PathLike], components: Mapping[str, Union[Module, Optimizer]]
) -> None:
    """Restore trusted local checkpoints through each component's public loading API.

    Args:
        path (Union[str, os.PathLike]): Directory containing the expected files.
        components (Mapping[str, Union[Module, Optimizer]]): Checkpoint filenames
            mapped to already constructed modules/optimizers with matching layouts.

    Returns:
        None: Mutates the supplied components. Files are deserialized onto CPU,
        then each component's ``load_state_dict`` restores its own state/device
        behavior. Controller/explorer-specific loading remains with their callers.

    Raises:
        OSError: A required file is missing or unreadable.
        RuntimeError: A component rejects an incompatible checkpoint state.
    """
    for filename, component in components.items():
        state = th.load(os.path.join(path, filename), map_location="cpu")
        component.load_state_dict(state)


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
