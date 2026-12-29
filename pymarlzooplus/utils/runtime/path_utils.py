from __future__ import annotations

import os
from typing import Union


def checked_load_step(load_step: Union[int, float]) -> int:
    """Validate a checkpoint step before resolving its nearest saved directory.

    Args:
        load_step: Zero for the latest checkpoint or a positive training step.

    Returns:
        An integer step, including for whole numbers written as 1e6 in a preset.

    Raises:
        ValueError: The request is a boolean, negative, fractional or nonfinite.
    """
    # False compares equal to zero and NaN makes min() keep the first directory.
    # Both can silently load unrelated weights and optimizer history.
    if type(load_step) is float and load_step.is_integer():
        load_step = int(load_step)
    if type(load_step) is not int or load_step < 0:
        raise ValueError("load_step must be a nonnegative integer (0 selects the latest step)")
    return load_step


def select_checkpoint(root: str, load_step: Union[int, float]) -> str:
    """Resolve the single model directory used for training state and W&B history.

    Args:
        root: Parent of numeric checkpoint directories.
        load_step: Zero selects the latest step. Positive steps select the nearest
            available step, preferring the earlier step on a tie.

    Returns:
        The original directory path, preserving leading zeroes. Unpublished
        checkpoint staging directories have nonnumeric names and are ignored.

    Raises:
        ValueError: The request is invalid, the parent has no saved steps or
            multiple directories represent the selected step.
    """
    load_step = checked_load_step(load_step)
    if not os.path.isdir(root):
        raise ValueError(f"Invalid checkpoint_path directory: {root}")
    steps = sorted(
        (int(name), name)
        for name in os.listdir(root)
        if name.isdecimal() and os.path.isdir(os.path.join(root, name))
    )
    if not steps:
        raise ValueError("checkpoint_path contains no numeric timestep directories")
    selected, _ = steps[-1] if load_step == 0 else min(steps, key=lambda x: abs(x[0] - load_step))
    # Sorting by name would otherwise select different directories for
    # "latest" and an exact request for the same numeric step (100 vs 000100).
    names = [name for step, name in steps if step == selected]
    if len(names) != 1:
        raise ValueError(f"Ambiguous checkpoint step {selected} in {root}: {names}")
    return os.path.join(root, names[0])


def safe_path_component(label: str) -> str:
    """Encode a display label as one directory component on Windows and POSIX.

    Ordinary names and Unicode are preserved. Windows-reserved characters, percent
    signs, leading spaces, and trailing spaces/dots use percent escapes. Device names
    escape their first character, including when followed by an extension. Escaping
    percent itself keeps labels such as ``a:b``, ``a_b``, and ``a%3Ab`` distinct.

    Args:
        label (str): Experiment or environment display name, never a complete path.

    Returns:
        str: Nonempty single component with no separators or Windows-reserved name.
            The empty label becomes ``%``; literal percent becomes ``%25``. Filesystem
            case sensitivity and path-length limits still apply. The label is unchanged
            in configuration and metadata; directory and filename construction use this value.
    """
    if not label:
        return "%"

    devices = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    devices.update(prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³")
    device_name = label.lstrip(" ").split(".", 1)[0].rstrip(" ").upper() in devices
    leading_spaces = len(label) - len(label.lstrip(" "))
    trailing_start = len(label.rstrip(" ."))
    encoded = []
    for index, character in enumerate(label):
        if (
            character in '<>:"/\\|?*%'
            or ord(character) < 32
            or index < leading_spaces
            or index >= trailing_start
            or (device_name and index == 0)
        ):
            encoded.append("%{:02X}".format(ord(character)))
        else:
            encoded.append(character)
    return "".join(encoded)
