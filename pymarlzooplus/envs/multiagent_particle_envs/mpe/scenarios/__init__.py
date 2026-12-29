from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np


def display_colors(count: int) -> np.ndarray:
    """Provide stable display colors independent of policy and simulator draws.

    Args:
        count: Number of agent or landmark colors needed by the scenario.

    Returns:
        Fresh float64 RGB values of shape (count, 3) in [0, 1]. The standard
        ten-color plotting cycle preserves MultiSpeakerListener's default colors
        without loading a plotting package or reading process-wide style settings.
    """
    palette = np.array(
        [
            (31, 119, 180),
            (255, 127, 14),
            (44, 160, 44),
            (214, 39, 40),
            (148, 103, 189),
            (140, 86, 75),
            (227, 119, 194),
            (127, 127, 127),
            (188, 189, 34),
            (23, 190, 207),
        ],
    )
    return palette[np.arange(count) % len(palette)] / 255.0


def load(name: str) -> ModuleType:
    """Import the requested bundled scenario with a stable, pickleable module name.

    Importlib is available throughout the supported Python range; the former imp
    loader was removed in Python 3.12. Normal import caching also keeps scenario
    classes resolvable when multiprocessing serializes bound callback methods.

    Args:
        name (str): Bundled scenario filename, such as ``simple_spread.py``.

    Returns:
        ModuleType: Imported Python module exposing the selected scenario implementation.
    """
    return import_module("." + Path(name).stem, package=__name__)
