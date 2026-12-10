from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType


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
