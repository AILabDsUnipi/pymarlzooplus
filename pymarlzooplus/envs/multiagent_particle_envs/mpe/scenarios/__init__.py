from __future__ import annotations

import imp
import os.path as osp
from types import ModuleType


def load(name: str) -> ModuleType:
    """Load the requested bundled scenario file as a Python module.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.

    Returns:
        ModuleType: Imported Python module exposing the selected scenario implementation.
    """
    pathname = osp.join(osp.dirname(__file__), name)
    return imp.load_source("", pathname)
