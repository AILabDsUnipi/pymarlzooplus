from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType
from typing import Dict, Iterator


@contextmanager
def isolated_project_imports(packages: Dict[str, ModuleType]) -> Iterator[None]:
    """Temporarily replace project packages without unloading native dependencies.

    A blanket ``mock.patch.dict(sys.modules, ...)`` removes every module imported
    inside its context when restoring the dictionary. NumPy 2's native FFT module
    cannot be initialized a second time in one process. Restrict restoration to
    PyMARLZoo+ so test fixtures retain their original package isolation while real
    NumPy, SciPy, scikit-learn, and PyTorch imports remain cached normally.

    Args:
        packages: Temporary PyMARLZoo+ package modules used to bypass simulator imports.

    Yields:
        None: Executes the caller's imports with the supplied project packages.
    """
    original = {
        name: module
        for name, module in sys.modules.copy().items()
        if name == "pymarlzooplus" or name.startswith("pymarlzooplus.")
    }
    sys.modules.update(packages)
    try:
        yield
    finally:
        # Snapshot names before mutation; preserve every non-project import created
        # by a dependency, including lazily initialized compiled extension modules.
        for name in tuple(sys.modules):
            if name == "pymarlzooplus" or name.startswith("pymarlzooplus."):
                sys.modules.pop(name, None)
        sys.modules.update(original)
