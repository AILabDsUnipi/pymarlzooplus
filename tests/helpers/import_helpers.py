from __future__ import annotations

import ast
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterator, Sequence


def load_functions(path: Path, names: Sequence[str], namespace: Dict[str, Any]) -> None:
    """Compile complete production functions without optional runtime imports.

    Args:
        path: Production source file, always read as UTF-8 by the fixture.
        names: Functions to load unchanged, including their annotations and docstrings.
        namespace: Execution globals containing real parsing/path dependencies and
            replacements only for experiment startup or plotting. Functions are added in place.

    Returns:
        None: Makes actual production orchestration callable with its focused dependencies.

    Raises:
        AssertionError: A requested production function no longer exists.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in functions} != set(names):
        raise AssertionError("Production configuration functions are missing")
    future = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations", asname=None)],
        level=0,
    )
    module = ast.Module(body=[future, *functions], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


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
