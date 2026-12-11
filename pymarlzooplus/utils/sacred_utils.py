from __future__ import annotations

import importlib.util
import pkgutil
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from importlib.abc import Loader


def _find_loader(fullname: str) -> Optional[Loader]:
    """Preserve the removed pkgutil lookup contract using importlib's supported API.

    Sacred 0.8.7 probes optional packages while importing itself. Its handling of
    ``ImportError`` also covers modules cached without a valid ``__spec__``, so
    returning a ModuleSpec or exposing importlib's ValueError changes that behavior.
    This adapter follows CPython 3.13's ``Lib/pkgutil.py:find_loader`` contract,
    without its warning about the removal that has already happened in Python 3.14.

    Args:
        fullname (str): Absolute module name. Looking up a dotted name can import
            its parent package, just as the original pkgutil function did.

    Returns:
        Optional[Loader]: The spec's actual loader, or None for a missing module
            or a namespace spec without a loader. The target module is not executed.

    Raises:
        ImportError: The name is relative, or discovery raises ImportError,
            AttributeError, TypeError, or ValueError. Wrapped errors retain their
            original cause; unrelated finder exceptions propagate unchanged.
    """
    if fullname.startswith("."):
        raise ImportError("Relative module name {!r} not supported".format(fullname))
    try:
        spec = importlib.util.find_spec(fullname)
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        # Sacred intentionally catches ImportError for optional dependency probes.
        message = "Error while finding loader for {!r} ({}: {})"
        raise ImportError(message.format(fullname, type(error), error)) from error
    return spec.loader if spec is not None else None


def prepare_sacred_import() -> None:
    """Restore only the missing API needed by Sacred before its first import.

    This temporary bridge keeps the official Sacred distribution usable after
    Python 3.14 removed ``pkgutil.find_loader``. It does nothing when that attribute
    exists, preserving older Python implementations and any caller-supplied shim.
    Importing this utility alone neither loads Sacred nor changes pkgutil.

    Returns:
        None: If necessary, installs a process-wide pkgutil attribute that remains
            available for later optional-dependency checks. Repeated calls are safe.
            Remove this bridge when the supported Sacred release uses find_spec.
    """
    if not hasattr(pkgutil, "find_loader"):
        pkgutil.find_loader = _find_loader
