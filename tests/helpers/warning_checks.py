from __future__ import annotations

import re
import warnings
from contextlib import contextmanager
from typing import Iterator, Type


@contextmanager
def expect_warning(category: Type[Warning], pattern: str) -> Iterator[None]:
    """Require a warning without querying every imported module's attributes.

    Some unittest versions probe __warningregistry__ on all loaded modules.
    PettingZoo 1.24.3 treats missing attributes on its MPE package as requested
    environment names and raises ImportError before the test body runs.

    Args:
        category: Expected warning category, including its subclasses.
        pattern: Regular expression that must match the warning text.

    Yields:
        None. Records warnings only for the operation under test, then restores
        the caller's warning filters even when that operation raises.

    Raises:
        AssertionError: No emitted warning matches both the category and message.
    """
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always", category)
        yield
    for record in records:
        if issubclass(record.category, category) and re.search(pattern, str(record.message)):
            return
    details = [f"{record.category.__name__}: {record.message}" for record in records]
    raise AssertionError(f"Expected {category.__name__} matching {pattern!r}, received {details}")
