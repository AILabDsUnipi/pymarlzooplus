"""Joint-value mixing networks and lazy construction by registered name."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace
from typing import TYPE_CHECKING, Collection, Optional

if TYPE_CHECKING:
    from torch.nn import Module

REGISTRY = {
    "vdn": ("vdn_mixer", "vdnMixer"),
    "qmix": ("qmix_mixer", "qmixMixer"),
    "maven": ("maven_mixer", "mavenMixer"),
    "qplex": ("qplex_mixer", "qplexMixer"),
    "qplex_qatten": ("qplex_qatten_mixer", "qplexQattenMixer"),
    "qtran_base": ("qtran_mixer", "qtranMixer"),
}


def build_mixer(args: SimpleNamespace, allowed: Optional[Collection[str]] = None) -> Module:
    """Load the selected mixer without widening a learner's supported mixer choices.

    Args:
        args (SimpleNamespace): Merged configuration containing ``mixer`` and that
            mixer's architecture settings. VDN needs no constructor configuration.
        allowed (Optional[Collection[str]]): Caller-supported names. None permits
            any registered mixer; an empty collection permits none.

    Returns:
        Module: A newly constructed mixer, with device placement left to its learner.
        Imports only the selected mixer's implementation.

    Raises:
        ValueError: The mixer is unregistered or not supported by the calling learner.
    """
    name = args.mixer
    if name not in REGISTRY or (allowed is not None and name not in allowed):
        raise ValueError("Mixer {} not recognised.".format(name))
    module, symbol = REGISTRY[name]
    cls = getattr(import_module("pymarlzooplus.modules.mixers." + module), symbol)
    return cls() if name == "vdn" else cls(args)
