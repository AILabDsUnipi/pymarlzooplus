"""Joint-value mixing networks and lazy construction by registered name."""

from importlib import import_module

REGISTRY = {
    "vdn": ("vdn_mixer", "vdnMixer"),
    "qmix": ("qmix_mixer", "qmixMixer"),
    "maven": ("maven_mixer", "mavenMixer"),
    "qplex": ("qplex_mixer", "qplexMixer"),
    "qplex_qatten": ("qplex_qatten_mixer", "qplexQattenMixer"),
    "qtran_base": ("qtran_mixer", "qtranMixer"),
}


def build_mixer(args, allowed=None):
    """Construct a mixer without widening the calling learner's supported choices."""
    name = args.mixer
    if name not in REGISTRY or (allowed is not None and name not in allowed):
        raise ValueError("Mixer {} not recognised.".format(name))
    module, symbol = REGISTRY[name]
    cls = getattr(import_module("pymarlzooplus.modules.mixers." + module), symbol)
    return cls() if name == "vdn" else cls(args)
