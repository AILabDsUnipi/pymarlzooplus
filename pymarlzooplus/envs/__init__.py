"""Environment factories that import simulator dependencies only when selected."""

from functools import partial
from importlib import import_module

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv as MultiAgentEnv

_WRAPPERS = {
    "gymma": ("gym_wrapper", "_GymmaWrapper"),
    "pettingzoo": ("pettingzoo_wrapper", "_PettingZooWrapper"),
    "overcooked": ("overcooked_wrapper", "_OvercookedWrapper"),
    "pressureplate": ("pressureplate_wrapper", "_PressurePlateWrapper"),
    "capturetarget": ("capturetarget_wrapper", "_CaptureTargetWrapper"),
    "boxpushing": ("boxpushing_wrapper", "_BoxPushingWrapper"),
}
REGISTRY_availability = list(_WRAPPERS)


def env_fn(env, **kwargs):
    """Retain the public constructor adapter for explicitly supplied environment classes."""
    return env(**kwargs)


def _load_wrapper(name):
    module, symbol = _WRAPPERS[name]
    return getattr(import_module("pymarlzooplus.envs." + module), symbol)


def _create_env(name, **kwargs):
    return env_fn(_load_wrapper(name), **kwargs)


def __getattr__(name):
    # Keep historical direct wrapper imports available without eagerly importing them.
    for key, (_, symbol) in _WRAPPERS.items():
        if name == symbol:
            return _load_wrapper(key)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))


REGISTRY = {name: partial(_create_env, name) for name in REGISTRY_availability}
