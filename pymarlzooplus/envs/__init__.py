"""Environment factories that import simulator dependencies only when selected."""

from __future__ import annotations

from functools import partial
from importlib import import_module
from typing import Any, Type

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


def env_fn(env: Type[MultiAgentEnv], **kwargs: Any) -> MultiAgentEnv:
    """Construct an explicitly supplied environment through the public factory adapter.

    Args:
        env (Type[MultiAgentEnv]): Environment/wrapper class selected by the caller.
        **kwargs (Any): Backend-specific constructor options, forwarded unchanged.

    Returns:
        MultiAgentEnv: A new environment whose lifetime is owned by the runner.
    """
    return env(**kwargs)


def _load_wrapper(name: str) -> Type[MultiAgentEnv]:
    """Resolve one registered wrapper without importing other simulator backends.

    Args:
        name (str): Registry key such as ``gymma`` or ``pettingzoo``.

    Returns:
        Type[MultiAgentEnv]: Selected wrapper class, without creating an environment.

    Raises:
        KeyError: The registry key is unknown.
        ImportError: A dependency required by the selected backend is unavailable.
    """
    module, symbol = _WRAPPERS[name]
    return getattr(import_module("pymarlzooplus.envs." + module), symbol)


def _create_env(name: str, **kwargs: Any) -> MultiAgentEnv:
    """Construct a named environment from a pickleable module-level factory.

    Args:
        name (str): Registry key selecting the lazily imported wrapper.
        **kwargs (Any): Backend-specific constructor settings.

    Returns:
        MultiAgentEnv: Newly created environment, including any backend resources.
        Keeping this function module-level lets spawned workers resolve factories.
    """
    return env_fn(_load_wrapper(name), **kwargs)


def __getattr__(name: str) -> Type[MultiAgentEnv]:
    """Resolve historical direct wrapper imports only when callers request them.

    Args:
        name (str): Module attribute requested by Python's attribute/import machinery.

    Returns:
        Type[MultiAgentEnv]: Matching legacy wrapper class after its backend imports.

    Raises:
        AttributeError: The name is not one of the preserved wrapper attributes.
        ImportError: The requested wrapper's optional dependency is unavailable.
    """
    # Keep historical direct wrapper imports available without eagerly importing them.
    for key, (_, symbol) in _WRAPPERS.items():
        if name == symbol:
            return _load_wrapper(key)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))


REGISTRY = {name: partial(_create_env, name) for name in REGISTRY_availability}
