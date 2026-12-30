from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Tuple, Union

if TYPE_CHECKING:
    from gymnasium import Env
    from gymnasium.envs.registration import EnvSpec


LBF_V3_ENTRY = "lbforaging.foraging:ForagingEnv"
LBF_V3_GRID_ENTRY = "pymarlzooplus.envs.lbf_registration:GridForagingEnv"


@contextmanager
def make_gym_env(key: str, **kwargs: Any) -> Iterator[Env]:
    """Keep the backend open only if its PyMARL wrapper finishes construction.

    The runner can close an environment only after the factory returns it.
    Until then, even a failed seed or space conversion must release the
    object returned by Gymnasium. The outer wrappers may still be missing.

    Args:
        key: Registered Gymnasium task identifier, optionally module-prefixed.
        **kwargs: Task-specific settings or simulator objects passed to gym.make.

    Yields:
        The new Gymnasium environment. On successful setup the caller owns
        it and closes it through its normal wrapper chain after collection.

    Raises:
        BaseException: Propagates the original construction error or interrupt,
            even if the simulator also raises during cleanup.
    """
    import gymnasium as gym

    task: Union[str, EnvSpec] = key
    if key.startswith("lbforaging:") and key.endswith("-v3"):
        # LBF 2.0.0 fails while constructing the grid Box, before an
        # ObservationWrapper could run. Override only this instance's factory.
        # The same registered ID can concurrently serve a normal vector task.
        spec = gym.spec(key.split(":", 1)[1])
        grid = kwargs.get("grid_observation", spec.kwargs.get("grid_observation", False))
        if spec.entry_point == LBF_V3_ENTRY and grid:
            task = replace(spec, entry_point=LBF_V3_GRID_ENTRY)
    env = gym.make(task, **kwargs)
    try:
        yield env
    except BaseException:
        with suppress(BaseException):
            env.close()
        raise


def ensure_grid_registration(
    task_id: str,
    entry_point: str,
    options: Dict[str, Union[int, float, List[int], Tuple[int, int], None]],
) -> None:
    """Share a grid task's Gymnasium registration across instances.

    The registry belongs to the whole process. Only the simulator defaults
    belong there. Each wrapper applies its own collection limit independently.

    Args:
        task_id: Versioned Gymnasium identifier for the task.
        entry_point: Import path of its native environment class.
        options: Simulator defaults including grid dimensions, actor counts,
            level bounds, cooperation flags and native interaction budgets.

    Returns:
        None. Registers a missing task once or reuses its unchanged specification.

    Raises:
        ValueError: A different specification already owns this identifier.
    """
    from gymnasium.envs.registration import EnvSpec, register, registry

    existing = registry.get(task_id)
    if existing is None:
        register(id=task_id, entry_point=entry_point, kwargs=options)
    elif existing != EnvSpec(id=task_id, entry_point=entry_point, kwargs=options):
        raise ValueError(f"Conflicting Gymnasium registration for {task_id}.")


def ensure_gym_registration(key: str) -> None:
    """Register the selected bundled Gym family without loading unrelated families.

    Args:
        key (str): Configured environment ID, optionally prefixed by its package.
            Legacy LBF/MPE/RWARE IDs select their corresponding registration module.

    Returns:
        None: Imports the selected registration module for its registration side
        effects. Other IDs are left to ``gym.make`` and its module-prefixed loader.
        Python's module cache prevents repeated imports from registering twice.
    """
    if "lbforaging" in key:
        registration = "lbf_registration_v2" if "v2" in key else "lbf_registration"
    elif "mpe" in key:
        registration = "mpe_registration"
    elif "rware" in key and "v1" in key:
        registration = "rware_v1_registration"
    else:
        return
    import_module("pymarlzooplus.envs." + registration)
