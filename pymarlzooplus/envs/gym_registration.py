from __future__ import annotations

import re
from contextlib import contextmanager, suppress
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Tuple, Union

from pymarlzooplus.utils.environments.task_settings import (
    warehouse_default_requests,
    warehouse_observation_options,
)

if TYPE_CHECKING:
    from gymnasium import Env
    from gymnasium.envs.registration import EnvSpec


LBF_V3_ENTRY = "lbforaging.foraging:ForagingEnv"
LBF_V3_GRID_ENTRY = "pymarlzooplus.envs.lbf_registration:GridForagingEnv"
LBF_V3_RECT_ENTRY = "pymarlzooplus.envs.lbf_registration:RectangularForagingEnv"
RWARE_V2_ENTRY = "rware.warehouse:Warehouse"
RWARE_V2_DICT_ENTRY = "pymarlzooplus.envs.rware_v2:DictionaryWarehouse"
RWARE_V2_IMAGE_ENTRY = "pymarlzooplus.envs.rware_v2:ImageWarehouse"


def _spatial_task(key: str) -> Union[str, EnvSpec]:
    """Resolve optional LBF and RWARE names inside each Gymma worker.

    Args:
        key: Module-prefixed task after selecting the bundled or external backend.

    Returns:
        The original key for regular or already registered tasks. Otherwise
        a per-instance Gymnasium specification derived from the corresponding
        vector task. Explicit gym.make arguments still override these defaults.

    Raises:
        ValueError: A grid name requests a sight radius outside the board.
        gymnasium.error.Error: The underlying vector task is unknown.
    """
    import gymnasium as gym

    module, _, name = key.partition(":")
    if name.startswith("Foraging-grid-"):
        if name in gym.registry:
            return key
        # The v3 grid catalog includes more sight radii than its vector
        # catalog. Prefer an exact vector counterpart (including our extra
        # maps and bundled v2), then use the full-view task's level rules.
        base = name.replace("Foraging-grid-", "Foraging-", 1)
        options: Dict[str, Any] = {"grid_observation": True}
        sight = re.fullmatch(r"Foraging-(\d+)s-((\d+)x\d+-.+)", base)
        if sight and base not in gym.registry:
            radius = int(sight.group(1))
            if not 1 <= radius <= int(sight.group(3)):
                raise ValueError(f"Invalid grid sight radius in {name}")
            options["sight"] = radius
            base = "Foraging-" + sight.group(2)
    elif name.startswith(("rware-img-", "rware-imgdict-")):
        # Importing the selected package registers the ordinary vector IDs.
        # Its bulk image catalog is optional and is process-local, so a
        # parent's registration alone would not reach a spawned worker.
        backend = import_module(module + ".warehouse")
        if name in gym.registry:
            return key
        kind = backend.ObserationType if name.endswith("-v1") else backend.ObservationType
        suffix = name.split("-", 2)[2]
        view = warehouse_observation_options(name, {})
        directional = view["image_observation_directional"]
        base = "rware-" + (suffix if directional else suffix[3:])
        options = {
            "observation_type": kind[view["observation_type"]],
            "image_observation_directional": directional,
        }
    else:
        return key

    # Preserve the spatial ID for diagnostics without changing the registered
    # vector task or installing thousands of unrelated names on every worker.
    spec = gym.spec(base)
    return replace(spec, id=name, kwargs={**spec.kwargs, **options})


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

    task = _spatial_task(key)
    if ":rware-" in key and ("observation_type" in kwargs or "image_observation_layers" in kwargs):
        # A saved task contains portable names. Resolve explicit overrides
        # to this version's enums before selecting the native adapter. Passing
        # a plain string to RWARE would silently select dictionary vectors.
        module, name = key.split(":", 1)
        backend = import_module(module + ".warehouse")
        kinds = backend.ObserationType if name.endswith("-v1") else backend.ObservationType
        view = warehouse_observation_options(name, kwargs)
        try:
            if "observation_type" in kwargs:
                kwargs["observation_type"] = kinds[view["observation_type"]]
            if "image_observation_layers" in kwargs:
                kwargs["image_observation_layers"] = tuple(
                    backend.ImageLayer[layer] for layer in view["image_observation_layers"]
                )
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid RWARE observation type or image layer in {name}") from error
    if key.startswith("lbforaging:") and key.endswith("-v3"):
        # LBF 2.0.0 fails while constructing the grid Box, before an
        # ObservationWrapper could run. Override only this instance's factory.
        # The same registered ID can concurrently serve a normal vector task.
        spec = gym.spec(key.split(":", 1)[1]) if isinstance(task, str) else task
        grid = kwargs.get("grid_observation", spec.kwargs.get("grid_observation", False))
        if spec.entry_point == LBF_V3_ENTRY:
            size = kwargs.get("field_size", spec.kwargs.get("field_size"))
            if grid:
                task = replace(spec, entry_point=LBF_V3_GRID_ENTRY)
            elif size is not None and size[0] != size[1]:
                # The native vector check runs inside reset and step, before
                # an observation wrapper can correct its reversed bounds.
                task = replace(spec, entry_point=LBF_V3_RECT_ENTRY)
    elif key.startswith("rware:") and key.endswith("-v2"):
        # Load the optional package only for its own tasks. Apply the same
        # bounds as bundled v1 to difficulty-derived queues, per instance.
        # Hard single-robot tasks otherwise have zero requests. On tiny easy
        # maps 16-19 robots request at least as many shelves as exist.
        rware = import_module("rware")
        spec = gym.spec(key.split(":", 1)[1]) if isinstance(task, str) else task
        settings = {**spec.kwargs, **kwargs}
        if spec.entry_point == RWARE_V2_ENTRY:
            # Repair observations at their source before Gymnasium checks
            # reset and step. Concurrent vector instances keep the native class.
            kind = settings.get("observation_type")
            if kind == rware.ObservationType.DICT:
                task = replace(spec, entry_point=RWARE_V2_DICT_ENTRY)
            elif kind in (rware.ObservationType.IMAGE, rware.ObservationType.IMAGE_DICT):
                task = replace(spec, entry_point=RWARE_V2_IMAGE_ENTRY)
        if (
            spec.entry_point == RWARE_V2_ENTRY
            and "request_queue_size" not in kwargs
            and "req-" not in spec.id
        ):
            requested = settings["request_queue_size"]
            if settings.get("layout"):
                # A text map supplies its own storage cells. Preserve the
                # single-robot minimum without inferring capacity from blocks.
                kwargs["request_queue_size"] = max(1, requested)
            else:
                kwargs["request_queue_size"] = warehouse_default_requests(
                    requested,
                    settings["shelf_rows"],
                    settings["shelf_columns"],
                    settings["column_height"],
                )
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
