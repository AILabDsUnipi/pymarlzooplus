from __future__ import annotations

import itertools

import gymnasium as gym

from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import (
    Action as Action,
    ObserationType,
    RewardType,
    Warehouse as Warehouse,
)
from pymarlzooplus.utils.environments.task_settings import (
    warehouse_default_requests as _warehouse_default_requests,
)

_sizes = {
    "tiny": (1, 3),
    "small": (2, 3),
    "medium": (2, 5),
    "large": (3, 5),
}

_difficulty = {"-easy": 2, "": 1, "-hard": 0.5}


def _request_count(size: str, diff: str, agents: int, height: int = 8) -> int:
    """Resolve the default request count for a named RWARE v1 layout.

    Args:
        size: Map name indexing the number of storage rows and columns.
        diff: Difficulty suffix selecting the per-robot multiplier.
        agents: Number of robots registered for this task.
        height: Cells per storage column, including shortened optional tasks.

    Returns:
        A playable initial queue size for both vector and image variants.
    """
    rows, columns = _sizes[size]
    return _warehouse_default_requests(int(agents * _difficulty[diff]), rows, columns, height)


_perms = itertools.product(
    _sizes.keys(),
    _difficulty,
    range(1, 20),
)

for size, diff, agents in _perms:
    # normal tasks
    gym.register(
        id=f"rware-{size}-{agents}ag{diff}-v1",
        entry_point="pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse:Warehouse",
        kwargs={
            "column_height": 8,
            "shelf_rows": _sizes[size][0],
            "shelf_columns": _sizes[size][1],
            "n_agents": agents,
            "msg_bits": 0,
            "sensor_range": 1,
            "request_queue_size": _request_count(size, diff, agents),
            "max_inactivity_steps": None,
            "max_steps": 500,
            "reward_type": RewardType.INDIVIDUAL,
        },
    )


def image_registration() -> None:
    """Register image and image-dictionary warehouse variants with optional direction-relative
    observations.

    Returns:
        None: No value is returned.
    """
    _observation_type = {
        "": ObserationType.FLATTENED,
        "-img": ObserationType.IMAGE,
        "-imgdict": ObserationType.IMAGE_DICT,
    }
    _image_directional = {"": True, "-Nd": False}
    _perms = itertools.product(
        _sizes.keys(),
        _difficulty,
        _observation_type,
        _image_directional,
        range(1, 20),
    )
    for size, diff, obs_type, directional, agents in _perms:
        if obs_type == "" and directional == "":
            # already registered before
            continue
        if directional != "" and obs_type == "":
            # directional values should only be used with image observations
            continue
        gym.register(
            id=f"rware{obs_type}{directional}-{size}-{agents}ag{diff}-v1",
            entry_point="pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse:Warehouse",
            kwargs={
                "column_height": 8,
                "shelf_rows": _sizes[size][0],
                "shelf_columns": _sizes[size][1],
                "n_agents": agents,
                "msg_bits": 0,
                "sensor_range": 1,
                "request_queue_size": _request_count(size, diff, agents),
                "max_inactivity_steps": None,
                "max_steps": 500,
                "reward_type": RewardType.INDIVIDUAL,
                "observation_type": _observation_type[obs_type],
                "image_observation_directional": _image_directional[directional],
            },
        )


def full_registration() -> None:
    """Register the expanded warehouse grid of layout sizes, sensor ranges, agent counts, and
    reward types.

    Returns:
        None: No value is returned.
    """
    _observation_type = {"": ObserationType.FLATTENED, "-img": ObserationType.IMAGE}
    _sensor_ranges = {f"-{sight}s": sight for sight in range(2, 6)}
    _sensor_ranges[""] = 1
    _image_directional = {"": True, "-Nd": False}
    _perms = itertools.product(
        _sizes.keys(),
        _difficulty,
        _observation_type,
        _sensor_ranges,
        _image_directional,
        range(1, 20),
        range(1, 16),
    )
    for size, diff, obs_type, sensor_range, directional, agents, column_height in _perms:
        # normal tasks with modified column height
        if directional != "" and obs_type == "":
            # directional should only be used with image observations
            continue
        gym.register(
            id=f"rware{obs_type}{directional}{sensor_range}-{size}-{column_height}h-{agents}ag{diff}-v1",
            entry_point="pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse:Warehouse",
            kwargs={
                "column_height": column_height,
                "shelf_rows": _sizes[size][0],
                "shelf_columns": _sizes[size][1],
                "n_agents": agents,
                "msg_bits": 0,
                "sensor_range": _sensor_ranges[sensor_range],
                "request_queue_size": _request_count(size, diff, agents, column_height),
                "max_inactivity_steps": None,
                "max_steps": 500,
                "reward_type": RewardType.INDIVIDUAL,
                "observation_type": _observation_type[obs_type],
                "image_observation_directional": _image_directional[directional],
            },
        )

    _rewards = {
        "indiv": RewardType.INDIVIDUAL,
        "global": RewardType.GLOBAL,
        "twostage": RewardType.TWO_STAGE,
    }

    _perms = itertools.product(
        range(1, 5),
        range(3, 10, 2),
        range(1, 16),
        range(1, 20),
        range(1, 20),
        _rewards,
        _observation_type,
        _sensor_ranges,
        _image_directional,
    )

    for rows, cols, column_height, agents, req, rew, obs_type, sensor_range, directional in _perms:
        gym.register(
            id=f"rware{obs_type}{directional}{sensor_range}-{rows}x{cols}-{column_height}h-{agents}ag-{req}req-{rew}-v1",
            entry_point="pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse:Warehouse",
            kwargs={
                "column_height": column_height,
                "shelf_rows": rows,
                "shelf_columns": cols,
                "n_agents": agents,
                "msg_bits": 0,
                "sensor_range": _sensor_ranges[sensor_range],
                "request_queue_size": req,
                "max_inactivity_steps": None,
                "max_steps": 500,
                "reward_type": _rewards[rew],
                "observation_type": _observation_type[obs_type],
                "image_observation_directional": _image_directional[directional],
            },
        )
