from importlib import import_module
from typing import Dict, List, Union


def ensure_grid_registration(
    task_id: str,
    entry_point: str,
    options: Dict[str, Union[int, List[int]]],
) -> None:
    """Share a bundled grid task's Gymnasium registration across instances.

    The registry belongs to the whole process. Only the simulator defaults
    belong there. Training and evaluation pass their own horizons to gym.make.

    Args:
        task_id: Versioned Gymnasium identifier for the bundled task.
        entry_point: Import path of its native environment class.
        options: Fixed grid dimensions and actor counts for this identifier.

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
