"""Register only the bundled Gym environment family selected by its key."""

from importlib import import_module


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
