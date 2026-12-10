"""Register only the bundled Gym environment family selected by its key."""

from importlib import import_module


def ensure_gym_registration(key):
    """Leave third-party Gym registrations to gym.make's module-prefixed loader."""
    if "lbforaging" in key:
        registration = "lbf_registration_v2" if "v2" in key else "lbf_registration"
    elif "mpe" in key:
        registration = "mpe_registration"
    elif "rware" in key and "v1" in key:
        registration = "rware_v1_registration"
    else:
        return
    import_module("pymarlzooplus.envs." + registration)
