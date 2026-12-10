"""Save named component states while preserving PyMARL checkpoint filenames."""

import os

import torch as th


def save_states(path, components):
    """Save filename-to-module/optimizer mappings using their public state_dict API."""
    for filename, component in components.items():
        th.save(component.state_dict(), os.path.join(path, filename))


def load_states(path, components):
    """Load named states onto CPU before each component restores its own device state."""
    for filename, component in components.items():
        state = th.load(os.path.join(path, filename), map_location="cpu")
        component.load_state_dict(state)


def hard_update(*target_source_pairs):
    """Copy complete module state, or use a controller's existing load_state contract."""
    for target, source in target_source_pairs:
        if isinstance(target, th.nn.Module):
            target.load_state_dict(source.state_dict())
        else:
            target.load_state(source)
