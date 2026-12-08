"""Bundled Overcooked planners package.

Package initialization exposes the environment's public objects or registers its supported
variants.
"""

import os
import pickle

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.static import PLANNERS_DIR
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import load_dict_from_file


def load_saved_action_manager(filename):
    """Load a pickled medium-level action manager from the bundled planner directory."""
    with open(os.path.join(PLANNERS_DIR, filename), "rb") as f:
        mlp_action_manager = pickle.load(f)
        return mlp_action_manager


def load_saved_motion_planner(filename):
    """Load a pickled motion planner from the bundled planner directory."""
    with open(os.path.join(PLANNERS_DIR, filename), "rb") as f:
        motion_planner = pickle.load(f)
        return motion_planner
