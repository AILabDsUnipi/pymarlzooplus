from __future__ import annotations

import os
import pickle
from typing import TYPE_CHECKING

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.static import PLANNERS_DIR
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import (
    load_dict_from_file,
)

if TYPE_CHECKING:
    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.planning.planners import (
        MediumLevelActionManager,
        MotionPlanner,
    )


def load_saved_action_manager(filename: str) -> MediumLevelActionManager:
    """Load a pickled medium-level action manager from the bundled planner directory.

    Args:
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        MediumLevelActionManager: Deserialized planner from the requested cache file.
    """
    with open(os.path.join(PLANNERS_DIR, filename), "rb") as f:
        mlp_action_manager = pickle.load(f)
        return mlp_action_manager


def load_saved_motion_planner(filename: str) -> MotionPlanner:
    """Load a pickled motion planner from the bundled planner directory.

    Args:
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        MotionPlanner: Deserialized planner from the requested cache file.
    """
    with open(os.path.join(PLANNERS_DIR, filename), "rb") as f:
        motion_planner = pickle.load(f)
        return motion_planner
