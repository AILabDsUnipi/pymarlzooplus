from __future__ import annotations

from importlib import import_module

from pymarlzooplus.envs.gym_registration import ensure_grid_registration

# Gymma imports this module only when LBF v3 is selected. Let lbforaging
# install its own tasks first, even when the caller has never imported it.
# Registering those same IDs here used to make their levels depend on which
# module ran last. Keep the package's original EnvSpec objects intact.
import_module("lbforaging")

# Additional vector layouts beyond lbforaging 2.0.0's built-in catalog.
# Each row gives the board side, sight radius, players, foods and cooperation.
# Full visibility omits the sight prefix in the registered name.
_EXTRA_LAYOUTS = (
    (25, 8, 8, 5, True),
    (25, 5, 8, 5, True),
    (50, 7, 8, 5, True),
    (30, 7, 7, 5, True),
    (30, 7, 7, 4, True),
    (30, 4, 8, 5, True),
    (15, 7, 5, 3, True),
    (11, 4, 3, 2, True),
    (15, 15, 3, 5, False),
    (15, 15, 3, 5, True),
    (20, 7, 5, 3, True),
    (20, 5, 5, 3, True),
    (11, 4, 4, 3, True),
    (12, 6, 2, 2, True),
)

for side, sight, players, foods, cooperative in _EXTRA_LAYOUTS:
    visibility = "" if sight == side else f"-{sight}s"
    suffix = "-coop" if cooperative else ""
    task_id = f"Foraging{visibility}-{side}x{side}-{players}p-{foods}f{suffix}-v3"

    # Match lbforaging's v3 registrations. With max_food_level=None, reset
    # sums the lowest min(3, players) levels sampled for this episode. Food
    # levels range from one to that sum. In cooperative tasks spawn_food uses
    # the sum for every item. The simulator tests the combined strength of
    # loading players, so fixing both players and food at three would let
    # one player load alone even when force_coop=True.
    ensure_grid_registration(
        task_id=task_id,
        entry_point="lbforaging.foraging:ForagingEnv",
        options={
            "players": players,
            "min_player_level": 1,
            "max_player_level": 2,
            "field_size": (side, side),
            "min_food_level": 1,
            "max_food_level": None,
            "max_num_food": foods,
            "sight": sight,
            "max_episode_steps": 50,
            "force_coop": cooperative,
            "grid_observation": False,
            "penalty": 0.0,
        },
    )
