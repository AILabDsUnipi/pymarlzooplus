from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from lbforaging.foraging import ForagingEnv

from pymarlzooplus.envs.gym_registration import LBF_V3_ENTRY, ensure_grid_registration
from pymarlzooplus.utils.environments.foraging import foraging_grid_space, foraging_vector_space

if TYPE_CHECKING:
    from gymnasium.spaces import Box
    from numpy import ndarray


class RectangularForagingEnv(ForagingEnv):
    """Correct v3 vector bounds before the native simulator checks each row.

    Args:
        *args: Native ForagingEnv arguments.
        **kwargs: Simulator settings for a rectangular board in vector mode.
            The parent retains its observation encoder, reset and step rules.
    """

    def _get_observation_space(self) -> Box:
        """Use the actual order of both food and player coordinates.

        Returns:
            One float32 vector space with distinct row and column limits.
        """
        return foraging_vector_space(
            self.field_size,
            self.max_num_food,
            self._observe_agent_levels,
            self.max_player_level,
            self.max_food_level,
        )


class GridForagingEnv(ForagingEnv):
    """Declare the native LBF v3 grid shape before Gymnasium checks the bounds.

    Args:
        *args: Native ForagingEnv player, food and board settings.
        **kwargs: Native task options with grid_observation enabled. The
            simulator retains ownership of spawning, grid values and rewards.
    """

    def _get_observation_space(self) -> Box:
        """Describe the three layers returned by the released grid renderer.

        Returns:
            A float32 Box matching every axis of the bounds. lbforaging 2.0.0
            passes only len(low) as the shape, dropping both spatial axes.
        """
        return foraging_grid_space(
            self.sight,
            self._observe_agent_levels,
            self.max_player_level,
            self.max_food_level,
        )

    def _make_gym_obs(self) -> Tuple[ndarray, ...]:
        """Detach overlapping local crops from the simulator's shared board.

        Returns:
            One contiguous float32 array per player in native channel order.
            Editing one observation cannot alter any other player's input.
        """
        return tuple(view.copy() for view in super()._make_gym_obs())


# Gymma imports this module only for LBF v3. Importing ForagingEnv above
# installs the native tasks first. Keep their original EnvSpec objects intact
# so their levels never depend on the order of imports.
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
        entry_point=LBF_V3_ENTRY,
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
