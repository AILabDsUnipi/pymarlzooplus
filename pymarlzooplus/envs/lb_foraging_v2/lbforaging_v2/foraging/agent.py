from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.environment import (
        Player,
    )


_MAX_INT = 999999


class Agent:
    """Scripted-controller adapter delegating player attributes and recording chosen actions.

    Args:
        player (Player): Foraging player whose position, strength, and legal actions are
            used by this operation.
    """

    name = "Prototype Agent"

    def __repr__(self) -> str:
        """Return the controller's display name.

        Returns:
            str: the controller's display name.
        """
        return self.name

    def __init__(self, player: Player) -> None:
        """Initialize the configured object state and dimensions.

        Scripted-controller adapter delegating player attributes and recording chosen actions.

        Args:
            player (Player): Foraging player whose position, strength, and legal actions are
                used by this operation.

        Returns:
            None: Initializes the instance in place.
        """
        self.logger = logging.getLogger(__name__)
        self.player = player

    def __getattr__(self, item: str) -> Any:
        """Delegate unknown attributes to the controlled player.

        Args:
            item (str): Player attribute name requested through the policy proxy.

        Returns:
            Any: Delegate unknown attributes to the controlled player.
        """
        return getattr(self.player, item)

    def _step(self, obs: Any) -> int:
        """Call the controller policy, record its action, and return that action.

        Args:
            obs (Any): Foraging observation record with field, players, actions, and game_over
                attributes; its namedtuple class is created by the environment.

        Returns:
            int: Discrete foraging action chosen by the attached scripted policy; abstract
                policies raise NotImplementedError.
        """
        self.observed_position = next((x for x in obs.players if x.is_self), None).position

        # saves the action to the history
        action = self.step(obs)
        self.history.append(action)

        return action

    def step(self, obs: Any) -> int:
        """Define the policy decision hook in a concrete scripted agent.

        Args:
            obs (Any): Foraging observation record with field, players, actions, and game_over
                attributes; its namedtuple class is created by the environment. Accepted for
                interface compatibility; this implementation does not read it directly.

        Returns:
            int: Discrete foraging action chosen by the attached scripted policy; abstract
                policies raise NotImplementedError.
        """
        raise NotImplemented("You must implement an agent")

    def _closest_food(
        self,
        obs: Any,
        max_food_level: Optional[int] = None,
        start: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[ndarray, ndarray]]:
        """Locate the nearest visible food by Manhattan distance, optionally limiting its level and
        search origin.

        Args:
            obs (Any): Foraging observation record with field, players, actions, and game_over
                attributes; its namedtuple class is created by the environment.
            max_food_level (Optional[int]): Minimum or maximum strength level used when
                generating players or food. Defaults to ``None``.
            start (Optional[Tuple[int, int]]): Reference field coordinate used for neighborhood
                translation or nearest-food search. Defaults to ``None``.

        Returns:
            Optional[Tuple[ndarray, ndarray]]: Tuple containing ``r[min_idx]``, ``c[min_idx]``
                in that order.
        """
        if start is None:
            x, y = self.observed_position
        else:
            x, y = start

        field = np.copy(obs.field)

        if max_food_level:
            field[field > max_food_level] = 0

        r, c = np.nonzero(field)
        try:
            min_idx = ((r - x) ** 2 + (c - y) ** 2).argmin()
        except ValueError:
            return None

        return r[min_idx], c[min_idx]

    @staticmethod
    def _make_state(obs: Any) -> int:
        """Encode the observed field and player data into the controller's integer state
        representation.

        Args:
            obs (Any): Foraging observation record with field, players, actions, and game_over
                attributes; its namedtuple class is created by the environment.

        Returns:
            int: Encode the observed field and player data into the controller's integer state
                representation.
        """
        state = str(obs.field)
        for c in ["]", "[", " ", "\n"]:
            state = state.replace(c, "")

        for a in obs.players:
            state = state + str(a.position[0]) + str(a.position[1]) + str(a.level)

        return int(state)

    def cleanup(self) -> None:
        """Provide an optional end-of-run cleanup hook for scripted controllers.

        Returns:
            None: No value is returned.
        """
        pass
