"""Controller adapter and observation helpers for scripted foraging agents."""

import logging

import numpy as np

_MAX_INT = 999999


class Agent:
    """Scripted-controller adapter delegating player attributes and recording chosen actions."""

    name = "Prototype Agent"

    def __repr__(self):
        """Return the controller's display name."""
        return self.name

    def __init__(self, player):
        """Initialize the configured object state and dimensions.

        Scripted-controller adapter delegating player attributes and recording chosen actions.
        """
        self.logger = logging.getLogger(__name__)
        self.player = player

    def __getattr__(self, item):
        """Delegate unknown attributes to the controlled player."""
        return getattr(self.player, item)

    def _step(self, obs):
        """Call the controller policy, record its action, and return that action."""
        self.observed_position = next((x for x in obs.players if x.is_self), None).position

        # saves the action to the history
        action = self.step(obs)
        self.history.append(action)

        return action

    def step(self, obs):
        """Define the policy decision hook in a concrete scripted agent."""
        raise NotImplemented("You must implement an agent")

    def _closest_food(self, obs, max_food_level=None, start=None):
        """Locate the nearest visible food by Manhattan distance, optionally limiting its level and
        search origin.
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
    def _make_state(obs):
        """Encode the observed field and player data into the controller's integer state
        representation.
        """
        state = str(obs.field)
        for c in ["]", "[", " ", "\n"]:
            state = state.replace(c, "")

        for a in obs.players:
            state = state + str(a.position[0]) + str(a.position[1]) + str(a.level)

        return int(state)

    def cleanup(self):
        """Provide an optional end-of-run cleanup hook for scripted controllers."""
        pass
