# defines the scenario upon which the world is built
"""Scenario interface defining world construction and episode reset behavior."""


class BaseScenario(object):
    """Interface connecting a task definition to the shared particle simulator."""

    # create elements of the world
    def make_world(self):
        """Construct and initialize the scenario's agents, landmarks, and world settings."""
        raise NotImplementedError()

    # create initial conditions of the world
    def reset_world(self, world):
        """Reset an existing world for the start of a new episode."""
        raise NotImplementedError()
