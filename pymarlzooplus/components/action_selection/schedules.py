"""Exploration schedules evaluated in environment steps.

Controllers pass the runner's cumulative ``t_env`` to action selectors.
Selectors use these schedules to update their exploration rate independently
of minibatch updates performed by learners.
"""

import numpy as np


class DecayThenFlatSchedule:
    """Evaluate a linear or exponential schedule clamped at its terminal value."""

    def __init__(self, start, finish, time_length, decay="exp"):
        """Store schedule endpoints, duration, and the coefficients for the selected decay rule."""

        self.start = start
        self.finish = finish
        self.time_length = time_length
        self.delta = (self.start - self.finish) / self.time_length
        self.decay = decay

        if self.decay in ["exp"]:
            self.exp_scaling = (
                (-1) * self.time_length / np.log(self.finish) if self.finish > 0 else 1
            )

    def eval(self, T):
        """Return the scheduled value at step T using the configured decay and endpoint bounds."""
        if self.decay in ["linear"]:
            return max(self.finish, self.start - self.delta * T)
        elif self.decay in ["exp"]:
            return min(self.start, max(self.finish, np.exp(-T / self.exp_scaling)))

    pass
