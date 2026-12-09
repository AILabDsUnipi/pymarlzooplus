from __future__ import annotations

from typing import Optional

import numpy as np


class DecayThenFlatSchedule:
    """Evaluate a linear or exponential schedule clamped at its terminal value.

    Args:
        start (float): Initial exploration schedule value at environment step zero.
        finish (float): Terminal schedule value after the decay interval.
        time_length (int): Number of environment steps over which the schedule decays from
            start to finish.
        decay (str): Schedule shape: linear or exponential decay followed by a constant
            tail. Defaults to ``'exp'``.
    """

    def __init__(self, start: float, finish: float, time_length: int, decay: str = "exp") -> None:
        """Store schedule endpoints, duration, and the coefficients for the selected decay rule.

        Args:
            start (float): Initial exploration schedule value at environment step zero.
            finish (float): Terminal schedule value after the decay interval.
            time_length (int): Number of environment steps over which the schedule decays from
                start to finish.
            decay (str): Schedule shape: linear or exponential decay followed by a constant
                tail. Defaults to ``'exp'``.

        Returns:
            None: Initializes the instance in place.
        """

        self.start = start
        self.finish = finish
        self.time_length = time_length
        self.delta = (self.start - self.finish) / self.time_length
        self.decay = decay

        if self.decay in ["exp"]:
            self.exp_scaling = (
                (-1) * self.time_length / np.log(self.finish) if self.finish > 0 else 1
            )

    def eval(self, T: int) -> Optional[float]:
        r"""Return the scheduled value at step T using the configured decay and endpoint bounds.

        .. math::

            \epsilon(t)=\max(\epsilon_f,\epsilon_0-(\epsilon_0-\epsilon_f)t/T)

        This is the linear branch, where T is time_length. The exponential branch uses exp(-t /
        exp_scaling), clamped between the configured endpoints; unsupported decay names have no
        return branch.

        Args:
            T (int): Step at which to evaluate the schedule or report progress.

        Returns:
            Optional[float]: Scheduled value for linear or exponential decay. An unsupported
                decay name falls through and returns None.
        """
        if self.decay in ["linear"]:
            return max(self.finish, self.start - self.delta * T)
        elif self.decay in ["exp"]:
            return min(self.start, max(self.finish, np.exp(-T / self.exp_scaling)))

    pass
