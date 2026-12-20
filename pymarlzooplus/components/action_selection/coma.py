from __future__ import annotations

from typing import TYPE_CHECKING

import torch as th

from pymarlzooplus.utils.runtime.config_utils import validate_coma_epsilon_schedule

if TYPE_CHECKING:
    from torch import Tensor


class ComaExploration:
    """Assign the COMA behavior policy at the start of each training collection.

    Args:
        mode: The paper's episode schedule or PyMARL's environment-step schedule.

    Attributes:
        mode: Validated schedule name.
        episodes: Number of training episodes assigned so far. The experiment
            restores this counter from episodes.txt when resuming collection.
    """

    def __init__(self, mode: str) -> None:
        """Initialize the schedule for a new controller.

        Args:
            mode: The selected COMA schedule.

        Returns:
            None. No sampling or model state is created.

        Raises:
            AssertionError: The schedule is unknown.
        """
        validate_coma_epsilon_schedule(mode)
        self.mode: str = mode
        self.episodes: int = 0

    def record(self, epsilon: Tensor, t_env: int) -> float:
        """Write one exploration weight per episode before its first action.

        Foerster et al. (2018, arXiv:1705.08926, p. 6) anneal over 750 training
        episodes. Number simultaneous episodes in batch order to preserve the
        same sequence of weights at every collection width. The oxwhirl/pymarl
        preset in src/config/algs/coma.yaml uses 100000 environment steps. Its
        runner advances that clock after all workers finish, so the collection
        shares one weight. Read the clock before the first policy forward pass.

        Args:
            epsilon: Writable floating episode field shaped (batch, 1) on the
                rollout device. Only training collections call this method.
            t_env: Completed training interactions before collection starts.

        Returns:
            Epsilon at the start of this collection for the runner's scalar log.
            Advances the episode counter once per row, including shorter episodes.
        """
        if self.mode == "paper":
            start = max(0.02, 0.5 - 0.48 * self.episodes / 750)
            if self.episodes < 750:
                rows = th.arange(epsilon.size(0), dtype=epsilon.dtype, device=epsilon.device)
                weights = 0.5 - 0.48 * (rows + self.episodes) / 750
                epsilon[:, 0] = weights.clamp_min(0.02)
            else:
                epsilon.fill_(start)
        else:
            start = max(0.01, 0.5 - 0.49 * t_env / 100000)
            epsilon.fill_(start)
        self.episodes += epsilon.size(0)
        return start

    @staticmethod
    def mix(policy: Tensor, available: Tensor, epsilon: Tensor) -> Tensor:
        r"""Apply the paper's bounded softmax to the legal policy at one timestep.

        For each agent with legal action set U, use
        \(\pi_\epsilon(a) = (1-\epsilon)\pi(a) + \epsilon / |U|\) on U.
        The same differentiable distribution must reach the sampler and COMA's
        counterfactual baseline, action log probability and entropy. Reuse the
        stored weight even when later collections have advanced the schedule.

        Args:
            policy: Normalized legal probabilities, possibly with batch and agent
                axes flattened. Illegal actions and empty padding rows are zero.
            available: Legal indicators shaped (batch, agents, actions).
            epsilon: Recorded weights shaped (batch, 1) on the same device.

        Returns:
            Probabilities shaped like available in the policy dtype. Empty rows
            remain zero. Gradients flow through the learned component only.
        """
        legal = available.bool().to(dtype=policy.dtype)
        uniform = legal / legal.sum(dim=-1, keepdim=True).clamp_min(1)
        weight = epsilon.to(dtype=policy.dtype).unsqueeze(-1)
        return (1 - weight) * policy.reshape_as(available) + weight * uniform
