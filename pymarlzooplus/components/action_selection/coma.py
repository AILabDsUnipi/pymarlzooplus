from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch as th

from pymarlzooplus.utils.runtime.config_utils import validate_coma_exploration

if TYPE_CHECKING:
    from torch import Tensor


class ComaExploration:
    """Assign the COMA behavior policy at the start of each training collection.

    Args:
        args: Merged COMA settings for a shared or non-shared policy.

    Attributes:
        start: Uniform mixing probability before any training.
        finish: Minimum mixing probability after annealing.
        duration: Positive number of training episodes or environment steps.
        unit: Clock that drives the linear decay.
        episodes: Number of training episodes assigned so far. The experiment
            restores this counter from episodes.txt when resuming collection.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Resolve the schedule once, independently of the model and optimizer.

        Args:
            args: Probability endpoints, annealing duration and clock unit.

        Returns:
            None. New controllers start at zero training episodes.

        Raises:
            AssertionError: The exploration settings are invalid.
        """
        validate_coma_exploration(args)
        self.start: float = float(args.epsilon_start)
        self.finish: float = float(args.epsilon_finish)
        self.duration: int = args.epsilon_anneal_time
        self.unit: str = args.epsilon_anneal_unit
        self.episodes: int = 0

    def record(self, epsilon: Tensor, t_env: int) -> float:
        """Write one exploration weight per episode before its first action.

        Foerster et al. (2018, arXiv:1705.08926, p. 6) reduce epsilon from 0.5
        to 0.02 over 750 training episodes. Number simultaneous episodes in batch
        order to preserve the same sequence of weights at every collection width.

        The oxwhirl/pymarl preset in src/config/algs/coma.yaml instead uses 0.5
        to 0.01 over 100000 environment steps. The runner advances that clock
        after all workers finish, so the collection shares one weight. In both
        cases, the first forward pass uses the current training clock.

        Args:
            epsilon: Writable floating episode field shaped (batch, 1) on the
                rollout device. Only training collections call this method.
            t_env: Completed training interactions before collection starts.

        Returns:
            Epsilon at the start of this collection for the runner's scalar log.
            Advances the episode counter once per row, including shorter episodes.
        """
        by_episode = self.unit == "episodes"
        count = self.episodes if by_episode else t_env
        span = self.start - self.finish
        if count >= self.duration or span == 0:
            first = self.finish
            epsilon.fill_(first)
        else:
            first = max(self.finish, self.start - span * count / self.duration)
            if by_episode:
                # The last parallel batch can straddle the end of the schedule.
                # Write the exact floor to all rows at or beyond that boundary.
                active = min(epsilon.size(0), self.duration - count)
                rows = th.arange(active, dtype=epsilon.dtype, device=epsilon.device)
                weights = self.start - span * (rows + count) / self.duration
                epsilon[:active, 0] = weights.clamp_min(self.finish)
                if active < epsilon.size(0):
                    epsilon[active:].fill_(self.finish)
            else:
                epsilon.fill_(first)
        self.episodes += epsilon.size(0)
        return first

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
