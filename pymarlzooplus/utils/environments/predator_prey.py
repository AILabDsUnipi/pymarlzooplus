from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


# Both sparse pursuit scenarios use these sizes and test the actual pair's
# radii after physics. Replay contains positions, but no size fields.
PREDATOR_RADIUS = 0.075
PREY_RADIUS = 0.05
CAPTURE_FACTOR = 1.8


def predator_prey_progress(
    observations: Tensor,
    mask: Tensor,
    terminated: Tensor,
    gamma: float,
) -> Tensor:
    """Compute a potential-based training reward for CooperativePredatorPrey.

    Two predators must be in range simultaneously. The second-smallest
    predator distance determines the gap to the capture radius. For a
    nonnegative gap g, use potential -g / (1 + g). This bounds the effect
    of distant starts and gives a capture zero potential.

    Args:
        observations: Floating replay observations [B, T+1, 3, 16]. Each
            predator sees the prey's relative x and y at indices 12 and 13.
        mask: Real transitions [B, T, 1], excluding padding and final slots.
        terminated: True terminal flags [B, T, 1], clear at a time limit.
        gamma: Same discount used for the learner's bootstrap target.

    Returns:
        Detached team bonuses [B, T, 1] in summed reward units on the
        observation dtype and device. Invalid transitions are zero.

    Raises:
        ValueError: The batch lacks the three predators' observation layout.
    """
    from pymarlzooplus.utils.learning.rl_utils import one_step_returns

    if observations.ndim != 4 or observations.shape[2:] != (3, 16):
        raise ValueError("CooperativePredatorPrey requires observations shaped [B, T+1, 3, 16]")
    offsets = observations[..., 12:14].detach()
    # The median of three distances is independent of which predator leads.
    second = offsets.norm(dim=-1).median(dim=-1, keepdim=True).values
    gap = (second - CAPTURE_FACTOR * (PREDATOR_RADIUS + PREY_RADIUS)).clamp_min(0)
    cost = gap / (1 + gap)
    # gamma * Phi(next) - Phi(current) = cost(current) - gamma * cost(next).
    # As in the TD target, a timeout retains its final potential and an
    # actual capture has zero successor potential even with a noisy final row.
    return one_step_returns(
        cost[:, :-1],
        mask,
        -cost[:, 1:],
        gamma,
        terminated=terminated,
    )
