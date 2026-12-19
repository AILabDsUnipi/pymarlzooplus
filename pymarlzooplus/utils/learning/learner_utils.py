from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple

import torch as th

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module, Parameter
    from torch.optim import Optimizer

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.components.data_processing.normalization import RunningMeanStd


def train_value_critic(
    critic: Module,
    target_critic: Module,
    batch: EpisodeBatch,
    rewards: Tensor,
    mask: Tensor,
    *,
    optimizer: Optimizer,
    parameters: Iterable[Parameter],
    grad_norm_clip: float,
    build_returns: Callable[[Tensor, Tensor, Tensor], Tensor],
    return_statistics: Optional[RunningMeanStd] = None,
) -> Tuple[Tensor, Dict[str, List[float]]]:
    """Perform one masked value-critic optimizer step for A2C/PPO learners.

    Args:
        critic (Module): Online critic returning ``[batch, time, agents, 1]``.
        target_critic (Module): Target critic with the same contract; evaluated
            without gradients, including the final bootstrap observation.
        batch (EpisodeBatch): Replay/rollout data on the critics' device.
        rewards (Tensor): Transition rewards broadcastable to ``[batch, time - 1,
            agents]``. Algorithm-specific reward normalization happens upstream.
        mask (Tensor): Valid-transition weights with the same target layout and
            positive sum. Each team's agents share a validity indicator. Final
            observation-only slots and padding are excluded from losses and moments.
        optimizer (Optimizer): Optimizer owning the online critic parameters.
        parameters (Iterable[Parameter]): Parameters whose gradients are clipped.
        grad_norm_clip (float): Maximum total gradient norm before the update.
        build_returns (Callable): Algorithm-owned estimator called with rewards,
            mask, and denormalized target values, returning per-transition targets.
        return_statistics (Optional[RunningMeanStd]): Running return moments. When
            provided, updates them in place and trains against normalized targets.

    Returns:
        Tuple[Tensor, Dict[str, List[float]]]: Masked TD errors and single-element
        statistic lists expected by the existing learner logging/epoch aggregation.
        TD errors retain the online computation graph; callers detach as needed.
        Performs an optimizer step but does not update target-network weights.
    """
    with th.no_grad():
        target_vals = target_critic(batch).squeeze(3)
    if return_statistics is not None:
        # Estimate returns in reward units first; only the critic's supervised
        # targets are normalized using the newly updated running moments.
        target_vals = target_vals * th.sqrt(return_statistics.var) + return_statistics.mean
    target_returns = build_returns(rewards, mask, target_vals)
    if return_statistics is not None:
        return_statistics.update(target_returns[mask[:, :, 0].bool()])
        target_returns = (target_returns - return_statistics.mean) / th.sqrt(return_statistics.var)
    return optimize_value_critic(
        critic(batch)[:, :-1].squeeze(3),
        target_returns,
        mask,
        optimizer=optimizer,
        parameters=parameters,
        grad_norm_clip=grad_norm_clip,
    )


def optimize_value_critic(
    values: Tensor,
    target_returns: Tensor,
    mask: Tensor,
    *,
    optimizer: Optimizer,
    parameters: Iterable[Parameter],
    grad_norm_clip: float,
) -> Tuple[Tensor, Dict[str, List[float]]]:
    """Fit fresh predictions to prepared returns for one value update.

    Keeping the fit separate lets PPO reuse detached rollout targets across
    epochs while computing a new critic gradient at every optimizer step.

    Args:
        values: Live predictions shaped (batch, transitions, agents).
        target_returns: Matching targets in the critic's output units.
        mask: Valid agent transitions, excluding padding and the final observation.
        optimizer: Optimizer for the live critic.
        parameters: Live critic parameters to clip.
        grad_norm_clip: Maximum total gradient norm.

    Returns:
        Masked pre-update errors and diagnostics for the completed critic step.
    """
    # Only the online critic receives gradients, regardless of the return builder.
    masked_td_error = (target_returns.detach() - values) * mask
    loss = (masked_td_error**2).sum() / mask.sum()
    optimizer.zero_grad()
    loss.backward()
    grad_norm = th.nn.utils.clip_grad_norm_(parameters, grad_norm_clip)
    optimizer.step()
    mask_elems = mask.sum().item()
    statistics = {
        "critic_loss": [loss.item()],
        "critic_grad_norm": [grad_norm.item()],
        "td_error_abs": [masked_td_error.abs().sum().item() / mask_elems],
        "target_mean": [(target_returns * mask).sum().item() / mask_elems],
        "q_taken_mean": [(values * mask).sum().item() / mask_elems],
    }
    return masked_td_error, statistics
