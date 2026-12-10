"""Return estimators shared by learners, with explicit masking and bootstrap rules."""

from __future__ import annotations

import numpy as np
import torch as th


def nstep_returns(
    rewards: th.Tensor,
    mask: th.Tensor,
    values: th.Tensor,
    nsteps: int,
    gamma: float,
    add_value_last_step: bool,
) -> th.Tensor:
    """Accumulate masked rewards and the caller's chosen n-step bootstrap.

    Args:
        rewards (Tensor): Rewards shaped ``[batch, transitions, agents]`` or with
            an agent axis that broadcasts to the value estimates.
        mask (Tensor): Valid-transition weights broadcastable to the rewards and
            values. The caller incorporates its terminal/padding convention.
        values (Tensor): Value estimates ``[batch, transitions + 1, agents]``,
            including the final observation; determines output dtype and device.
        nsteps (int): Nonnegative reward horizon before bootstrapping from values.
        gamma (float): Discount factor applied once per transition.
        add_value_last_step (bool): Whether the last stored reward also receives
            the final observation's discounted value when the horizon reaches it.

    Returns:
        Tensor: Targets shaped ``[batch, transitions, agents]``. Inputs are not
        mutated or detached; callers decide whether gradients through targets
        should be retained.
    """
    nstep_values = th.zeros_like(values[:, :-1])
    for t_start in range(rewards.size(1)):
        nstep_return_t = th.zeros_like(values[:, 0])
        for step in range(nsteps + 1):
            t = t_start + step
            if t >= rewards.size(1):
                break
            elif step == nsteps:
                nstep_return_t += gamma**step * values[:, t] * mask[:, t]
            elif t == rewards.size(1) - 1 and add_value_last_step:
                # This option preserves learners that bootstrap beyond the final
                # stored reward, rather than treating a collection limit as terminal.
                nstep_return_t += gamma**step * rewards[:, t] * mask[:, t]
                nstep_return_t += gamma ** (step + 1) * values[:, t + 1]
            else:
                nstep_return_t += gamma**step * rewards[:, t] * mask[:, t]
        nstep_values[:, t_start, :] = nstep_return_t
    return nstep_values


def gae_returns(
    rewards: th.Tensor,
    values: th.Tensor,
    continuation: th.Tensor,
    mask: th.Tensor,
    gamma: float,
    gae_lambda: float,
) -> th.Tensor:
    """Compute generalized-advantage returns with explicit terminal and padding masks.

    Args:
        rewards (Tensor): Rewards with leading ``[batch, transitions]`` axes;
            trailing singleton axes may broadcast across agents/value dimensions.
        values (Tensor): Denormalized values with one extra final timestep. All
            inputs must share a device and have compatible trailing dimensions.
        continuation (Tensor): Bootstrap/trace weights, usually one minus true
            termination. Time-limit truncations may retain a weight of one.
        mask (Tensor): Valid-transition weights; zero resets the backward trace
            and zeros the returned value at a padded timestep.
        gamma (float): Reward discount factor.
        gae_lambda (float): Discount factor for the advantage trace.

    Returns:
        Tensor: Returns with the shape, dtype, and device of ``values[:, :-1]``.
        This function does not detach values; callers own the gradient boundary.
    """
    returns = th.zeros_like(values[:, :-1])
    gae = 0
    for step in reversed(range(rewards.shape[1])):
        delta = (
            rewards[:, step] + gamma * values[:, step + 1] * continuation[:, step] - values[:, step]
        )
        # A terminal stops bootstrapping; padding also clears any trace carried
        # backward from later storage slots. These two masks serve different roles.
        gae = (delta + gamma * gae_lambda * continuation[:, step] * gae) * mask[:, step]
        returns[:, step] = (gae + values[:, step]) * mask[:, step]
    return returns


def standardize_advantages(
    advantages: th.Tensor, mask: th.Tensor, epsilon: float = 1e-5
) -> th.Tensor:
    """Standardize advantages using detached statistics from valid entries only.

    Args:
        advantages (Tensor): Floating-point advantages on the training device.
        mask (Tensor): Same-shaped validity mask. At least one valid entry is
            required for finite population statistics.
        epsilon (float): Stabilizer added to the population standard deviation.

    Returns:
        Tensor: Standardized advantages with the original shape and device.
        Statistics are computed on CPU without gradients; gradients can still
        flow through ``advantages``. Invalid outputs are not zeroed here, so the
        caller must apply its loss mask afterward.
    """
    samples = advantages.clone().detach().cpu().numpy()
    samples[mask.detach().cpu().numpy() == 0.0] = np.nan
    mean = th.from_numpy(np.nanmean(samples, keepdims=True)).to(advantages.device)
    std = th.from_numpy(np.nanstd(samples, keepdims=True)).to(advantages.device)
    return (advantages - mean) / (std + epsilon)
