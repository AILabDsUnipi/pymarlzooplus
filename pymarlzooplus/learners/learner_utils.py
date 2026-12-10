"""Shared optimization mechanics; algorithm losses and update schedules stay in learners."""

import torch as th


def train_value_critic(
    critic,
    target_critic,
    batch,
    rewards,
    mask,
    *,
    optimizer,
    parameters,
    grad_norm_clip,
    build_returns,
    return_statistics=None,
):
    """Perform the value-critic update shared by A2C and PPO."""
    with th.no_grad():
        target_vals = target_critic(batch).squeeze(3)
    if return_statistics is not None:
        target_vals = target_vals * th.sqrt(return_statistics.var) + return_statistics.mean
    target_returns = build_returns(rewards, mask, target_vals)
    if return_statistics is not None:
        return_statistics.update(target_returns)
        target_returns = (target_returns - return_statistics.mean) / th.sqrt(return_statistics.var)
    values = critic(batch)[:, :-1].squeeze(3)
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
