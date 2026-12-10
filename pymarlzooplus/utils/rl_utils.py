"""Return estimators shared by learners, with explicit masking and bootstrap rules."""

import numpy as np
import torch as th


def nstep_returns(rewards, mask, values, nsteps, gamma, add_value_last_step):
    """Compute the existing PyMARL n-step target, including optional final bootstrap."""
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
                nstep_return_t += gamma**step * rewards[:, t] * mask[:, t]
                nstep_return_t += gamma ** (step + 1) * values[:, t + 1]
            else:
                nstep_return_t += gamma**step * rewards[:, t] * mask[:, t]
        nstep_values[:, t_start, :] = nstep_return_t
    return nstep_values


def gae_returns(rewards, values, continuation, mask, gamma, gae_lambda):
    """Compute masked GAE returns from already denormalized values (including t+1)."""
    returns = th.zeros_like(values[:, :-1])
    gae = 0
    for step in reversed(range(rewards.shape[1])):
        delta = (
            rewards[:, step] + gamma * values[:, step + 1] * continuation[:, step] - values[:, step]
        )
        gae = (delta + gamma * gae_lambda * continuation[:, step] * gae) * mask[:, step]
        returns[:, step] = (gae + values[:, step]) * mask[:, step]
    return returns


def standardize_advantages(advantages, mask, epsilon=1e-5):
    """Standardize valid advantages using the existing detached population statistics."""
    samples = advantages.clone().detach().cpu().numpy()
    samples[mask.detach().cpu().numpy() == 0.0] = np.nan
    mean = th.from_numpy(np.nanmean(samples, keepdims=True)).to(advantages.device)
    std = th.from_numpy(np.nanstd(samples, keepdims=True)).to(advantages.device)
    return (advantages - mean) / (std + epsilon)
