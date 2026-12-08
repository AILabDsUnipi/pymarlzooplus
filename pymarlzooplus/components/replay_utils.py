"""Shared episode priorities and loss weighting for off-policy replay."""

import math
import torch as th


def validate_replay_config(args, learner_class):
    if not args.prioritized_buffer:
        return
    if not getattr(learner_class, "supports_per", False):
        raise ValueError(
            "{} does not support prioritized replay. On-policy algorithms must use "
            "prioritized_buffer=False.".format(args.learner)
        )
    for name in ("prioritized_buffer_alpha", "prioritized_buffer_beta", "prioritized_buffer_beta_finish"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("{} must be between 0 and 1".format(name))
    if args.prioritized_buffer_beta_finish < args.prioritized_buffer_beta:
        raise ValueError("prioritized_buffer_beta_finish must be at least prioritized_buffer_beta")


def replay_beta(args, t_env):
    """Anneal the importance-sampling correction over the training budget."""
    fraction = min(max(t_env / max(args.t_max, 1), 0.0), 1.0)
    return args.prioritized_buffer_beta + fraction * (
        args.prioritized_buffer_beta_finish - args.prioritized_buffer_beta
    )


def weight_episodes(values, per_weights=None):
    """Broadcast detached importance weights over a batch-first loss tensor."""
    if per_weights is None:
        return values
    weights = th.as_tensor(per_weights, dtype=values.dtype, device=values.device).detach()
    if weights.shape != (values.shape[0],):
        raise ValueError("PER requires one importance weight per episode")
    if not th.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("PER importance weights must be finite and non-negative")
    return values * weights.reshape((-1,) + (1,) * (values.ndim - 1))


def episode_priorities(td_error, mask):
    """Mean absolute, unweighted TD error over valid timesteps and agents."""
    mask = mask.expand_as(td_error)
    dimensions = tuple(range(1, td_error.ndim))
    priorities = (td_error.detach().abs() * mask).sum(dim=dimensions)
    priorities /= mask.sum(dim=dimensions).clamp_min(1)
    return priorities.cpu().numpy()
