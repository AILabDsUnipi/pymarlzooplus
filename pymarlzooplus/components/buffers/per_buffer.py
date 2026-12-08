"""Prioritized episode replay, priority sampling, and loss-weighting helpers."""

import math
import random

import numpy as np
import torch as th

from .regular_buffer import EpisodeBatch


class SumTree:
    """Sum and minimum priority trees with O(log capacity) updates and draws."""

    def __init__(self, max_size):
        if max_size < 1:
            raise ValueError("Replay capacity must be positive")
        self.max_size = max_size
        self.tree_level = (max_size - 1).bit_length() + 1
        self.tree_size = 2 ** self.tree_level - 1
        self.leaf_start = 2 ** (self.tree_level - 1) - 1
        self.tree = [0.0] * self.tree_size
        self.minimum = [math.inf] * self.tree_size
        self.size = 0
        self.cursor = 0

    def add(self, value):
        index = self.cursor
        self.cursor = (self.cursor + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        self.val_update(index, value)

    def get_val(self, index):
        return self.tree[self.leaf_start + index]

    def min_value(self):
        return self.minimum[0]

    def val_update(self, index, value):
        if not 0 <= index < self.max_size:
            raise IndexError("Priority index is outside the tree")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Tree values must be finite and non-negative")
        node = self.leaf_start + index
        self.tree[node] = value
        self.minimum[node] = value if value > 0 else math.inf
        while node:
            node = (node - 1) // 2
            left, right = 2 * node + 1, 2 * node + 2
            self.tree[node] = self.tree[left] + self.tree[right]
            self.minimum[node] = min(self.minimum[left], self.minimum[right])

    def find(self, value, norm=True):
        total = self.tree[0]
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Cannot sample a tree with no finite positive mass")
        mass = value * total if norm else value
        if not 0 <= mass <= total:
            raise ValueError("Sample mass is outside the tree")
        # Avoid selecting unused leaves when rounding produces the upper bound.
        mass = min(mass, total * (1.0 - 2.220446049250313e-16))
        node = 0
        while node < self.leaf_start:
            left = 2 * node + 1
            if mass < self.tree[left]:
                node = left
            else:
                mass -= self.tree[left]
                node = left + 1
        return self.tree[node], node - self.leaf_start

    def filled_size(self):
        return self.size


class Experience:
    """Proportional PER over episodes, with optional importance weights.

    Positive-alpha draws are independent (with replacement), so their sampling
    probabilities are exactly the probabilities used by the IS correction.
    Alpha zero uses uniform sampling without replacement and unit weights.
    Sampling never changes the stored priorities.
    """

    def __init__(self, memory_size, alpha=1, epsilon=1e-6):
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.tree = SumTree(memory_size)
        self.memory_size = memory_size
        self.alpha = alpha
        self.epsilon = epsilon
        self.max_priority = 1.0

    def _priority(self, priority):
        priority = float(priority)
        if not math.isfinite(priority) or priority < 0:
            raise ValueError("Priorities must be finite, non-negative scalars")
        return max(priority, self.epsilon)

    def add(self, priority=None):
        priority = self.max_priority if priority is None else self._priority(priority)
        self.tree.add(priority ** self.alpha)
        self.max_priority = max(self.max_priority, priority)

    def select(self, batch_size, beta=None):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.tree.filled_size() < batch_size:
            return None
        if beta is not None and (not math.isfinite(beta) or not 0 <= beta <= 1):
            raise ValueError("beta must be between 0 and 1")
        if self.alpha == 0:
            indices = random.sample(range(self.tree.filled_size()), batch_size)
        else:
            indices = [self.tree.find(random.random())[1] for _ in range(batch_size)]
        if beta is None:
            return indices
        # (N P(i))**-beta, normalized by the maximum over the entire buffer.
        minimum = self.tree.min_value()
        weights = [(minimum / self.tree.get_val(i)) ** beta for i in indices]
        return indices, weights

    def priority_update(self, indices, priorities):
        indices, priorities = list(indices), list(priorities)
        if len(indices) != len(priorities):
            raise ValueError("Expected one priority per sampled episode")
        updates = {}
        for index, priority in zip(indices, priorities):
            if not 0 <= index < self.tree.filled_size() or int(index) != index:
                raise ValueError("Priority index is outside the replay buffer")
            priority = self._priority(priority)
            # Repeated draws must not make the final priority depend on order.
            updates[int(index)] = max(updates.get(int(index), 0), priority)
        for index, priority in updates.items():
            self.tree.val_update(index, priority ** self.alpha)
            self.max_priority = max(self.max_priority, priority)


class PrioritizedReplayBuffer(EpisodeBatch):
    def __init__(self, scheme, groups, buffer_size, max_seq_length, alpha, preprocess=None, device="cpu", burn_in_period=None):
        super(PrioritizedReplayBuffer, self).__init__(
            scheme,
            groups,
            buffer_size,
            max_seq_length,
            preprocess=preprocess,
            device=device
        )
        self.proportional = Experience(buffer_size, alpha=alpha)
        self.burn_in_period = burn_in_period
        self.buffer_size = buffer_size  # same as self.batch_size but more explicit
        self.buffer_index = 0
        self.episodes_in_buffer = 0

    def insert_episode_batch(self, ep_batch):
        if self.buffer_index + ep_batch.batch_size <= self.buffer_size:
            self.update(
                ep_batch.data.transition_data,
                slice(self.buffer_index, self.buffer_index + ep_batch.batch_size),
                slice(0, ep_batch.max_seq_length),
                mark_filled=False
            )
            self.update(
                ep_batch.data.episode_data,
                slice(self.buffer_index, self.buffer_index + ep_batch.batch_size)
            )
            # Add exactly once, including when a batch wraps around the buffer.
            for _ in range(ep_batch.batch_size):
                self.proportional.add()
            self.buffer_index = (self.buffer_index + ep_batch.batch_size)
            self.episodes_in_buffer = max(self.episodes_in_buffer, self.buffer_index)
            self.buffer_index = self.buffer_index % self.buffer_size
            assert self.buffer_index < self.buffer_size
        else:
            buffer_left = self.buffer_size - self.buffer_index
            self.insert_episode_batch(ep_batch[0:buffer_left, :])
            self.insert_episode_batch(ep_batch[buffer_left:, :])

    def can_sample(self, batch_size):
        return self.episodes_in_buffer >= max(batch_size, self.burn_in_period or 0)

    def sample(self, batch_size, newest=False, beta=None):
        """Return (indices, batch), or (indices, batch, IS weights) with beta."""
        assert self.can_sample(batch_size)
        if newest:
            if beta is not None:
                raise ValueError("Importance weights require a proportional sample")
            ep_ids = (np.arange(self.buffer_index - batch_size, self.buffer_index) % self.buffer_size)
            return ep_ids, self[ep_ids]
        elif beta is not None:
            ep_ids, weights = self.proportional.select(batch_size, beta=beta)
            return ep_ids, self[ep_ids], np.asarray(weights, dtype=np.float32)
        else:
            ep_ids = self.proportional.select(batch_size)
            assert (ep_ids is not None)
            return ep_ids, self[ep_ids]

    def update_priority(self, indices, priorities):
        self.proportional.priority_update(indices, priorities)

    def __repr__(self):
        return "PrioritizedReplayBuffer. {}/{} episodes. Keys:{} Groups:{}".format(
            self.episodes_in_buffer,
            self.buffer_size,
            self.scheme.keys(),
            self.groups.keys()
        )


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
