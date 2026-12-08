import math
import random

from pymarlzooplus.components.sum_tree import SumTree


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
