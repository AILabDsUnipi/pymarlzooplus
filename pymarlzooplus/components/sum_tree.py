import math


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
