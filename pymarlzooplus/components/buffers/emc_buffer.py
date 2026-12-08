"""EMC episodic return memory indexed by projected global states.

The training loop adds collected experience to ``EpisodicMemoryBuffer``.
The EMC learner queries the same store for its auxiliary value objective.
This memory complements the normal replay buffer; it does not sample the
minibatches used by the learner.
"""

import gc
import os

import numpy as np
from sklearn.neighbors import KDTree


class NearestNeighborMemory:
    """Store episodic values with nearest-neighbor lookup and least-recently-used eviction."""

    def __init__(self, capacity, z_dim, env_name):
        """Allocate projected-state, return, and recency arrays without constructing a search tree
        yet.
        """
        self.env_name = env_name
        self.capacity = capacity
        self.states = np.empty((capacity, z_dim), dtype=np.float32)
        self.q_values_decay = np.zeros(capacity)
        self.lru = np.zeros(capacity)
        self.curr_capacity = 0
        self.tm = 0.0
        self.tree = None
        self.addnum = 0
        self.buildnum = 256
        self.buildnum_max = 256
        self.bufpath = "./buffer/%s" % self.env_name
        self.build_tree_times = 0
        self.build_tree = False

    def load(self, action):
        """Restore action-indexed NumPy snapshots and rebuild the tree, reporting loading errors to
        stdout.
        """
        try:
            assert os.path.exists(self.bufpath)
            lru = np.load(os.path.join(self.bufpath, "lru_%d.npy" % action))
            cap = lru.shape[0]
            self.curr_capacity = cap
            self.tm = np.max(lru) + 0.01
            self.buildnum = self.buildnum_max

            self.states[:cap] = np.load(os.path.join(self.bufpath, "states_%d.npy" % action))
            self.q_values_decay[:cap] = np.load(
                os.path.join(self.bufpath, "q_values_decay_%d.npy" % action)
            )
            self.lru[:cap] = lru
            self.tree = KDTree(self.states[: self.curr_capacity])
            print("load %d-th buffer success, cap=%d" % (action, cap))
        except:
            print("load %d-th buffer failed" % action)

    def save(self, action):
        """Write occupied states, returns, and recency values to action-indexed NumPy snapshots."""
        if not os.path.exists("buffer"):
            os.makedirs("buffer")
        if not os.path.exists(self.bufpath):
            os.makedirs(self.bufpath)
        np.save(os.path.join(self.bufpath, "states_%d" % action), self.states[: self.curr_capacity])
        np.save(
            os.path.join(self.bufpath, "q_values_decay_%d" % action),
            self.q_values_decay[: self.curr_capacity],
        )
        np.save(os.path.join(self.bufpath, "lru_%d" % action), self.lru[: self.curr_capacity])

    def peek(self, key, value_decay, modify):
        """Look up a matching projected state and optionally increase its stored return.

        A match must pass the allclose tolerance after the nearest-neighbor query.
        Successful lookups refresh recency even when modification is disabled.
        Return the stored value, or None when no initialized matching entry exists.
        """
        if modify is False:
            x = 1
        if self.curr_capacity == 0 or self.build_tree == False:
            return None

        dist, ind = self.tree.query([key], k=1)
        ind = ind[0][0]

        # if self.states[ind] == key:
        # if np.allclose(self.states[ind], key):
        if np.allclose(self.states[ind], key, atol=1e-8):
            self.lru[ind] = self.tm
            self.tm += 0.01
            if modify:
                if value_decay > self.q_values_decay[ind]:
                    self.q_values_decay[ind] = value_decay
            return self.q_values_decay[ind]
        # print self.states[ind], key

        return None

    def knn_value(self, key, knn):
        """Average returns over up to knn neighbors and refresh their recency.

        The populated-tree path returns a scalar average. The existing empty or
        unbuilt-tree path returns the pair ``(0.0, 0.0)``.
        """
        knn = min(self.curr_capacity, knn)
        if self.curr_capacity == 0 or self.build_tree is False:
            return 0.0, 0.0

        dist, ind = self.tree.query([key], k=knn)

        value_decay = 0.0
        for index in ind[0]:
            value_decay += self.q_values_decay[index]
            self.lru[index] = self.tm
            self.tm += 0.01

        q_decay = value_decay / knn

        return q_decay

    def add(self, key, value_decay):
        """Insert a projected state and return, evicting the least recently used entry when
        capacity is full.
        """
        if self.curr_capacity >= self.capacity:
            # find the LRU entry
            old_index = np.argmin(self.lru)
            self.states[old_index] = key
            self.q_values_decay[old_index] = value_decay
            self.lru[old_index] = self.tm
        else:
            self.states[self.curr_capacity] = key
            self.q_values_decay[self.curr_capacity] = value_decay
            self.lru[self.curr_capacity] = self.tm
            self.curr_capacity += 1
        self.tm += 0.01

    def update_kdtree(self):
        """Rebuild nearest-neighbor search over occupied states and periodically collect discarded
        tree objects.
        """
        if self.build_tree:
            del self.tree
        self.tree = KDTree(self.states[: self.curr_capacity])
        self.build_tree = True
        self.build_tree_times += 1
        if self.build_tree_times == 50:
            self.build_tree_times = 0
            gc.collect()


class EpisodicMemoryBuffer:
    """Build EMC episodic memory from projected states and discounted returns."""

    def __init__(self, args, scheme):
        """Create EMC memory and a deterministic Gaussian projection from vector states to latent
        keys.
        """

        assert not isinstance(scheme["state"]["vshape"], tuple), (
            "EMC does not support image obs for the time being!"
        )

        self.ec_buffer = NearestNeighborMemory(
            args.emdqn_buffer_size, args.emdqn_latent_dim, "game"
        )
        self.rng = np.random.RandomState(123456)  # deterministic, erase 123456 for stochastic
        state_dim = scheme["state"]["vshape"]
        self.random_projection = self.rng.normal(
            loc=0,
            scale=1.0 / np.sqrt(args.emdqn_latent_dim),
            size=(args.emdqn_latent_dim, state_dim),
        )
        self.q_episodic_memory_cwatch = []
        self.args = args
        self.update_counter = 0
        self.qecwatch = []
        self.qec_found = 0
        self.update_counter = 0

    def update_kdtree(self):
        """Refresh the underlying nearest-neighbor index after memory changes."""
        self.ec_buffer.update_kdtree()

    def peek(self, key, value_decay, modify):
        """Delegate projected-state lookup and optional return improvement to the underlying
        memory.
        """
        return self.ec_buffer.peek(key, value_decay, modify)

    def update_ec(self, episode_batch):
        """Accumulate discounted returns backward through the first episode in a batch.

        Each global state is projected into the fixed latent-key space. Matching
        entries retain the greater observed return; missing states are inserted.
        The index is rebuilt separately through ``update_kdtree``.
        """
        ep_state = episode_batch["state"][0, :]
        ep_action = episode_batch["actions"][0, :]
        ep_reward = episode_batch["reward"][0, :]
        rtd = 0.0
        for t in range(episode_batch.max_seq_length - 1, -1, -1):
            s = ep_state[t]
            a = ep_action[t]
            r = ep_reward[t]
            z = np.dot(self.random_projection, s.flatten().cpu())
            # Backward accumulation associates each projected state with the return
            # observed from that point onward, which EMC uses as a memory value target.
            rtd = r + self.args.gamma * rtd
            z = z.reshape(self.args.emdqn_latent_dim)
            qd = self.ec_buffer.peek(z, rtd, True)
            if qd is None:  # new action
                self.ec_buffer.add(z, rtd)

    def hit_probability(self):
        """Compute the recorded lookup-hit ratio using learner-maintained hit and update counters."""
        return 1.0 * self.qec_found / self.args.batch_size / self.update_counter
