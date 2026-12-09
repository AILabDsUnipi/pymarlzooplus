from __future__ import annotations

import gc
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

import numpy as np
from sklearn.neighbors import KDTree

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class NearestNeighborMemory:
    """Store episodic values with nearest-neighbor lookup and least-recently-used eviction.

    Args:
        capacity (int): Maximum number of entries retained before circular or
            least-recently-used replacement.
        z_dim (int): Width of the latent representation or projected memory key.
        env_name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
    """

    def __init__(self, capacity: int, z_dim: int, env_name: str) -> None:
        """Allocate projected-state, return, and recency arrays without constructing a search tree
        yet.

        Args:
            capacity (int): Maximum number of entries retained before circular or
                least-recently-used replacement.
            z_dim (int): Width of the latent representation or projected memory key.
            env_name (str): Identifier selecting the environment, algorithm, component, or named
                resource used by this operation.

        Returns:
            None: Initializes the instance in place.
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

    def load(self, action: Union[int, str]) -> None:
        """Restore action-indexed NumPy snapshots and rebuild the tree, reporting loading errors to
        stdout.

        Args:
            action (Union[int, str]): Action identifier incorporated into the per-action memory
                checkpoint filename.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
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

    def save(self, action: Union[int, str]) -> None:
        """Write occupied states, returns, and recency values to action-indexed NumPy snapshots.

        Args:
            action (Union[int, str]): Action identifier incorporated into the per-action memory
                checkpoint filename.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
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

    def peek(
        self, key: ndarray, value_decay: Union[float, Tensor], modify: bool
    ) -> Optional[float]:
        """Look up a matching projected state and optionally increase its stored return.

        A match must pass the allclose tolerance after the nearest-neighbor query.
        Successful lookups refresh recency even when modification is disabled.
        Return the stored value, or None when no initialized matching entry exists.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            value_decay (Union[float, Tensor]): Scalar discounted episodic return associated
                with the projected state; larger observed returns replace older values. Update
                callers may supply a single-element tensor.
            modify (bool): Whether a successful memory lookup may replace the stored return with
                a better value.

        Returns:
            Optional[float]: Stored discounted return for a matching key; None indicates an
                empty/unbuilt index or no matching state.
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

    def knn_value(self, key: ndarray, knn: int) -> Union[float, Tuple[float, float]]:
        """Average returns over up to knn neighbors and refresh their recency.

        The populated-tree path returns a scalar average. The existing empty or
        unbuilt-tree path returns the pair ``(0.0, 0.0)``.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            knn (int): Number of neighboring memory keys used to estimate the query value.

        Returns:
            Union[float, Tuple[float, float]]: Mean discounted return across the selected
                neighbors. The existing empty/unbuilt-index path returns (0.0, 0.0).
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

    def add(self, key: ndarray, value_decay: Union[float, Tensor]) -> None:
        """Insert a projected state and return, evicting the least recently used entry when
        capacity is full.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            value_decay (Union[float, Tensor]): Scalar discounted episodic return associated
                with the projected state; larger observed returns replace older values. Update
                callers may supply a single-element tensor.

        Returns:
            None: No value is returned.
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

    def update_kdtree(self) -> None:
        """Rebuild nearest-neighbor search over occupied states and periodically collect discarded
        tree objects.

        Returns:
            None: No value is returned.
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
    """Build EMC episodic memory from projected states and discounted returns.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
    """

    def __init__(self, args: SimpleNamespace, scheme: Dict[str, Dict[str, Any]]) -> None:
        """Create EMC memory and a deterministic Gaussian projection from vector states to latent
        keys.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            None: Initializes the instance in place.
        """

        self.ec_buffer = NearestNeighborMemory(
            args.emdqn_buffer_size, args.emdqn_latent_dim, "game"
        )
        self.rng = np.random.RandomState(123456)  # deterministic, erase 123456 for stochastic
        # Keep memory keys fixed throughout training: project the flattened state,
        # including pixels, rather than a CNN representation whose weights can change.
        state_dim = int(np.prod(scheme["state"]["vshape"]))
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

    def update_kdtree(self) -> None:
        """Refresh the underlying nearest-neighbor index after memory changes.

        Returns:
            None: No value is returned.
        """
        self.ec_buffer.update_kdtree()

    def peek(
        self, key: ndarray, value_decay: Union[float, Tensor], modify: bool
    ) -> Optional[float]:
        """Delegate projected-state lookup and optional return improvement to the underlying
        memory.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            value_decay (Union[float, Tensor]): Scalar discounted episodic return associated
                with the projected state; larger observed returns replace older values. Update
                callers may supply a single-element tensor.
            modify (bool): Whether a successful memory lookup may replace the stored return with
                a better value.

        Returns:
            Optional[float]: Matching episodic return from the nearest-neighbor memory, or None
                when no exact key is available.
        """
        return self.ec_buffer.peek(key, value_decay, modify)

    def update_ec(self, episode_batch: EpisodeBatch) -> None:
        r"""Accumulate discounted returns backward through the first episode in a batch.

        Each global state is projected into the fixed latent-key space. Matching
        entries retain the greater observed return; missing states are inserted.
        The index is rebuilt separately through ``update_kdtree``.

        .. math::

            G_t=r_t+\gamma G_{t+1},\qquad H(z_t)\leftarrow\max(H(z_t),G_t)

        The episode is scanned backward. z_t is the random projection of the stored global
        state. Matching keys retain the highest observed discounted return; new keys enter the
        bounded episodic memory.

        Args:
            episode_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.

        Returns:
            None: No value is returned.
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

    def hit_probability(self) -> float:
        """Compute the recorded lookup-hit ratio using learner-maintained hit and update counters.

        Returns:
            float: Compute the recorded lookup-hit ratio using learner-maintained hit and update
                counters.
        """
        return 1.0 * self.qec_found / self.args.batch_size / self.update_counter
