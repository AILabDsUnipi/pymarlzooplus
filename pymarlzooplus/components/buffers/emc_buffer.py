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

    Newly inserted keys also have a write-only index until the next tree rebuild,
    so repeated observations improve one entry rather than inserting duplicates.
    Learner reads still use the separately refreshed nearest-neighbor tree.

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
        self.env_name: str = env_name
        self.capacity: int = capacity
        self.states: ndarray = np.empty((capacity, z_dim), dtype=np.float32)
        self.q_values_decay: ndarray = np.zeros(capacity)
        # Keep the effective reward count of the trajectory that won each raw maximum.
        self.discount_mass: ndarray = np.zeros(capacity)
        self.lru: ndarray = np.zeros(capacity)
        self.curr_capacity: int = 0
        self.tm: float = 0.0
        self.tree: Optional[KDTree] = None
        self.addnum: int = 0
        self.buildnum: int = 256
        self.buildnum_max: int = 256
        self.bufpath: str = "./buffer/%s" % self.env_name
        self.build_tree_times: int = 0
        self.build_tree: bool = False
        self._pending_indices: Dict[bytes, int] = {}

    def load(self, action: Union[int, str]) -> None:
        """Restore array-only NumPy snapshots and replace both lookup indices.

        The derived pending-write index is not part of the checkpoint format.
        The discounted reward counts must belong to this same snapshot.

        Args:
            action (Union[int, str]): Action identifier incorporated into the per-action memory
                checkpoint filename.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        lru = np.load(os.path.join(self.bufpath, "lru_%d.npy" % action))
        cap = len(lru)
        self.states[:cap] = np.load(os.path.join(self.bufpath, "states_%d.npy" % action))
        self.q_values_decay[:cap] = np.load(
            os.path.join(self.bufpath, "q_values_decay_%d.npy" % action)
        )
        self.discount_mass[:cap] = np.load(
            os.path.join(self.bufpath, "discount_mass_%d.npy" % action)
        )
        self.lru[:cap] = lru
        self.curr_capacity = cap
        self.tm = float(np.max(lru)) + 0.01 if cap else 0.0
        self._pending_indices.clear()
        self.build_tree = False
        self.tree = None
        self.update_kdtree()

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
        np.save(
            os.path.join(self.bufpath, "discount_mass_%d" % action),
            self.discount_mass[: self.curr_capacity],
        )
        np.save(os.path.join(self.bufpath, "lru_%d" % action), self.lru[: self.curr_capacity])

    def peek(
        self,
        key: ndarray,
        value_decay: Optional[Union[float, Tensor]],
        modify: bool,
        discount_mass: float = 1.0,
        reward_mean: float = 0.0,
        reward_std: float = 1.0,
    ) -> Optional[float]:
        """Look up a matching projected state and optionally increase its stored return.

        Writes first check exact pending keys at the stored float32 precision.
        Other matches must pass allclose after the nearest-neighbor query.
        Successful lookups refresh recency even when modification is disabled.
        Read-only lookups continue to use only the separately refreshed tree.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            value_decay (Optional[Union[float, Tensor]]): Scalar discounted episodic return;
                larger observed returns replace older values. Update callers may supply a
                single-element tensor. Read-only callers may pass None.
            modify (bool): Whether a successful memory lookup may replace the stored return with
                a better value.
            discount_mass: Sum of discount powers for the candidate trajectory.
            reward_mean: Current per-step centering offset, applied only on read.
            reward_std: Current positive per-step divisor, applied only on read.

        Returns:
            Optional[float]: Stored discounted return for a matching key; None indicates an
                empty/unbuilt index or no matching state.

        Raises:
            ValueError: A modifying lookup does not supply a return value.
        """
        if modify and value_decay is None:
            raise ValueError("A modifying memory lookup requires a return value")
        if self.curr_capacity == 0:
            return None

        index = None
        if modify:
            index = self._pending_indices.get(np.asarray(key, dtype=np.float32).tobytes())
        if index is None:
            if not self.build_tree:
                return None
            _, indices = self.tree.query([key], k=1)
            index = int(indices[0, 0])
            if not np.allclose(self.states[index], key, atol=1e-8):
                return None

        self.lru[index] = self.tm
        self.tm += 0.01
        if modify and value_decay > self.q_values_decay[index]:
            self.q_values_decay[index] = value_decay
            self.discount_mass[index] = discount_mass
        # A change in the running mean shifts every discounted reward in the suffix.
        centered = self.q_values_decay[index] - reward_mean * self.discount_mass[index]
        return float(centered / reward_std)

    def knn_value(self, key: ndarray, knn: int) -> Union[float, Tuple[float, float]]:
        """Average returns over up to knn neighbors and refresh their recency.

        Rebuild after insertion or eviction so the neighbor set reflects live slots.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            knn (int): Number of neighboring memory keys used to estimate the query value.

        Returns:
            Union[float, Tuple[float, float]]: Mean discounted return across the selected
                neighbors. Empty memory returns (0.0, 0.0).

        Raises:
            ValueError: The requested neighborhood size is not positive.
        """
        if knn <= 0:
            raise ValueError("knn must be positive")
        if self._pending_indices:
            self.update_kdtree()
        knn = min(self.curr_capacity, knn)
        if self.curr_capacity == 0:
            return 0.0, 0.0

        dist, ind = self.tree.query([key], k=knn)

        value_decay = 0.0
        for index in ind[0]:
            value_decay += self.q_values_decay[index]
            self.lru[index] = self.tm
            self.tm += 0.01

        q_decay = value_decay / knn

        return q_decay

    def add(
        self,
        key: ndarray,
        value_decay: Union[float, Tensor],
        discount_mass: float = 1.0,
    ) -> None:
        """Insert a missing key and return, evicting the least recently used entry if full.

        Call ``peek(..., modify=True)`` first to improve an existing entry. This
        method updates the pending-write index without rebuilding the learner's tree.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            value_decay (Union[float, Tensor]): Scalar discounted episodic return associated
                with the projected state; larger observed returns replace older values. Update
                callers may supply a single-element tensor.
            discount_mass: Discounted count of rewards represented by this return.

        Returns:
            None: No value is returned.
        """
        if self.curr_capacity >= self.capacity:
            index = int(np.argmin(self.lru))
            old_key = self.states[index].tobytes()
            if self._pending_indices.get(old_key) == index:
                del self._pending_indices[old_key]
        else:
            index = self.curr_capacity
            self.curr_capacity += 1
        self.states[index] = key
        self.q_values_decay[index] = value_decay
        self.discount_mass[index] = discount_mass
        self.lru[index] = self.tm
        self._pending_indices[self.states[index].tobytes()] = index
        self.tm += 0.01

    def update_kdtree(self) -> None:
        """Publish occupied states to learner lookups and clear the pending-write index.

        Empty memories need no tree. Nonempty rebuilds periodically collect discarded
        tree objects; callers retain ownership of the existing refresh schedule.

        Returns:
            None: No value is returned.
        """
        if self.curr_capacity == 0:
            return
        if self.build_tree:
            del self.tree
        self.tree = KDTree(self.states[: self.curr_capacity])
        self.build_tree = True
        self._pending_indices.clear()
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
        self.state_shape = scheme["state"]["vshape"]
        state_dim = int(np.prod(self.state_shape))
        self.random_projection = self.rng.normal(
            loc=0,
            scale=1.0 / np.sqrt(args.emdqn_latent_dim),
            size=(args.emdqn_latent_dim, state_dim),
        )
        self.args = args
        self.qec_found: int = 0
        self.lookup_count: int = 0
        self.update_counter: int = 0

    def update_kdtree(self) -> None:
        """Refresh the underlying nearest-neighbor index after memory changes.

        Returns:
            None: No value is returned.
        """
        self.ec_buffer.update_kdtree()

    def peek(
        self, key: ndarray, value_decay: Optional[Union[float, Tensor]], modify: bool
    ) -> Optional[float]:
        """Delegate projected-state lookup and optional return improvement to the underlying
        memory.

        Args:
            key (ndarray): Projected global-state vector used for exact or nearest-neighbor
                memory lookup.
            value_decay (Optional[Union[float, Tensor]]): Scalar discounted episodic return;
                larger observed returns replace older values. Update callers may supply a
                single-element tensor. Read-only callers may pass None.
            modify (bool): Whether a successful memory lookup may replace the stored return with
                a better value.

        Returns:
            Optional[float]: Matching episodic return from the nearest-neighbor memory, or None
                when no exact key is available.

        Raises:
            ValueError: A modifying lookup does not supply a return value.
        """
        return self.ec_buffer.peek(key, value_decay, modify)

    def lookup_successors(
        self,
        states: Tensor,
        mask: Tensor,
        reward_mean: float,
        reward_std: float,
    ) -> Tuple[ndarray, ndarray]:
        """Look up a batch of successor states in the CPU episodic memory.

        Args:
            states: Next states with shape (batch, time, *state_shape) on any device.
            mask: Valid transitions with shape (batch, time, 1), including terminal steps.
            reward_mean: Center used by the learner's current reward normalization.
            reward_std: Scale used by the same normalization.

        Returns:
            CPU arrays of returns and boolean hits, each shaped (batch, time, 1).
            Padding never touches the index. Hits update recency in episode/time order.
        """
        # Cross the device boundary once per input, before iterating over CPU keys.
        valid = mask[..., 0].detach().cpu().numpy()
        successors = states.detach().cpu().numpy()
        values = np.zeros(mask.shape, dtype=np.float64)
        hits = np.zeros(mask.shape, dtype=bool)
        for row, step in zip(*np.nonzero(valid)):
            # Use the same projection and precision as insertion, including for images.
            key = self._project(successors[row, step])
            value = self.ec_buffer.peek(
                key, None, modify=False, reward_mean=reward_mean, reward_std=reward_std
            )
            self.lookup_count += 1
            if value is not None:
                values[row, step, 0] = value
                hits[row, step, 0] = True
                self.qec_found += 1
        return values, hits

    def update_ec(self, episode_batch: EpisodeBatch) -> None:
        r"""Accumulate observed discounted returns independently for every collected episode.

        Each global state is projected into the fixed latent-key space. Matching
        entries retain the greater observed return; missing states are inserted.
        The index is rebuilt separately through ``update_kdtree``.

        .. math::

            G_t=r_t+\gamma G_{t+1},\qquad H(z_t)\leftarrow\max(H(z_t),G_t)

        A transition requires both its current and successor observations to be
        filled. Each row ends at its first true termination or its last collected
        transition. Padding and final observation-only reward slots are never read.
        A true terminal successor has return zero. At a time limit, earlier states
        retain their observed reward-to-cutoff sums, but the final state's unknown
        future is not inserted as zero. No learned bootstrap is added to this
        observed-return cache; the learner retains its separate Bellman target.

        Args:
            episode_batch (EpisodeBatch): States shaped (B, T, *state_shape) and scalar
                rewards, filled flags, and true-termination flags shaped (B, T, 1).
                Final observations are filled; time limits leave termination false.
                CPU and CUDA tensors are detached before CPU memory bookkeeping.

        Returns:
            None: Mutates the bounded memory without rebuilding its read index or
                retaining tensor gradients. Empty rows contribute no entries.
        """
        states = episode_batch["state"].detach().cpu().numpy()
        rewards = episode_batch["reward"].detach().cpu().numpy()[..., 0]
        filled = episode_batch["filled"].detach().cpu().numpy()[..., 0].astype(bool)
        terminated = episode_batch["terminated"].detach().cpu().numpy()[..., 0].astype(bool)
        valid_transitions = filled[:, :-1] & filled[:, 1:]
        for row in range(episode_batch.batch_size):
            steps = np.flatnonzero(valid_transitions[row])
            if steps.size == 0:
                continue
            terminal_steps = steps[terminated[row, steps]]
            if terminal_steps.size:
                steps = steps[steps <= terminal_steps[0]]

            last_step = int(steps[-1])
            observed_return = 0.0
            discount_mass = 0.0
            if terminated[row, last_step]:
                self._store_return(states[row, last_step + 1], 0.0, 0.0)
            for step in reversed(steps):
                observed_return = float(rewards[row, step]) + self.args.gamma * observed_return
                discount_mass = 1.0 + self.args.gamma * discount_mass
                self._store_return(states[row, step], observed_return, discount_mass)

    def _project(self, state: ndarray) -> ndarray:
        """Restore one image state before applying the fixed episodic projection.

        Args:
            state: One CPU observation stack or vector, without batch or time axes.

        Returns:
            The same projected key as the original full-resolution float32 state.
        """
        if state.ndim == 4 and state.shape != self.state_shape:
            height, width = self.state_shape[-2:]
            dh, dw = height - state.shape[-2], width - state.shape[-1]
            state = np.pad(
                state,
                ((0, 0), (0, 0), (dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2)),
            )
        return np.dot(self.random_projection, state.astype(np.float32, copy=False).reshape(-1))

    def _store_return(self, state: ndarray, observed_return: float, discount_mass: float) -> None:
        """Project a detached state and retain the best return observed for its key.

        Args:
            state (ndarray): One CPU vector or raw-image state, flattened before the
                fixed Gaussian projection. No learned representation is involved.
            observed_return (float): Discounted sum of actual collected rewards.
            discount_mass: Discounted count of the rewards in this suffix.

        Returns:
            None: Improves a matching entry or inserts a new one with LRU eviction.
        """
        key = self._project(state)
        if self.ec_buffer.peek(key, observed_return, True, discount_mass) is None:
            self.ec_buffer.add(key, observed_return, discount_mass)

    def hit_probability(self) -> float:
        """Compute the empirical hit rate over valid successor queries.

        Returns:
            float: Fraction of queries with matches, or zero before the first lookup.
        """
        return self.qec_found / self.lookup_count if self.lookup_count else 0.0
