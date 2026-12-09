from __future__ import annotations

import math
import random
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import numpy as np
import torch as th

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device

    from pymarlzooplus.components.data_processing.transforms import Transform


class SumTree:
    """Sum and minimum priority trees with O(log capacity) updates and draws.

    Args:
        max_size (int): Maximum number of entries retained before circular or
            least-recently-used replacement.
    """

    def __init__(self, max_size: int) -> None:
        """Allocate a complete binary sum/minimum tree and an episode-capacity insertion cursor.

        Args:
            max_size (int): Maximum number of entries retained before circular or
                least-recently-used replacement.

        Returns:
            None: Initializes the instance in place.
        """
        if max_size < 1:
            raise ValueError("Replay capacity must be positive")
        self.max_size = max_size
        self.tree_level = (max_size - 1).bit_length() + 1
        self.tree_size = 2**self.tree_level - 1
        self.leaf_start = 2 ** (self.tree_level - 1) - 1
        self.tree = [0.0] * self.tree_size
        self.minimum = [math.inf] * self.tree_size
        self.size = 0
        self.cursor = 0

    def add(self, value: float) -> None:
        """Write sampling mass at the circular insertion cursor and advance the occupied count.

        Args:
            value (float): Leaf sampling mass, or cumulative mass for find; masses must be
                finite and nonnegative.

        Returns:
            None: No value is returned.
        """
        index = self.cursor
        self.cursor = (self.cursor + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        self.val_update(index, value)

    def get_val(self, index: int) -> float:
        """Return the sampling mass stored at an episode index.

        Args:
            index (int): Zero-based episode slot index or indices in the circular replay
                storage.

        Returns:
            float: Sampling mass at the specified occupied leaf.
        """
        return self.tree[self.leaf_start + index]

    def min_value(self) -> float:
        """Return the smallest positive leaf mass, or infinity if none is present.

        Returns:
            float: Smallest positive leaf mass, or positive infinity when no positive mass is
                stored.
        """
        return self.minimum[0]

    def val_update(self, index: int, value: float) -> None:
        """Replace one validated leaf mass and propagate sums and positive minima toward the root.

        Args:
            index (int): Zero-based episode slot index or indices in the circular replay
                storage.
            value (float): Leaf sampling mass, or cumulative mass for find; masses must be
                finite and nonnegative.

        Returns:
            None: No value is returned.
        """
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

    def find(self, value: float, norm: bool = True) -> Tuple[float, int]:
        """Locate the leaf containing a cumulative sampling mass.

        With ``norm=True``, value is interpreted as a fraction of total tree mass.
        Returns ``(leaf_mass, episode_index)``. The upper endpoint is adjusted to
        avoid selecting an unused leaf through floating-point rounding.

        Args:
            value (float): Leaf sampling mass, or cumulative mass for find; masses must be
                finite and nonnegative.
            norm (bool): Whether value is a fraction of total tree mass rather than an absolute
                cumulative mass. Defaults to ``True``.

        Returns:
            Tuple[float, int]: Selected leaf mass and zero-based episode index, in that order.
        """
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

    def filled_size(self) -> int:
        """Return the number of occupied episode slots.

        Returns:
            int: Number of occupied episode slots, bounded by the configured capacity.
        """
        return self.size


class Experience:
    """Proportional PER over episodes, with optional importance weights.

    Positive-alpha draws are independent (with replacement), so their sampling
    probabilities are exactly the probabilities used by the IS correction.
    Alpha zero uses uniform sampling without replacement and unit weights.
    Sampling never changes the stored priorities.

    Args:
        memory_size (int): Maximum number of entries retained before circular or
            least-recently-used replacement.
        alpha (float): Priority exponent controlling how strongly replay favors
            high-priority entries; zero gives uniform sampling. Defaults to ``1``.
        epsilon (float): Strictly positive floor applied to raw priorities before raising
            them to alpha. Defaults to ``1e-06``.
    """

    def __init__(self, memory_size: int, alpha: float = 1, epsilon: float = 1e-6) -> None:
        """Validate priority-transform settings and create the episode sampling tree.

        Args:
            memory_size (int): Maximum number of entries retained before circular or
                least-recently-used replacement.
            alpha (float): Priority exponent controlling how strongly replay favors
                high-priority entries; zero gives uniform sampling. Defaults to ``1``.
            epsilon (float): Strictly positive floor applied to raw priorities before raising
                them to alpha. Defaults to ``1e-06``.

        Returns:
            None: Initializes the instance in place.
        """
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.tree = SumTree(memory_size)
        self.memory_size = memory_size
        self.alpha = alpha
        self.epsilon = epsilon
        self.max_priority = 1.0

    def _priority(self, priority: float) -> float:
        """Validate a raw nonnegative priority and floor it at the configured positive epsilon.

        Args:
            priority (float): Nonnegative priority or stored discounted return associated with
                the selected memory entry.

        Returns:
            float: Validate a raw nonnegative priority and floor it at the configured positive
                epsilon.
        """
        priority = float(priority)
        if not math.isfinite(priority) or priority < 0:
            raise ValueError("Priorities must be finite, non-negative scalars")
        return max(priority, self.epsilon)

    def add(self, priority: Optional[float] = None) -> None:
        """Insert an episode using its supplied priority or the largest raw priority seen so far.

        Args:
            priority (Optional[float]): Nonnegative priority or stored discounted return
                associated with the selected memory entry. Defaults to ``None``.

        Returns:
            None: No value is returned.
        """
        priority = self.max_priority if priority is None else self._priority(priority)
        self.tree.add(priority**self.alpha)
        self.max_priority = max(self.max_priority, priority)

    def select(
        self, batch_size: int, beta: Optional[float] = None
    ) -> Optional[Union[List[int], Tuple[List[int], List[float]]]]:
        r"""Draw episode indices and optionally their normalized importance weights.

        Positive alpha samples independently with replacement. Alpha zero samples
        uniformly without replacement. Supplying beta returns ``(indices, weights)``;
        otherwise only indices are returned. Insufficient occupancy returns None.

        .. math::

            P(i)=\frac{\max(p_i,\varepsilon)^\alpha}{\sum_j\max(p_j,\varepsilon)^\alpha},\qquad w_i=\left(\frac{\min_j P(j)}{P(i)}\right)^\beta

        Here p_i is a raw episode priority. Weights equal inverse-probability weights normalized
        by the largest weight over the entire occupied buffer. Positive alpha draws with
        replacement; alpha zero samples without replacement and gives unit weights.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.
            beta (Optional[float]): Importance-sampling correction exponent: zero disables
                correction and one gives full inverse-probability correction. Defaults to
                ``None``.

        Returns:
            Optional[Union[List[int], Tuple[List[int], List[float]]]]: Episode indices, or
                (indices, normalized importance weights) when beta is supplied. Insufficient
                occupancy returns None.
        """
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

    def priority_update(self, indices: Sequence[int], priorities: Sequence[float]) -> None:
        """Update sampled priorities, combining repeated episode indices by their maximum supplied
        priority.

        Args:
            indices (Sequence[int]): Zero-based episode slot index or indices in the circular
                replay storage.
            priorities (Sequence[float]): Nonnegative unweighted sampling priorities
                corresponding one-to-one with indices.

        Returns:
            None: No value is returned.
        """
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
            self.tree.val_update(index, priority**self.alpha)
            self.max_priority = max(self.max_priority, priority)


class PrioritizedReplayBuffer(EpisodeBatch):
    """Pair circular EpisodeBatch storage with proportional episode sampling and priority updates.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents.
        buffer_size (int): Maximum number of entries retained before circular or
            least-recently-used replacement.
        max_seq_length (int): Number of stored time positions. Complete episode batches
            include one additional bootstrap observation.
        alpha (float): Priority exponent controlling how strongly replay favors
            high-priority entries; zero gives uniform sampling.
        preprocess (Optional[Dict[str, Tuple[str, Sequence[Transform]]]]): Mapping from
            source fields to a derived field name and the transforms applied when the source
            is written. Defaults to ``None``.
        device (Union[str, device]): Device on which tensors or model parameters are stored,
            for example cpu or cuda:0. Defaults to ``'cpu'``.
        burn_in_period (Optional[int]): Minimum number of stored episodes required before
            sampling is allowed. Defaults to ``None``.
    """

    def __init__(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        buffer_size: int,
        max_seq_length: int,
        alpha: float,
        preprocess: Optional[Dict[str, Tuple[str, Sequence[Transform]]]] = None,
        device: Union[str, device] = "cpu",
        burn_in_period: Optional[int] = None,
    ) -> None:
        """Allocate replay tensors, the priority sampler, and the optional episode burn-in
        threshold.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            buffer_size (int): Maximum number of entries retained before circular or
                least-recently-used replacement.
            max_seq_length (int): Number of stored time positions. Complete episode batches
                include one additional bootstrap observation.
            alpha (float): Priority exponent controlling how strongly replay favors
                high-priority entries; zero gives uniform sampling.
            preprocess (Optional[Dict[str, Tuple[str, Sequence[Transform]]]]): Mapping from
                source fields to a derived field name and the transforms applied when the source
                is written. Defaults to ``None``.
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0. Defaults to ``'cpu'``.
            burn_in_period (Optional[int]): Minimum number of stored episodes required before
                sampling is allowed. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.
        """
        super(PrioritizedReplayBuffer, self).__init__(
            scheme, groups, buffer_size, max_seq_length, preprocess=preprocess, device=device
        )
        self.proportional = Experience(buffer_size, alpha=alpha)
        self.burn_in_period = burn_in_period
        self.buffer_size = buffer_size  # same as self.batch_size but more explicit
        self.buffer_index = 0
        self.episodes_in_buffer = 0

    def insert_episode_batch(self, ep_batch: EpisodeBatch) -> None:
        """Copy episodes into replay and insert one corresponding priority per episode, including
        wrapped writes.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.

        Returns:
            None: No value is returned.
        """
        if self.buffer_index + ep_batch.batch_size <= self.buffer_size:
            self.update(
                ep_batch.data.transition_data,
                slice(self.buffer_index, self.buffer_index + ep_batch.batch_size),
                slice(0, ep_batch.max_seq_length),
                mark_filled=False,
            )
            self.update(
                ep_batch.data.episode_data,
                slice(self.buffer_index, self.buffer_index + ep_batch.batch_size),
            )
            # Add exactly once, including when a batch wraps around the buffer.
            for _ in range(ep_batch.batch_size):
                # Priority insertion order must match EpisodeBatch slot order so sampled
                # indices address the same episodes in the sampler and tensor store.
                self.proportional.add()
            self.buffer_index = self.buffer_index + ep_batch.batch_size
            self.episodes_in_buffer = max(self.episodes_in_buffer, self.buffer_index)
            self.buffer_index = self.buffer_index % self.buffer_size
            assert self.buffer_index < self.buffer_size
        else:
            buffer_left = self.buffer_size - self.buffer_index
            self.insert_episode_batch(ep_batch[0:buffer_left, :])
            self.insert_episode_batch(ep_batch[buffer_left:, :])

    def can_sample(self, batch_size: int) -> bool:
        """Return whether occupied episodes satisfy the requested size and optional burn-in
        threshold.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            bool: whether occupied episodes satisfy the requested size and optional burn-in
                threshold.
        """
        return self.episodes_in_buffer >= max(batch_size, self.burn_in_period or 0)

    def sample(
        self, batch_size: int, newest: bool = False, beta: Optional[float] = None
    ) -> Union[
        Tuple[Union[List[int], ndarray], EpisodeBatch], Tuple[List[int], EpisodeBatch, ndarray]
    ]:
        """Return sampled episode indices and their batch, optionally with importance weights.

        With beta, return ``(indices, batch, weights)`` where weights is a float32
        array of length batch_size. Without beta, return ``(indices, batch)``.
        The newest-episode path bypasses proportional sampling and rejects beta.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.
            newest (bool): Whether to select the most recently inserted episodes instead of
                random sampling. Defaults to ``False``.
            beta (Optional[float]): Importance-sampling correction exponent: zero disables
                correction and one gives full inverse-probability correction. Defaults to
                ``None``.

        Returns:
            Union[Tuple[Union[List[int], ndarray], EpisodeBatch], Tuple[List[int], EpisodeBatch, ndarray]]: Sampled
                indices and the selected episode batch; when beta is provided, a third float32
                vector holds one importance weight per sampled episode.
        """
        assert self.can_sample(batch_size)
        if newest:
            if beta is not None:
                raise ValueError("Importance weights require a proportional sample")
            ep_ids = (
                np.arange(self.buffer_index - batch_size, self.buffer_index) % self.buffer_size
            )
            return ep_ids, self[ep_ids]
        elif beta is not None:
            ep_ids, weights = self.proportional.select(batch_size, beta=beta)
            return ep_ids, self[ep_ids], np.asarray(weights, dtype=np.float32)
        else:
            ep_ids = self.proportional.select(batch_size)
            assert ep_ids is not None
            return ep_ids, self[ep_ids]

    def update_priority(self, indices: Sequence[int], priorities: Sequence[float]) -> None:
        """Forward one raw priority per sampled index to the proportional sampler.

        Args:
            indices (Sequence[int]): Zero-based episode slot index or indices in the circular
                replay storage.
            priorities (Sequence[float]): Nonnegative unweighted sampling priorities
                corresponding one-to-one with indices.

        Returns:
            None: No value is returned.
        """
        self.proportional.priority_update(indices, priorities)

    def __repr__(self) -> str:
        """Describe prioritized replay occupancy, capacity, and available data fields.

        Returns:
            str: Describe prioritized replay occupancy, capacity, and available data fields.
        """
        return "PrioritizedReplayBuffer. {}/{} episodes. Keys:{} Groups:{}".format(
            self.episodes_in_buffer, self.buffer_size, self.scheme.keys(), self.groups.keys()
        )


def validate_replay_config(args: SimpleNamespace, learner_class: Type[Any]) -> None:
    """Reject PER for unsupported learners or invalid alpha/beta settings before environment
    construction.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        learner_class (Type[Any]): Learner constructor whose supports_per capability is
            checked against the replay configuration.

    Returns:
        None: No value is returned.
    """
    if not args.prioritized_buffer:
        return
    if not learner_class.supports_per:
        raise ValueError(
            "{} does not support prioritized replay. On-policy algorithms must use "
            "prioritized_buffer=False.".format(args.learner)
        )
    for name, value in (
        ("prioritized_buffer_alpha", args.prioritized_buffer_alpha),
        ("prioritized_buffer_beta", args.prioritized_buffer_beta),
        ("prioritized_buffer_beta_finish", args.prioritized_buffer_beta_finish),
    ):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("{} must be between 0 and 1".format(name))
    if args.prioritized_buffer_beta_finish < args.prioritized_buffer_beta:
        raise ValueError(
            "prioritized_buffer_beta_finish must be at least prioritized_buffer_beta"
        )


def replay_beta(args: SimpleNamespace, t_env: int) -> float:
    """Linearly anneal beta from its initial to final value over t_max environment steps, clamping
    the progress fraction.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        t_env (int): Total environment interactions collected so far; used for schedules and
            logging rather than gradient-update counts.

    Returns:
        float: Importance exponent interpolated between its initial and final values using
            clamped environment-step progress.
    """
    fraction = min(max(t_env / max(args.t_max, 1), 0.0), 1.0)
    return args.prioritized_buffer_beta + fraction * (
        args.prioritized_buffer_beta_finish - args.prioritized_buffer_beta
    )


def weight_episodes(
    values: Tensor, per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None
) -> Tensor:
    """Broadcast detached episode importance weights over a batch-first loss tensor.

    Weights must be a finite nonnegative vector with one element per episode.
    All trailing time, agent, or feature axes share that episode's weight.
    When weights are absent, values is returned unchanged.

    Args:
        values (Tensor): Batch-first per-transition loss values to scale by the sampled
            episode weights.
        per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
            importance-sampling weight per sampled episode. Weights scale losses, while
            returned priorities remain unweighted. Defaults to ``None``.

    Returns:
        Tensor: Broadcast detached episode importance weights over a batch-first loss
            tensor.
    """
    if per_weights is None:
        return values
    # Importance correction scales losses only. It must not be included in
    # the raw TD-error priorities that determine subsequent sampling.
    weights = th.as_tensor(per_weights, dtype=values.dtype, device=values.device).detach()
    if weights.shape != (values.shape[0],):
        raise ValueError("PER requires one importance weight per episode")
    if not th.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("PER importance weights must be finite and non-negative")
    return values * weights.reshape((-1,) + (1,) * (values.ndim - 1))


def episode_priorities(td_error: Tensor, mask: Tensor) -> ndarray:
    r"""Return one unweighted mean absolute TD error per episode as a NumPy array.

    The validity mask broadcasts to the error shape. Reduction spans all axes
    except the episode axis, and empty masks use a denominator of at least one.
    TD errors are detached so priority updates do not extend the gradient graph.

    .. math::

        p_b=\frac{\sum_{t,a,\ldots}m_{b,t,a,\ldots}|\delta_{b,t,a,\ldots}|}{\max(1,\sum_{t,a,\ldots}m_{b,t,a,\ldots})}

    The episode index b is retained; every remaining axis is reduced. The mask is broadcast
    to the TD-error shape and importance weights are deliberately excluded from this
    statistic.

    Args:
        td_error (Tensor): Action-value estimates or temporal-difference errors aligned with
            episode, timestep, and agent dimensions.
        mask (Tensor): Validity or recurrent-boundary indicators. Zero entries suppress
            padded transitions or reset the corresponding hidden state.

    Returns:
        ndarray: one unweighted mean absolute TD error per episode as a NumPy array.
    """
    mask = mask.expand_as(td_error)
    dimensions = tuple(range(1, td_error.ndim))
    priorities = (td_error.detach().abs() * mask).sum(dim=dimensions)
    priorities /= mask.sum(dim=dimensions).clamp_min(1)
    return priorities.cpu().numpy()
