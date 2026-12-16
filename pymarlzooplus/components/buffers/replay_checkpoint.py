from __future__ import annotations

import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, Iterator, Optional, Tuple, Union
from zipfile import ZipFile

import numpy as np
import torch as th

from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer, SumTree
from pymarlzooplus.components.buffers.regular_buffer import ReplayBuffer
from pymarlzooplus.utils.config_utils import ON_POLICY_LEARNERS

if TYPE_CHECKING:
    from types import SimpleNamespace

    from torch import Tensor

    from pymarlzooplus.components.buffers.emc_buffer import EpisodicMemoryBuffer

Buffer = Union[ReplayBuffer, PrioritizedReplayBuffer]
_FILENAME = "replay_buffer.npz"


def _storage(buffer: Buffer, memory: Optional[EpisodicMemoryBuffer]) -> Dict[str, Tensor]:
    """Expose the actual storage without expanding compact image observations.

    Args:
        buffer: Allocated replay with physical ring order and its original device.
        memory: Optional EMC memory whose CPU arrays share storage with tensor views.

    Returns:
        Storage views keyed by field type and name. The leading axis is capacity.
        Compact replay aliases state and obs, so it only needs one copy on disk.
    """
    transitions = buffer.data.transition_data
    fields = {
        f"transition.{key}": value
        for key, value in transitions.items()
        if key != "state" or value is not transitions.get("obs")
    }
    fields.update({f"episode.{key}": value for key, value in buffer.data.episode_data.items()})
    if memory is not None:
        table = memory.ec_buffer
        fields.update(
            {
                "emc.states": th.from_numpy(table.states),
                "emc.returns": th.from_numpy(table.q_values_decay),
                "emc.discount_mass": th.from_numpy(table.discount_mass),
                "emc.lru": th.from_numpy(table.lru),
            }
        )
    return fields


def _schema(buffer: Buffer, args: SimpleNamespace, fields: Dict[str, Tensor]) -> Dict[str, Any]:
    """Describe the replay layout and the settings needed to interpret it.

    Args:
        buffer: Uniform or prioritized replay as configured for this run.
        args: Algorithm, discount and environment identity.
        fields: Full storage views, including any EMC fields.

    Returns:
        JSON-compatible schema independent of the current CPU or CUDA device.
    """
    schema = {
        "version": 1,
        "algorithm": args.name,
        "env": args.env,
        "scenario": args.env_args.get("key", args.env_args.get("map_name")),
        "gamma": args.gamma,
        "capacity": buffer.buffer_size,
        "burn_in": buffer.burn_in_period,
        "groups": {name: int(count) for name, count in buffer.groups.items()},
        "fields": {key: [list(value.shape), str(value.dtype)] for key, value in fields.items()},
    }
    if isinstance(buffer, PrioritizedReplayBuffer):
        schema["alpha"] = buffer.proportional.alpha
        schema["epsilon"] = buffer.proportional.epsilon
    return schema


def _chunks(fields: Dict[str, Tensor], size: int, memory_size: int) -> Iterator[Tuple[str, Tensor]]:
    """Partition occupied storage into bounded blocks for CPU and CUDA transfer.

    Args:
        fields: Physical tensors with contiguous episode or memory records.
        size: Number of active replay slots.
        memory_size: Number of active rows in EMC's independent memory.

    Yields:
        Unique archive member name and a detached flat view of at most 32 MiB.
        The block size is part of the version one format.
    """
    for name, value in fields.items():
        rows = memory_size if name.startswith("emc.") else size
        active = value[:rows].detach().view(-1)
        block = (32 * 1024**2) // value.element_size()
        for start in range(0, active.numel(), block):
            yield f"{name}.{start}", active[start : start + block]


def save_replay_buffer(
    directory: str,
    buffer: Buffer,
    args: SimpleNamespace,
    memory: Optional[EpisodicMemoryBuffer] = None,
) -> None:
    """Atomically add replay to a model checkpoint after the learning updates.

    Args:
        directory: Existing numeric model checkpoint directory.
        buffer: Training replay, including the insertion cursor and sampler state.
        args: Algorithm and environment configuration for compatibility checks.
        memory: EMC's optional episodic memory. Its projection uses a fixed seed.

    Returns:
        None. Writes a pickle-free NPZ with only occupied slots. Streaming avoids
        allocating a second copy of the entire replay buffer on either device.
    """
    fields = _storage(buffer, memory)
    size = buffer.episodes_in_buffer
    memory_size = memory.ec_buffer.curr_capacity if memory is not None else 0
    metadata = {
        "schema": _schema(buffer, args, fields),
        "size": size,
        "cursor": buffer.buffer_index,
        "on_policy": args.learner in ON_POLICY_LEARNERS,
        "memory_size": memory_size,
    }
    if memory is not None:
        metadata["memory"] = [
            memory.ec_buffer.tm,
            memory.qec_found,
            memory.lookup_count,
            memory.update_counter,
        ]
    if isinstance(buffer, PrioritizedReplayBuffer):
        sampler = buffer.proportional
        metadata["maximum"] = sampler.max_priority
        metadata["rng"] = random.getstate()
    else:
        algorithm, keys, position, cached, gaussian = np.random.get_state()
        metadata["rng"] = [algorithm, keys.tolist(), position, cached, gaussian]

    destination = Path(directory) / _FILENAME
    with TemporaryDirectory(dir=directory) as staging:
        path = Path(staging) / _FILENAME
        with ZipFile(path, "w") as archive:
            with archive.open("metadata.npy", "w") as stream:
                np.save(stream, json.dumps(metadata, allow_nan=False), allow_pickle=False)
            if isinstance(buffer, PrioritizedReplayBuffer):
                # Store powered leaf weights verbatim. Raising to alpha again would
                # change both sampling probabilities and importance weights.
                tree = buffer.proportional.tree
                leaves = tree.tree[tree.leaf_start : tree.leaf_start + size]
                with archive.open("priorities.npy", "w") as stream:
                    np.save(stream, np.asarray(leaves, dtype=np.float64), allow_pickle=False)
            for name, chunk in _chunks(fields, size, memory_size):
                with archive.open(name + ".npy", "w") as stream:
                    np.save(stream, chunk.cpu().numpy(), allow_pickle=False)
        path.replace(destination)


def load_replay_buffer(
    directory: str,
    buffer: Buffer,
    args: SimpleNamespace,
    memory: Optional[EpisodicMemoryBuffer] = None,
) -> bool:
    """Restore a training checkpoint into fresh replay before the first collection.

    Args:
        directory: Selected numeric model checkpoint directory.
        buffer: Empty training buffer already allocated on the desired device.
        args: Current algorithm and environment configuration.
        memory: Optional empty EMC memory. Rebuild its index from the saved points.

    Returns:
        False for legacy model-only checkpoints or unverified on-policy episodes
        left by older versions. A successful restore returns True
        and restores the global RNG used by the sampler (Python for prioritized
        replay and NumPy for uniform replay). This is not a simulator snapshot.

    Raises:
        ValueError: Incompatible configuration, invalid cursor or malformed storage.
            If loading fails the caller must discard the partially filled buffer.
    """
    path = Path(directory) / _FILENAME
    if not path.is_file():
        return False

    fields = _storage(buffer, memory)
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["schema"] != _schema(buffer, args, fields):
            raise ValueError(f"Incompatible replay buffer configuration or tensor layout: {path}")
        size, cursor = metadata["size"], metadata["cursor"]
        capacity = buffer.buffer_size
        if not (0 <= size <= capacity and 0 <= cursor < capacity):
            raise ValueError("Invalid replay size or insertion cursor")
        if size < capacity and cursor != size:
            raise ValueError("Invalid cursor for partially filled replay")
        # Before the rollout fix only PPO invalidated replay after each update.
        # Old files for the other on-policy learners can contain several policies.
        if (
            size
            and args.learner in ON_POLICY_LEARNERS
            and args.learner != "ppo_learner"
            and not metadata.get("on_policy", False)
        ):
            return False
        memory_size = metadata["memory_size"]
        if not 0 <= memory_size <= (memory.ec_buffer.capacity if memory is not None else 0):
            raise ValueError("Invalid EMC memory size")

        if isinstance(buffer, PrioritizedReplayBuffer):
            leaves = archive["priorities"]
            maximum = metadata["maximum"]
            if (
                leaves.shape != (size,)
                or not np.isfinite(leaves).all()
                or (leaves <= 0).any()
                or not math.isfinite(maximum)
                or maximum <= 0
            ):
                raise ValueError("Invalid replay priorities")
            tree = SumTree(capacity)
            for weight in leaves:
                tree.add(float(weight))
            tree.cursor = cursor
            buffer.proportional.tree = tree
            buffer.proportional.max_priority = maximum

        for name, target in _chunks(fields, size, memory_size):
            value = th.from_numpy(archive[name])
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Incompatible replay data for {name}")
            target.copy_(value)

    if memory is not None:
        memory.ec_buffer.curr_capacity = memory_size
        (memory.ec_buffer.tm, memory.qec_found, memory.lookup_count, memory.update_counter) = (
            metadata["memory"]
        )
        memory.update_kdtree()
    buffer.buffer_index = cursor
    buffer.episodes_in_buffer = size
    rng = metadata["rng"]
    if isinstance(buffer, PrioritizedReplayBuffer):
        random.setstate((rng[0], tuple(rng[1]), rng[2]))
    else:
        np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:]))
    return True
