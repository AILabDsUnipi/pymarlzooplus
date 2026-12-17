from __future__ import annotations

import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, Iterator, Optional, Tuple, Union
from zipfile import ZIP_DEFLATED, ZipFile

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
        if key != "state" or not buffer._shared()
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
    # External stores have zero-row templates. Checkpoint compatibility depends
    # on the logical capacity, never the active storage backend or codec.
    for field in buffer.stored_fields:
        schema["fields"]["transition." + field][0][0] = buffer.buffer_size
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


def _restore_rows(
    archive: Any,
    name: str,
    rows: int,
    shape: Tuple[int, ...],
    dtype: th.dtype,
    separate: bool,
) -> Iterator[Tensor]:
    """Stream physical episodes from separate records or legacy flat blocks.

    Args:
        archive: Pickle-disabled NumPy archive.
        name: Transition field with its namespace prefix.
        rows: Number of active slots.
        shape: Single-episode tensor shape, including time.
        dtype: Expected storage dtype, independent of the current device.
        separate: Whether each episode has its own compressed archive member.

    Yields:
        One CPU row at a time, even when a legacy block straddles episodes.

    Raises:
        ValueError: Incompatible shape or dtype.
    """
    width = math.prod(shape)
    block = (32 * 1024**2) // th.empty((), dtype=dtype).element_size()
    source = th.empty(0)
    offset = 0
    for slot in range(rows):
        if separate:
            row = th.from_numpy(archive[f"{name}.slot.{slot}"])
            if tuple(row.shape) != shape or row.dtype != dtype:
                raise ValueError(f"Incompatible replay data for {name}")
            yield row
            continue
        row = th.empty(width, dtype=dtype)
        pos = 0
        while pos < width:
            if source.numel() == 0:
                source = th.from_numpy(archive[f"{name}.{offset}"])
                expected = min(block, rows * width - offset)
                if source.shape != (expected,) or source.dtype != dtype:
                    raise ValueError(f"Incompatible replay data for {name}")
                offset += expected
            count = min(source.numel(), width - pos)
            row[pos : pos + count].copy_(source[:count])
            pos += count
            source = source[count:]
        yield row.view(shape)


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
        "records": list(buffer.stored_fields),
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
            if buffer.store is not None:
                # A checkpoint must survive deletion of the temporary directory.
                # Decode one slot at a time, independent of the runtime codec.
                archive.compression = ZIP_DEFLATED
                for field in buffer.stored_fields:
                    template = fields["transition." + field]
                    for slot in range(size):
                        value = buffer.store.gather(field, [slot], slice(None), template)
                        member = f"transition.{field}.slot.{slot}.npy"
                        with archive.open(member, "w", force_zip64=True) as stream:
                            np.save(stream, value[0].cpu().numpy(), allow_pickle=False)
                archive.compression = 0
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
        expected = _schema(buffer, args, fields)
        actual = metadata["schema"]
        source_fields = actual["fields"]
        if buffer.image_layout == "features" and "transition.state" in source_fields:
            # Older frozen-encoder checkpoints stored a redundant flattened state.
            state = buffer.data.transition_data["state"]
            shape = [buffer.buffer_size, *state.shape[1:]]
            if source_fields["transition.state"] == [shape, str(state.dtype)]:
                del source_fields["transition.state"]
        records = set(metadata.get("records", ()))
        if not records.issubset({"obs", "state"}):
            raise ValueError("Invalid external replay fields")
        stream_fields = records.union(buffer.stored_fields)
        crop = False
        if buffer.image_layout == "pixels":
            spec = source_fields.get("transition.obs")
            full = [buffer.buffer_size, buffer.max_seq_length, args.n_agents]
            full.extend(buffer.scheme["obs"]["vshape"])
            if spec == [full, "torch.uint8"] and spec != expected["fields"]["transition.obs"]:
                # Import the original one-byte, square image layout.
                expected["fields"]["transition.obs"] = spec
                stream_fields.add("obs")
                crop = True
        if actual != expected:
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

        # Restore masks first so short episodes can be repacked without padding.
        ordinary = {
            k: v for k, v in fields.items() if k not in {"transition." + f for f in stream_fields}
        }
        for name, target in _chunks(ordinary, size, memory_size):
            value = th.from_numpy(archive[name])
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Incompatible replay data for {name}")
            target.copy_(value)

        for field in sorted(stream_fields):
            name = "transition." + field
            target = fields[name]
            shape = tuple(source_fields[name][0][1:])
            rows = _restore_rows(archive, name, size, shape, target.dtype, field in records)
            for slot, value in enumerate(rows):
                if crop and field == "obs":
                    height, width = target.shape[-2:]
                    y = (value.shape[-2] - height) // 2
                    x = (value.shape[-1] - width) // 2
                    value = value[..., y : y + height, x : x + width]
                if buffer.store is None:
                    target[slot].copy_(value)
                else:
                    indices = buffer["filled"][slot, :, 0].nonzero()
                    length = int(indices[-1, 0]) + 1 if len(indices) else 0
                    buffer.store.write(field, slot, value[:length])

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
