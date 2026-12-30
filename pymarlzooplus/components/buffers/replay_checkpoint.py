from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, Iterator, Optional, Tuple, Union
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch as th

from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer, SumTree
from pymarlzooplus.components.buffers.regular_buffer import ReplayBuffer
from pymarlzooplus.components.buffers.replay_budget import observation_fields
from pymarlzooplus.utils.environments.task_settings import task_options
from pymarlzooplus.utils.runtime import checkpoint_rng
from pymarlzooplus.utils.runtime.config_utils import ON_POLICY_LEARNERS

if TYPE_CHECKING:
    from types import SimpleNamespace

    from torch import Tensor

    from pymarlzooplus.components.buffers.emc_buffer import EpisodicMemoryBuffer
    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.runners.parallel_runner import ParallelRunner
    from pymarlzooplus.utils.runtime.evaluation import PeriodicEvaluation
    from pymarlzooplus.utils.runtime.training_progress import TrainingProgress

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
        Transient indices into live rollout computations stay in memory.
    """
    transitions = buffer.data.transition_data
    fields = {
        f"transition.{key}": value
        for key, value in transitions.items()
        if (key != "state" or not buffer._shared()) and not buffer.scheme[key].get("transient")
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
        JSON-compatible schema independent of the current device and storage backend.
        The learner, EOI mode and environment settings identify the meaning of a
        transition even when two configurations have identical tensor shapes.
    """
    schema = {
        "version": 6,
        "algorithm": args.name,
        "learner": args.learner,
        "eoi_mode": args.eoi_mode if args.name == "eoi" else None,
        "env": args.env,
        "environment": task_options(args.env, args.env_args),
        "image_layout": buffer.image_layout,
        "gamma": float(args.gamma),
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
        schema["alpha"] = float(buffer.proportional.alpha)
        schema["epsilon"] = float(buffer.proportional.epsilon)
    return schema


def _chunks(fields: Dict[str, Tensor], size: int, memory_size: int) -> Iterator[Tuple[str, Tensor]]:
    """Partition occupied storage into bounded blocks for CPU and CUDA transfer.

    Args:
        fields: Physical tensors with contiguous episode or memory records.
        size: Number of active replay slots.
        memory_size: Number of active rows in EMC's independent memory.

    Yields:
        Unique archive member name and a detached flat view of at most 32 MiB.
        The block size is part of the replay archive format.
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
    """Stream physical episodes from external records or dense storage blocks.

    Args:
        archive: Pickle-disabled NumPy archive.
        name: Transition field with its namespace prefix.
        rows: Number of active slots.
        shape: Single-episode tensor shape, including time.
        dtype: Expected storage dtype, independent of the current device.
        separate: Whether each episode has its own compressed archive member.

    Yields:
        One CPU row at a time, even when a dense block straddles episodes.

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
    *,
    runner: Optional[Union[EpisodeRunner, ParallelRunner]] = None,
    evaluation: Optional[PeriodicEvaluation] = None,
    progress: Optional[TrainingProgress] = None,
) -> None:
    """Atomically add replay to a model checkpoint after the learning updates.

    Args:
        directory: Existing checkpoint directory, possibly still in staging.
        buffer: Training replay, including the insertion cursor and sampler state.
        args: Algorithm and environment configuration for compatibility checks.
        memory: Optional EMC memory. Store the live rows and last published index
            separately so a checkpoint cannot advance the learner's refresh schedule.
        runner: Training collector between episodes. Standalone buffer snapshots
            omit the collector and can only be loaded without a runner.
        evaluation: Periodic test clock and streams paired with the collector.
        progress: Reporting and save clocks with the latest console window.
            Standalone buffer snapshots omit all three training components.

    Returns:
        None. Writes a pickle-free NPZ with only occupied slots. Streaming avoids
        allocating a second copy of the entire replay buffer on either device.

    Raises:
        ValueError: Incomplete training state or nonfinite reporting values.
        RuntimeError: The first periodic evaluation has not completed.
    """
    if (runner is None) != (evaluation is None) or (runner is None) != (progress is None):
        raise ValueError("Full replay saves require training, evaluation and reporting state")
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
        "collection": runner.capture_rng() if runner is not None else None,
        "evaluation": evaluation.capture() if evaluation is not None else None,
        "reporting": progress.capture(runner) if progress is not None else None,
        "rng": checkpoint_rng.capture_process_rng(),
    }
    if memory is not None:
        count, pending, previous = memory.ec_buffer.snapshot_index()
        metadata["indexed_rows"] = count
        metadata["memory"] = [
            memory.ec_buffer.tm,
            memory.qec_found,
            memory.lookup_count,
            memory.update_counter,
        ]
    if isinstance(buffer, PrioritizedReplayBuffer):
        sampler = buffer.proportional
        metadata["maximum"] = sampler.max_priority

    destination = Path(directory) / _FILENAME
    with TemporaryDirectory(dir=directory) as staging:
        path = Path(staging) / _FILENAME
        with ZipFile(path, "w") as archive:
            with archive.open("metadata.npy", "w") as stream:
                np.save(stream, json.dumps(metadata, allow_nan=False), allow_pickle=False)
            if memory is not None:
                with archive.open("emc.pending.npy", "w") as stream:
                    np.save(stream, pending, allow_pickle=False)
                with archive.open("emc.previous.npy", "w", force_zip64=True) as stream:
                    np.save(stream, previous, allow_pickle=False)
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
    *,
    runner: Optional[Union[EpisodeRunner, ParallelRunner]] = None,
    evaluation: Optional[PeriodicEvaluation] = None,
    progress: Optional[TrainingProgress] = None,
) -> bool:
    """Restore a training checkpoint into fresh replay before the first collection.

    Args:
        directory: Selected numeric model checkpoint directory.
        buffer: Empty training buffer already allocated on the desired device.
        args: Current algorithm and environment configuration.
        memory: Optional EMC memory. Restore both the last published tree and any
            pending writes without publishing newly inserted keys early.
        runner: Fresh training collector matching the saved runner type and
            worker count. Omit only when restoring a standalone buffer.
        evaluation: Periodic test clock and passes. Required with a training
            runner so full resumes cannot silently restart their evaluations.
        progress: Fresh reporting and save clocks bound to the restored learner.
            Required with the runner to continue unfinished episode windows.

    Returns:
        True after restoring replay, reporting and the training and evaluation streams.
        Restored transitions have no live rollout indices, even in reused storage.

    Raises:
        FileNotFoundError: Replay was requested without a replay_buffer.npz checkpoint.
        ValueError: Incompatible configuration, invalid cursor, malformed storage
            or missing training, reporting or evaluation state.
            If loading fails the caller must discard the partially filled buffer.
    """
    path = Path(directory) / _FILENAME

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        fields = _storage(buffer, memory)
        expected = _schema(buffer, args, fields)
        # Python considers True, 1 and 1.0 equal inside nested dictionaries.
        # Compare the types written by the current schema as well as the values.
        saved = metadata.get("schema") if isinstance(metadata, dict) else None
        if json.dumps(saved, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Incompatible replay buffer configuration or tensor layout: {path}")
        if (
            "rng" not in metadata
            or "collection" not in metadata
            or "evaluation" not in metadata
            or "reporting" not in metadata
            or (runner is None) != (evaluation is None)
            or (runner is None) != (progress is None)
            or (metadata["collection"] is None) != (runner is None)
            or (metadata["evaluation"] is None) != (evaluation is None)
            or (metadata["reporting"] is None) != (progress is None)
        ):
            raise ValueError(f"Missing or incompatible replay random or reporting state in {path}")
        if metadata.get("on_policy") is not (args.learner in ON_POLICY_LEARNERS):
            raise ValueError(f"Missing or incompatible on_policy flag in {path}")
        # Both dense and external storage can be restored into either backend.
        records = metadata.get("records")
        external = list(observation_fields(buffer.scheme))
        if records not in ([], external):
            raise ValueError(f"Missing or incompatible replay records in {path}")
        stream_fields = set(records).union(buffer.stored_fields)
        size, cursor = metadata.get("size"), metadata.get("cursor")
        capacity = buffer.buffer_size
        # The cursor becomes a slice bound on the next insertion. A float can
        # pass every range check and fail only after another complete rollout.
        if (
            type(size) is not int
            or type(cursor) is not int
            or not 0 <= size <= capacity
            or not 0 <= cursor < capacity
        ):
            raise ValueError("Invalid replay size or insertion cursor")
        if size < capacity and cursor != size:
            raise ValueError("Invalid cursor for partially filled replay")
        memory_size = metadata.get("memory_size")
        memory_capacity = memory.ec_buffer.capacity if memory is not None else 0
        if type(memory_size) is not int or not 0 <= memory_size <= memory_capacity:
            raise ValueError("Invalid EMC memory size")

        if isinstance(buffer, PrioritizedReplayBuffer):
            leaves = archive["priorities"]
            maximum = metadata.get("maximum")
            # The historical maximum starts at 1.0 and can only increase.
            # Leaves already contain priority ** alpha. Comparing unpowered
            # values directly would accept invalid masses when alpha < 1.
            if (
                leaves.shape != (size,)
                or leaves.dtype != np.float64
                or not np.isfinite(leaves).all()
                or (leaves <= 0).any()
                or type(maximum) is not float
                or not math.isfinite(maximum)
                or maximum < 1.0
                or (buffer.proportional.alpha == 0 and (leaves != 1.0).any())
            ):
                raise ValueError("Invalid replay priorities")
            # The last bit of pow() may differ between platforms. Do not
            # reject a valid archive solely for that rounding difference.
            if size:
                largest = float(leaves.max())
                bound = maximum**buffer.proportional.alpha
                if largest > bound and not math.isclose(largest, bound, rel_tol=1e-14):
                    raise ValueError("Invalid replay priorities above the saved maximum")
            tree = SumTree(capacity)
            for weight in leaves:
                tree.add(float(weight))
            if not math.isfinite(tree.tree[0]):
                raise ValueError("Invalid total mass in replay priorities")
            tree.cursor = cursor
            buffer.proportional.tree = tree
            buffer.proportional.max_priority = maximum

        # A cleared ring can still contain indices into an earlier autograd graph.
        # Mark restored rows as detached before inserting any new live rollouts.
        for key, tensor in buffer.data.transition_data.items():
            if buffer.scheme[key].get("transient"):
                tensor[:size].zero_()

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
            shape = tuple(target.shape[1:])
            rows = _restore_rows(archive, name, size, shape, target.dtype, field in records)
            for slot, value in enumerate(rows):
                if buffer.store is None:
                    target[slot].copy_(value)
                else:
                    indices = buffer["filled"][slot, :, 0].nonzero()
                    length = int(indices[-1, 0]) + 1 if len(indices) else 0
                    buffer.store.write(field, slot, value[:length])

        if memory is not None:
            table = memory.ec_buffer
            table.curr_capacity = memory_size
            table.restore_index(
                metadata["indexed_rows"],
                archive["emc.pending"],
                archive["emc.previous"],
            )
            table.tm, memory.qec_found, memory.lookup_count, memory.update_counter = (
                metadata["memory"]
            )
    buffer.buffer_index = cursor
    buffer.episodes_in_buffer = size
    # Construction of the model, auxiliary explorers and workers can consume
    # random draws. Install the authoritative parent state after all of them.
    if runner is not None:
        progress.restore(metadata["reporting"], runner)
        runner.restore_rng(metadata["collection"])
        evaluation.restore(metadata["evaluation"], runner.t_env)
    checkpoint_rng.restore_process_rng(metadata["rng"])
    return True
