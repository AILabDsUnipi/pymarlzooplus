from __future__ import annotations

import errno
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, Iterator, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch as th

from pymarlzooplus.components.buffers.replay_budget import (
    MIB,
    disk_space,
    observation_fields,
    plan_memory,
)

if TYPE_CHECKING:
    from types import SimpleNamespace

    from torch import Tensor

_Key = Tuple[str, int]
_Scheme = Dict[str, Dict[str, Any]]


class StorageOptions(NamedTuple):
    """Per-run byte budgets and storage settings for an off-policy ring.

    Attributes:
        disk: Keep encoded records in a private temporary directory.
        directory: Parent of that directory, or None for the system default.
        compression: Requested lossless codec, resolved once when opening the store.
        limit: Maximum total stored payload bytes, or None for unbounded vector RAM.
        cache: Maximum bytes of encoded records retained in the disk read cache.
        prefetch: Overlap reading the next sampled record with decoding this one.
        episode: Upper bound on one complete record set, including codec tags.
        capacity: Requested replay capacity in episodes.
        batch: Current learning batch size.
        burn_in: Minimum replay capacity required by the configured warm-up.
        reserve: CPU bytes reserved for sampling and working storage.
        configured: Total configured limit in MiB, before deducting live tensors.
    """

    disk: bool
    directory: Optional[str]
    compression: str
    limit: Optional[int]
    cache: int
    prefetch: bool
    episode: int
    capacity: int
    batch: int
    burn_in: int
    reserve: int
    configured: Optional[int]


def replay_scheme(args: SimpleNamespace, scheme: _Scheme, on_policy: bool, direct: bool) -> _Scheme:
    """Budget live tensors separately from variable-sized replay records.

    Args:
        args: Merged experiment configuration, including the actual episode horizon.
        scheme: Runner schema carrying the verified image layout, if any.
        on_policy: Whether the learner discards a collection after an update.
        direct: Whether this collection is itself the entire learning batch.

    Returns:
        A shallow copy with private storage options only for the replay constructor.
        Uncompressed RAM and direct rollouts need no codec or disk resources.

    Raises:
        ValueError: Invalid configuration or known allocations exceed a byte budget.
    """
    storage = args.replay_storage
    codec = args.replay_compression
    if storage not in ("ram", "disk") or codec not in ("auto", "none", "zstd", "zlib"):
        raise ValueError("Invalid replay_storage or replay_compression")
    disk = storage == "disk"
    if on_policy and disk:
        raise ValueError("replay_storage=disk requires an off-policy learner")
    if type(args.replay_prefetch) is not bool:
        raise ValueError("replay_prefetch must be a boolean")
    if type(args.replay_cache_size_mib) is not int or args.replay_cache_size_mib < 0:
        raise ValueError("replay_cache_size_mib must be a nonnegative integer")
    if type(args.image_disk_limit_mib) is not int or args.image_disk_limit_mib <= 0:
        raise ValueError("image_disk_limit_mib must be a positive integer")
    obs = scheme["obs"]
    pixels = obs.get("image_layout") == "pixels"
    if codec == "auto" and (not pixels or on_policy):
        codec = "none"
    cache = args.replay_cache_size_mib * MIB if disk else 0
    external = disk or codec != "none"
    episode, remaining, reserve = plan_memory(
        args, scheme, on_policy, direct, external, disk, cache
    )
    if not external:
        return scheme

    limit = args.image_disk_limit_mib * MIB if disk else remaining
    configured = args.image_disk_limit_mib if disk else None
    if not disk and remaining is not None:
        configured = args.image_memory_limit_mib
    # Each independently stored field has a one-byte codec tag.
    options = StorageOptions(
        disk,
        args.replay_storage_path,
        codec,
        limit,
        cache,
        args.replay_prefetch,
        episode + len(observation_fields(scheme)),
        args.buffer_size,
        args.batch_size,
        args.replay_burn_in_episodes,
        reserve,
        configured,
    )
    if disk:
        path, free = disk_space(options.directory)
        if free == 0:
            raise ValueError(f"No free disk space at {path}. Change replay_storage_path.")
    return {**scheme, "obs": {**obs, "replay_store": options}}


class EpisodeStore:
    """Keep independently decodable, variable-length records in physical ring order.

    Each key names a field and slot. The tensor schema supplies dtype and trailing
    dimensions. A record retains the filled prefix, including the bootstrap frame.
    A one-byte tag distinguishes compressed bytes from incompressible data.

    Args:
        options: Placement, compression and hard byte budgets for this run.
    """

    def __init__(self, options: StorageOptions) -> None:
        """Resolve the codec before creating any temporary resources.

        Args:
            options: Immutable storage policy supplied by the replay schema.
        """
        self.options = options
        self.used = 0
        self.cached = 0
        self._sizes: Dict[_Key, int] = {}
        self._raw_sizes: Dict[_Key, int] = {}
        self._records: Dict[_Key, bytes] = {}
        self._cache: OrderedDict[_Key, bytes] = OrderedDict()
        self._directory: Optional[TemporaryDirectory] = None
        self._reader: Optional[ThreadPoolExecutor] = None
        self._closed = False
        self.codec = options.compression
        self._compress = zlib.compress
        self._decompress = zlib.decompress
        if self.codec in ("auto", "zstd"):
            try:
                from compression import zstd
            except ImportError:
                try:
                    import zstandard as zstd
                except ImportError as exc:
                    if self.codec == "zstd":
                        raise ImportError("replay_compression=zstd needs zstandard") from exc
                    self.codec = "zlib"
            if self.codec != "zlib":
                self._compress = zstd.compress
                self._decompress = zstd.decompress
                self.codec = "zstd"
        if options.disk:
            parent = None
            if options.directory:
                parent = Path(options.directory).expanduser().resolve()
                parent.mkdir(parents=True, exist_ok=True)
            self._directory = TemporaryDirectory(prefix="pymarl-replay-", dir=parent)
            if options.prefetch:
                self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay")

    def _path(self, key: _Key) -> Path:
        """Return the private file path for one observation or state slot."""
        if self._directory is None:
            raise RuntimeError("Disk replay is not open")
        return Path(self._directory.name) / f"{key[0]}-{key[1]}.bin"

    def _overflow(
        self, key: _Key, total: int, size: int, free: int, ceiling: int
    ) -> ValueError:
        """Explain the rejected replacement without committing it to the ring.

        Args:
            key: Physical field and slot being written.
            total: Encoded bytes the ring would occupy after this write.
            size: Raw byte count of the incoming record.
            free: Currently available host memory or filesystem bytes.
            ceiling: Physical payload room, including existing slots and working reserves.

        Returns:
            Exception with a conservative full-length capacity and a separate estimate
            based on the observed encoded sizes, including the rejected record.
        """
        options = self.options
        resource = f"disk at {self._path(key).parent}" if options.disk else "host RAM"
        setting = "image_disk_limit_mib" if options.disk else "image_memory_limit_mib"
        lines = [
            f"Replay slot {key[1]} would require {total:,} bytes ({total / MIB:,.2f} MiB).",
            f"Free {resource}: {free / MIB:,.2f} MiB. Current replay: {self.used / MIB:,.2f} MiB.",
        ]
        allowed = ceiling
        if options.limit is not None:
            allowed = min(allowed, options.limit)
            lines.append(
                f"{setting}={options.configured} leaves a replay payload budget of "
                f"{options.limit / MIB:,.2f} MiB."
            )
            if options.limit < total <= ceiling:
                increase = (total - options.limit + MIB - 1) // MIB
                lines.append(
                    f"For this write alone, {setting}={options.configured + increase} "
                    "would cover the current data."
                )

        # Only the compression ratio is inferred. Project it onto full-length
        # episodes, so a partially written slot cannot inflate the slot count.
        raw = sum(self._raw_sizes.values()) - self._raw_sizes.get(key, 0) + size
        if self.codec != "none" and total:
            estimated = (allowed * raw) // (options.episode * total)
            lines.append(
                f"Observed compression {raw / total:.2f}x. Estimated capacity {estimated:,} "
                "full-length episodes if the ratio holds."
            )

        maximum = allowed // options.episode
        if max(1, options.burn_in) <= maximum < options.capacity:
            setting = f"buffer_size={maximum}"
            if maximum < options.batch:
                setting += f" and batch_size={maximum}"
            lines.append(f"Use {setting} to fit full episodes even without compression savings.")
        elif maximum < max(1, options.burn_in):
            lines.append(
                f"Only {maximum} full-length episodes fit without compression savings. "
                f"Sampling and warm-up require at least {max(options.batch, options.burn_in)}."
            )
        if options.disk:
            lines.append("Free space or set replay_storage_path to a larger volume.")
        else:
            lines.append("Free host memory or reduce the replay or batch sizes.")
        return ValueError("\n".join(lines))

    def write(self, name: str, slot: int, value: Tensor) -> None:
        """Replace one field of a slot, releasing its previous byte charge.

        Args:
            name: Observation or state field.
            slot: Physical ring index, independent of sampler priorities.
            value: Filled time prefix on any device, with no leading batch axis.

        Raises:
            ValueError: The replacement would exceed the configured budget.
            OSError: Temporary storage could not be written. Abort the run rather
                than continuing with a partially replaced episode.
        """
        if self._closed:
            raise RuntimeError("Replay store is closed")
        key = (name, slot)
        # Measure before allocating the encoding temporaries. Existing records
        # already count against system memory, so add them back exactly once.
        if self.options.disk:
            _, free = disk_space(str(self._path(key).parent))
            ceiling = self.used + free
        else:
            free = psutil.virtual_memory().available
            ceiling = max(0, self.used + free - self.options.reserve)
        raw = value.detach().cpu().contiguous().numpy().tobytes()
        data = self._compress(raw, 1) if self.codec != "none" and raw else raw
        record = b"C" + data if len(data) < len(raw) else b"R" + raw
        total = self.used - self._sizes.get(key, 0) + len(record)
        if total > ceiling or (self.options.limit is not None and total > self.options.limit):
            raise self._overflow(key, total, len(raw), free, ceiling)
        if self.options.disk:
            self.cached -= len(self._cache.pop(key, b""))
            try:
                if self._path(key).write_bytes(record) != len(record):
                    raise OSError("Incomplete disk replay write")
            except OSError as exc:
                # Quotas and concurrent writers can exhaust a volume between the
                # free-space probe and the write. Do not mask unrelated I/O errors.
                if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                raise OSError(
                    f"Disk replay ran out of space at {self._path(key).parent}. "
                    "Free space or change replay_storage_path."
                ) from exc
        else:
            self._records[key] = record
        self._sizes[key] = len(record)
        self._raw_sizes[key] = len(raw)
        self.used = total

    def _read(self, key: _Key) -> bytes:
        """Read one record and promote hits in the byte-bounded LRU cache."""
        if self._closed:
            raise RuntimeError("Replay store is closed")
        if not self.options.disk:
            return self._records[key]
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        record = self._path(key).read_bytes()
        if len(record) != self._sizes[key]:
            raise OSError("Incomplete disk replay read")
        if len(record) <= self.options.cache:
            while self.cached + len(record) > self.options.cache:
                self.cached -= len(self._cache.popitem(last=False)[1])
            self._cache[key] = record
            self.cached += len(record)
        return record

    def _selected(self, name: str, indices: Sequence[int]) -> Iterator[bytes]:
        """Read ahead by one already selected slot, preserving order and duplicates.

        Args:
            name: Stored transition field.
            indices: Actual sampler draws. Neither this method nor the reader draws RNG.

        Yields:
            Encoded bytes. The iterator drains outstanding reads even on decode failure.
        """
        if self._reader is None:
            for index in indices:
                yield self._read((name, index))
            return
        pending = None
        try:
            for index in indices:
                record = pending.result() if pending is not None else None
                pending = self._reader.submit(self._read, (name, index))
                if record is not None:
                    yield record
            if pending is not None:
                yield pending.result()
        finally:
            if pending is not None and not pending.cancel():
                pending.result()

    def _copy_record(
        self,
        record: bytes,
        expected: int,
        destination: Tensor,
        times: slice,
        horizon: int,
    ) -> None:
        """Decode one field into its sample row and release all views before the next row.

        Args:
            record: Tagged bytes owned by the store, disk reader or cache.
            expected: Uncompressed byte count for this physical slot's filled prefix.
            destination: Zeroed [requested time, ...] row with the original field dtype.
            times: Time bounds normalized against the full episode, including bootstrap.
            horizon: Maximum number of frames in one unsliced episode.

        Returns:
            None. A short episode leaves the rest of the destination zero.

        Raises:
            ValueError: The record tag, decoded length or episode shape is invalid.
        """
        # A bytes slice would duplicate the full payload, including incompressible
        # records. For zlib the stored prefix length also avoids repeated output
        # growth and a final join of several episode-sized buffers.
        payload = memoryview(record)[1:]
        if record[:1] == b"R":
            raw = payload
        elif record[:1] == b"C":
            if self.codec == "zlib":
                raw = self._decompress(payload, bufsize=expected)
            else:
                raw = self._decompress(payload)
        else:
            raise ValueError("Invalid replay record")
        if len(raw) != expected:
            raise ValueError("Replay record length differs from its stored prefix")

        host = destination.numpy() if destination.device.type == "cpu" else None
        if host is None:
            dtype = th.empty((), dtype=destination.dtype, device="cpu").numpy().dtype
        else:
            dtype = host.dtype
        frames = np.frombuffer(raw, dtype=dtype).reshape(-1, *destination.shape[1:])
        if len(frames) > horizon:
            raise ValueError("Replay record exceeds the episode horizon")
        chunk = frames[times]
        if len(chunk):
            # The input may alias immutable cached bytes. Copy straight into the
            # owned CPU sample. For a CUDA row, stage only the requested prefix
            # so PyTorch never wraps a read-only NumPy view as a writable tensor.
            if host is not None:
                np.copyto(host[: len(chunk)], chunk)
            else:
                destination[: len(chunk)].copy_(th.from_numpy(chunk.copy()))

    def gather(self, name: str, indices: Sequence[int], times: slice, template: Tensor) -> Tensor:
        """Decode only requested rows into a compact, zero-padded sample.

        Args:
            name: Observation or state field to read.
            indices: Physical slots in uniform or prioritized sample order.
            times: Consecutive time slice, including bootstrap when requested.
            template: Zero-row tensor carrying time, trailing dimensions and device.

        Returns:
            Newly owned storage with batch and time axes, independent of cached bytes.

        Raises:
            ValueError: A record disagrees with its stored size or tensor schema.
            OSError: Reading a disk record failed.
        """
        start, stop, _ = times.indices(template.shape[1])
        shape = (len(indices), max(0, stop - start), *template.shape[2:])
        output = template.new_zeros(shape)
        # Keep the decoded bytes and all NumPy aliases local to one call.
        # Loop variables otherwise keep the previous episode alive during the
        # next decompression, exceeding the scratch space reserved by plan_memory.
        for row, record in enumerate(self._selected(name, indices)):
            self._copy_record(
                record,
                self._raw_sizes[name, indices[row]],
                output[row],
                slice(start, stop),
                template.shape[1],
            )
        return output

    def clear(self) -> None:
        """Release variable-length slots and their byte charges between collections."""
        if self._directory is not None:
            for key in self._sizes:
                self._path(key).unlink()
        self._release_records()

    def _release_records(self) -> None:
        """Reset accounting only after the backing files have been removed."""
        self._records.clear()
        self._cache.clear()
        self._sizes.clear()
        self._raw_sizes.clear()
        self.used = self.cached = 0

    def close(self) -> None:
        """Stop the reader before removing only this run's private temporary directory."""
        if self._closed:
            return
        if self._reader is not None:
            self._reader.shutdown(wait=True)
        if self._directory is not None:
            self._directory.cleanup()
        self._release_records()
        self._closed = True
