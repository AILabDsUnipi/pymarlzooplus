from __future__ import annotations

import math
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Dict, Iterator, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch as th

if TYPE_CHECKING:
    from types import SimpleNamespace

    from torch import Tensor

_MIB = 1024**2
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
    """

    disk: bool
    directory: Optional[str]
    compression: str
    limit: Optional[int]
    cache: int
    prefetch: bool


def replay_scheme(args: SimpleNamespace, scheme: _Scheme, on_policy: bool, direct: bool) -> _Scheme:
    """Budget live tensors separately from variable-sized replay records.

    Args:
        args: Merged experiment configuration, including the actual episode horizon.
        scheme: Runner schema carrying the verified image layout, if any.
        on_policy: Whether the learner discards a collection after an update.
        direct: Whether this collection is itself the entire learning batch.

    Returns:
        A shallow copy with private storage options only for the replay constructor.
        Dense RAM and on-policy rollouts need no codec or disk resources.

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
    cache = args.replay_cache_size_mib * _MIB if disk else 0
    limit = args.image_disk_limit_mib * _MIB if disk else None
    if pixels:
        episode = (args.episode_limit + 1) * args.n_agents * math.prod(obs["storage_shape"])
        dense = not disk and codec == "none"
        # Include the terminal observation. Variable-size stores charge actual
        # records at insertion and reserve space for encoding and read-ahead.
        live = args.batch_size_run
        if not direct:
            live += args.batch_size
            live += args.buffer_size if dense else 3 + int(disk and args.replay_prefetch)
        budget = args.image_memory_limit_mib
        if type(budget) is not int or budget <= 0:
            raise ValueError("image_memory_limit_mib must be a positive integer")
        available = budget * _MIB - live * episode - cache
        if available < 0 or (not dense and not disk and available == 0):
            raise ValueError(
                f"Raw pixels need at least {(live * episode + cache) / _MIB:.1f} MiB "
                f"before model allocations (image_memory_limit_mib={budget}). "
                "Reduce the batch, replay capacity or disk cache."
            )
        if not disk:
            limit = available
    if not disk and codec == "none":
        return scheme
    options = StorageOptions(
        disk, args.replay_storage_path, codec, limit, cache, args.replay_prefetch
    )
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
                        raise ImportError("Install zstandard to use replay_compression=zstd") from exc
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
        raw = value.detach().cpu().contiguous().numpy().tobytes()
        data = self._compress(raw, 1) if self.codec != "none" and raw else raw
        record = b"C" + data if len(data) < len(raw) else b"R" + raw
        total = self.used - self._sizes.get(key, 0) + len(record)
        if self.options.limit is not None and total > self.options.limit:
            setting = "image_disk_limit_mib" if self.options.disk else "image_memory_limit_mib"
            raise ValueError(
                f"Replay payload would exceed {setting} at slot {slot} "
                f"({total} bytes required, {self.options.limit} available). "
                "Reduce buffer_size or raise the limit."
            )
        if self.options.disk:
            self.cached -= len(self._cache.pop(key, b""))
            if self._path(key).write_bytes(record) != len(record):
                raise OSError("Incomplete disk replay write")
        else:
            self._records[key] = record
        self._sizes[key] = len(record)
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

    def gather(self, name: str, indices: Sequence[int], times: slice, template: Tensor) -> Tensor:
        """Decode only requested rows into a compact, zero-padded sample.

        Args:
            name: Observation or state field to read.
            indices: Physical slots in uniform or prioritized sample order.
            times: Consecutive time slice, including bootstrap when requested.
            template: Zero-row tensor carrying time, trailing dimensions and device.

        Returns:
            Newly owned storage with batch and time axes, independent of cached bytes.
        """
        start, stop, _ = times.indices(template.shape[1])
        shape = (len(indices), max(0, stop - start), *template.shape[2:])
        output = template.new_zeros(shape)
        dtype = th.empty((), dtype=template.dtype).numpy().dtype
        for row, record in enumerate(self._selected(name, indices)):
            if record[:1] not in (b"C", b"R"):
                raise ValueError("Invalid replay record")
            raw = self._decompress(record[1:]) if record[:1] == b"C" else record[1:]
            array = np.frombuffer(raw, dtype=dtype).reshape(-1, *shape[2:])
            if len(array) > template.shape[1]:
                raise ValueError("Replay record exceeds the episode horizon")
            chunk = array[start:stop]
            if len(chunk):
                output[row, : len(chunk)].copy_(th.from_numpy(chunk.copy()))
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
