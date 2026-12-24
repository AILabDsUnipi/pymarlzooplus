from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple

import psutil
import torch as th

if TYPE_CHECKING:
    from types import SimpleNamespace

MIB = 1024**2


class _Sizes(NamedTuple):
    """Configurable episode counts and cache size used by the training loop."""

    buffer_size: int
    batch_size: int
    batch_size_run: int
    replay_cache_size_mib: int


class _HappoWorkspace(NamedTuple):
    """Image staging shared by sequential HAPPO agents on the learner device.

    Attributes:
        horizon: Maximum transitions per episode, excluding the bootstrap row.
        chunk: Recurrent chunk length, or one for feed-forward updates.
        partitions: Requested PPO minibatches per epoch.
        agents: Number of image frames in a joint observation.
        frame_bytes: Physical size of one compact image or frozen feature vector.
        limit: Maximum frames per indexed CNN call, or zero for dense preparation.
    """

    horizon: int
    chunk: int
    partitions: int
    agents: int
    frame_bytes: int
    limit: int

    def required(self, episodes: int) -> int:
        """Bound the larger of full policy evaluation and one shuffled minibatch.

        Args:
            episodes: Learning batch size, including a candidate size in a suggestion.

        Returns:
            Bytes of temporary observation storage. The full actor pass uses one
            agent's sequence. Training can use every view in each selected chunk,
            including the padded tail. The two allocations do not overlap.
        """
        chunks = episodes * math.ceil(self.horizon / self.chunk)
        rows = math.ceil(chunks / self.partitions) * self.chunk
        frames = max(episodes * self.horizon, rows * self.agents)
        if self.limit:
            frames = min(frames, self.limit)
        return frames * self.frame_bytes


class _Budget(NamedTuple):
    """One resource constraint, with byte costs per episode and a fixed reserve."""

    name: str
    limit: int
    stored: int
    sampled: int
    collected: int
    fixed: int = 0
    cache: bool = False
    happo: Optional[_HappoWorkspace] = None

    def sampling_bytes(self, episodes: int) -> int:
        """Account for sampling and any learner-side image preparation.

        Args:
            episodes: Requested or suggested learning batch size.

        Returns:
            Bytes reserved on this resource during a learner update.
        """
        workspace = self.happo.required(episodes) if self.happo is not None else 0
        return self.sampled * episodes + workspace

    def required(self, sizes: _Sizes) -> int:
        """Count simultaneous observation allocations for the supplied configuration.

        Args:
            sizes: Episode counts and cache capacity under consideration.

        Returns:
            Total bytes charged against this resource.
        """
        return (
            self.stored * sizes.buffer_size
            + self.sampling_bytes(sizes.batch_size)
            + self.collected * sizes.batch_size_run
            + self.fixed
            + (sizes.replay_cache_size_mib * MIB if self.cache else 0)
        )


def _suggest(
    budgets: List[_Budget],
    sizes: _Sizes,
    burn_in: int,
    direct: bool,
) -> List[str]:
    """Find feasible reductions across every resource, preserving valid sampler settings.

    Args:
        budgets: Configured and physical limits, all evaluated on the same snapshot.
        sizes: Requested capacity, learning batch, collection width and disk cache.
        burn_in: Minimum replay capacity required before learning can start.
        direct: An aligned on-policy rollout must keep both batch sizes equal.

    Returns:
        Independent alternatives. If no single knob suffices, check a joint reduction.
        No experiment settings are mutated.
    """
    def fits(candidate: _Sizes) -> bool:
        return all(b.required(candidate) <= b.limit for b in budgets)

    suggestions = []
    for field, current in sizes._asdict().items():
        if direct and field != "batch_size":
            continue
        low = 0 if field == "replay_cache_size_mib" else 1
        if field == "buffer_size":
            low = max(burn_in, sizes.batch_size)
        if direct:
            low = max(low, burn_in)
        high = current - 1
        best = None
        # The byte formulas are monotone. Check the combined host, GPU and
        # configured limits rather than recommending a size for just one.
        while low <= high:
            mid = (low + high) // 2
            candidate = sizes._replace(**{field: mid})
            if direct:
                candidate = candidate._replace(batch_size_run=mid)
            if fits(candidate):
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        if best is not None:
            option = f"{field}={best}"
            if direct:
                option += f" and batch_size_run={best}"
            suggestions.append(option)
    if not suggestions and not direct:
        minimum = _Sizes(max(1, burn_in), 1, 1, 0)
        if fits(minimum):
            changes = [
                f"{key}={value}"
                for key, value in minimum._asdict().items()
                if value != sizes._asdict()[key]
            ]
            suggestions.append(" and ".join(changes))
    return suggestions


def _check(
    args: SimpleNamespace,
    budgets: List[_Budget],
    cache: int,
    direct: bool,
    on_policy: bool,
) -> None:
    """Reject known overallocations and report concrete settings for the current host.

    Args:
        args: Validated batch sizes, replay capacity and warm-up requirement.
        budgets: Separate image budget, host RAM and any active CUDA memory limits.
        cache: Reserved host cache in bytes, zero for in-memory replay.
        direct: Whether the rollout goes straight to the learner.
        on_policy: Disk replay is only a possible alternative for off-policy runs.

    Raises:
        ValueError: Observation storage alone exceeds at least one limit.
    """
    sizes = _Sizes(args.buffer_size, args.batch_size, args.batch_size_run, cache // MIB)
    failures = [b for b in budgets if b.required(sizes) > b.limit]
    if not failures:
        return
    lines = ["Insufficient replay resources for observations and states."]
    for b in budgets:
        needed = b.required(sizes)
        lines.append(
            f"{b.name}: {needed / MIB:,.2f} MiB required, {b.limit / MIB:,.2f} MiB available."
        )
    lines.append(
        f"Current buffer_size={sizes.buffer_size}, batch_size={sizes.batch_size}, "
        f"batch_size_run={sizes.batch_size_run}."
    )
    choices = _suggest(budgets, sizes, args.replay_burn_in_episodes, direct)
    if len(failures) == 1 and failures[0].name.startswith("image_memory_limit_mib"):
        minimum = (failures[0].required(sizes) + MIB - 1) // MIB
        choices.append(f"image_memory_limit_mib={minimum}")
    if choices:
        lines.append("Alternatives that fit this storage estimate (choose one):")
        lines.extend(f"  - {choice}" for choice in choices)
    else:
        lines.append("Even a small batch exceeds the budget. Free memory or shorten episodes.")
    if not direct and any(b.stored for b in failures):
        lines.append("Lossless replay_compression=zstd may help. Savings depend on the data.")
        if not on_policy:
            lines.append("Off-policy replay can also use replay_storage=disk if space permits.")
    lines.append("Leave extra room for models, gradients and other fields. Free memory varies.")
    raise ValueError("\n".join(lines))


def disk_space(directory: Optional[str]) -> Tuple[Path, int]:
    """Query the target filesystem, including for a new replay directory.

    Args:
        directory: Configured storage parent, or None for the system temp directory.

    Returns:
        Resolved storage location and current free bytes on its enclosing filesystem.
    """
    path = Path(directory or tempfile.gettempdir()).expanduser().resolve()
    existing = path
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if not existing.is_dir():
        raise ValueError(f"replay_storage_path must be a directory: {existing}")
    return path, shutil.disk_usage(existing).free


def observation_fields(scheme: Dict[str, Dict[str, Any]]) -> Tuple[str, ...]:
    """Identify independent observation payloads for budgeting, storage and restoration.

    Args:
        scheme: Rollout or replay fields, including any visual object descriptors.

    Returns:
        Names in checkpoint order. Image state is a view of obs and costs no extra record.
    """
    fields = ("obs",) if "image_layout" in scheme["obs"] else ("obs", "state")
    if "updet_boxes" in scheme:
        fields += ("updet_boxes",)
    return fields


def _field_bytes(field: Dict[str, Any], agents: int) -> int:
    """Return one time position's physical byte width, including any agent axis."""
    shape = field.get("storage_shape", field["vshape"])
    width = math.prod(shape) if isinstance(shape, (tuple, list)) else int(shape)
    count = agents if field.get("group") == "agents" else 1
    return width * count * th.empty((), dtype=field.get("dtype", th.float32)).element_size()


def plan_memory(
    args: SimpleNamespace,
    scheme: Dict[str, Dict[str, Any]],
    on_policy: bool,
    direct: bool,
    external: bool,
    disk: bool,
    cache: int,
) -> Tuple[int, Optional[int], int]:
    """Check host and CUDA placement before allocating dense tensors.

    Args:
        args: Resolved devices, episode dimensions and configured memory budget.
        scheme: Runner fields. Image states are views, so count them only once.
        on_policy: Whether disk replay is unavailable for this algorithm.
        direct: Whether an aligned rollout itself is the training batch.
        external: Variable-length records in compressed RAM or on disk.
        disk: Records live on the selected filesystem.
        cache: Maximum host bytes reserved for encoded disk records.

    Returns:
        Full-length bytes per episode, remaining configured RAM payload allowance,
        and host bytes reserved for sampling and codec work during insertion.

    Raises:
        ValueError: A memory limit or HAPPO preparation size is invalid, or the
            required observation storage exceeds a configured or physical limit.
    """
    obs = scheme["obs"]
    image = "image_layout" in obs
    width = sum(_field_bytes(scheme[key], args.n_agents) for key in observation_fields(scheme))
    episode = (args.episode_limit + 1) * width
    stored = 0 if external or direct else episode
    sample = 0 if direct else episode
    # MAT/CommFormer keep one compact set of valid transitions and, when
    # partitioned, one indexed minibatch on the learner device. Charge whole
    # episodes conservatively so size suggestions also cover uneven splits.
    prepared = 0
    happo = None
    if image and args.learner in ("mat_learner", "commformer_learner"):
        prepared = args.episode_limit * width * (1 + int(args.ppo_num_minibatches > 1))
    elif image and args.learner == "happo_learner":
        # Size suggestions must recompute the largest partition after changing the
        # batch size. A fixed per-episode charge would overcount a shared frame cap.
        chunk = args.data_chunk_length if args.use_rnn else 1
        limit = args.cnn_microbatch_size if obs["image_layout"] == "pixels" else 0
        if args.ppo_num_minibatches < 1 or chunk < 1:
            raise ValueError("Minibatch count and recurrent chunk length must be positive")
        if type(limit) is not int or limit < 0:
            raise ValueError("cnn_microbatch_size must be a nonnegative integer")
        happo = _HappoWorkspace(
            args.episode_limit,
            chunk,
            args.ppo_num_minibatches,
            args.n_agents,
            _field_bytes(obs, 1),
            limit,
        )
    scratch = 0
    if external:
        scratch = episode * (3 + int(disk and args.replay_prefetch))
    # Variable RAM records need some room beyond the live tensors, even before
    # their compression ratio and actual episode lengths are known.
    reserve = scratch + int(external and not disk)
    sizes = _Sizes(args.buffer_size, args.batch_size, args.batch_size_run, cache // MIB)
    budgets = []
    remaining = None
    if image:
        limit = args.image_memory_limit_mib
        if type(limit) is not int or limit <= 0:
            raise ValueError("image_memory_limit_mib must be a positive integer")
        configured = _Budget(
            f"image_memory_limit_mib={limit}",
            limit * MIB,
            stored,
            sample + prepared,
            episode,
            reserve,
            True,
            happo=happo,
        )
        budgets.append(configured)
        remaining = limit * MIB - configured.required(sizes) + (reserve - scratch)

    device = th.device(args.device)
    gpu = device.type == "cuda"
    cpu_buffer = args.buffer_cpu_only or not gpu
    host = _Budget(
        "Host RAM",
        psutil.virtual_memory().available,
        stored if cpu_buffer else 0,
        (sample if cpu_buffer else 0) + (0 if gpu else prepared),
        0 if gpu else episode,
        reserve,
        True,
        happo=None if gpu else happo,
    )
    budgets.append(host)
    # A CPU replay sample and its CUDA copy coexist during transfer. If only
    # the CNN uses CUDA, its input still needs space for at least one frame.
    pixels = obs.get("image_layout") == "pixels"
    if gpu or (pixels and th.device(args.device_cnn_modules).type == "cuda"):
        cuda = device if gpu else th.device(args.device_cnn_modules)
        free, _ = th.cuda.mem_get_info(cuda)
        frame = math.prod(obs["vshape"]) * 4 if pixels else 0
        budgets.append(
            _Budget(
                f"VRAM on {cuda} (minimum)",
                free,
                0 if cpu_buffer else stored,
                sample + prepared if gpu else 0,
                episode if gpu else 0,
                frame,
                happo=happo if gpu else None,
            )
        )
    _check(args, budgets, cache, direct, on_policy)
    return episode, remaining, scratch + host.sampling_bytes(sizes.batch_size)
