from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple, Union

import psutil
import torch as th

from pymarlzooplus.utils.learning.training_utils import (
    COMMFORMER_EDGE_UPDATE_INTERVAL,
    commformer_graph_episodes,
)
from pymarlzooplus.utils.media.recording import trajectory_workspace_bytes

if TYPE_CHECKING:
    from types import SimpleNamespace

MIB = 1024**2


class _Sizes(NamedTuple):
    """Simultaneous storage sizes. Standalone evaluation uses only batch_size_run."""

    buffer_size: int
    batch_size: int
    batch_size_run: int
    replay_cache_size_mib: int


class _HappoWorkspace(NamedTuple):
    """Image staging shared by sequential HAPPO agents on one resource.

    Attributes:
        horizon: Maximum transitions per episode, excluding the bootstrap row.
        chunk: Recurrent chunk length, or one for feed-forward updates.
        partitions: Requested PPO minibatches per epoch.
        agents: Number of image frames in a joint observation.
        frame_bytes: Compact pixels or frozen features per frame on the learner.
        cnn_bytes: Extra bytes per frame for a device copy or restored pixel border.
        limit: Maximum frames per indexed CNN call, or zero for dense preparation.
    """

    horizon: int
    chunk: int
    partitions: int
    agents: int
    frame_bytes: int
    cnn_bytes: int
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
        # A recurrent tail adds frame positions before the CNN limit applies.
        # Restoring spatial borders then allocates full images for just those
        # frames, while their compact inputs are still live. The sequential
        # agents reuse this space across actor and critic passes.
        return frames * (self.frame_bytes + self.cnn_bytes)


class _TransformerWorkspace(NamedTuple):
    """Temporary observation storage for MAT-Dec and CommFormer on one resource.

    Attributes:
        horizon: Maximum decisions per episode, excluding the bootstrap row.
        partitions: Requested PPO minibatches per epoch.
        agents: Frames per team decision, kept together during shuffling.
        frame_bytes: Compact pixels or frozen features per frame on the learner.
        cnn_bytes: Extra bytes per frame for a device copy or restored pixel border.
        limit: Frame cap for indexed pixels. Zero denotes dense preparation.
        td_target: Whether CommFormer can encode successors before PPO.
        graph_fraction: CommFormer's fraction when every update splits episodes.
    """

    horizon: int
    partitions: int
    agents: int
    frame_bytes: int
    cnn_bytes: int
    limit: int
    td_target: bool
    graph_fraction: Optional[float]

    def required(self, episodes: int) -> int:
        """Bound the largest live set of images across target evaluation and PPO.

        Args:
            episodes: Requested batch size or a candidate from the size search.

        Returns:
            Temporary bytes in addition to the rollout or replay sample. Observation
            and state share storage. Model activations and gradients are separate.
        """
        rows = episodes * self.horizon
        # Both sets of prepared rows stay live, but only one optimizer shuffles
        # at a time. Recompute the split for each suggested batch size. A larger
        # group can belong to either optimizer, depending on the graph fraction.
        group = episodes
        if self.graph_fraction is not None:
            graph = commformer_graph_episodes(episodes, self.graph_fraction)
            group = max(graph, episodes - graph)
        # tensor_split gives the first partition any extra team row.
        minibatch = math.ceil(group * self.horizon / self.partitions) * self.agents
        if self.limit:
            # _ppo_rows shuffles coordinates. The CNN gathers individual frames
            # inside each checkpoint, even when the limit splits a team. Before
            # PPO, a TD critic may bootstrap every decision, including truncations.
            frames = rows * self.agents if self.td_target else minibatch
            return min(frames, self.limit) * (self.frame_bytes + self.cnn_bytes)

        # Dense pixels and frozen features keep all valid rows. One partition
        # uses a view. A shuffle additionally holds just its largest selection.
        prepared = rows * self.agents * self.frame_bytes
        if self.partitions > 1:
            prepared += minibatch * self.frame_bytes
        ppo = prepared + minibatch * self.cnn_bytes
        if self.td_target:
            # Without a frame cap the raw TD gather handles one step's worth
            # of teams at once and releases them before PPO prepares its rows.
            return max(ppo, episodes * self.agents * (self.frame_bytes + self.cnn_bytes))
        return ppo


_Workspace = Union[_HappoWorkspace, _TransformerWorkspace]


class _ReplayTransfer(NamedTuple):
    """CPU storage used before a CUDA learner receives an image replay sample.

    Attributes:
        episode: Bytes per full-length episode in the sampled CPU batch.
        scratch: Temporary codec and prefetch bytes used while decoding.
    """

    episode: int
    scratch: int


class _Budget(NamedTuple):
    """One resource constraint for a rollout, replay and learner.

    Attributes:
        name: Configured image limit, host RAM or a specific CUDA device.
        limit: Available bytes on this resource.
        stored: Bytes per episode in a dense ring.
        sampled: Bytes per episode in the learner's sample on this resource.
        collected: Bytes per episode in the current rollout.
        fixed: Bytes reserved independently of the requested batch sizes.
        cache: Whether this resource holds the disk replay cache.
        dense_uniform: This resource holds a dense ring whose uniform sampler
            can return a view when the batch covers every slot.
        workspace: Additional images prepared during the learner update.
        transfer: CPU source and decoding costs for a batch moving to CUDA.
            Only the combined limit and host RAM account for the source.
    """

    name: str
    limit: int
    stored: int = 0
    sampled: int = 0
    collected: int = 0
    fixed: int = 0
    cache: bool = False
    dense_uniform: bool = False
    workspace: Optional[_Workspace] = None
    transfer: Optional[_ReplayTransfer] = None

    def sampling_bytes(self, sizes: _Sizes) -> int:
        """Bound the peak across replay decoding, device transfer and learning.

        Args:
            sizes: Requested or suggested ring capacity and learning batch size.

        Returns:
            Bytes needed on this resource in addition to the live rollout, stored
            records, cache and fixed reserves.
        """
        episodes = sizes.batch_size
        sample = self.sampled * episodes
        workspace = self.workspace.required(episodes) if self.workspace is not None else 0
        # ReplayBuffer.sample slices all occupied rows when their count equals
        # the batch size. Only a full-capacity draw guarantees this after warm-up.
        # Recheck each proposed size because a smaller batch can require a gather.
        shared = self.dense_uniform and episodes == sizes.buffer_size
        if self.transfer is None:
            # A local view still needs the learner's image preparation workspace.
            return workspace if shared else sample + workspace

        # A view of CPU replay saves only the source allocation. The destination
        # still needs a complete sample on CUDA, regardless of the sampler.
        source = 0 if shared else self.transfer.episode * episodes
        # EpisodeBatch.to keeps the CPU source alive while allocating the CUDA
        # destination. Decoding has already finished, and learner preparation
        # starts after the transfer releases the source. The host-only budget
        # sees neither the CUDA destination nor its learner workspace.
        return max(source + self.transfer.scratch, source + sample, sample + workspace)

    def required(self, sizes: _Sizes) -> int:
        """Count simultaneous observation allocations for the supplied configuration.

        Args:
            sizes: Episode counts and cache capacity under consideration.

        Returns:
            Total bytes charged against this resource.
        """
        return (
            self.stored * sizes.buffer_size
            + self.sampling_bytes(sizes)
            + self.collected * sizes.batch_size_run
            + self.fixed
            + (sizes.replay_cache_size_mib * MIB if self.cache else 0)
        )


def _suggest(
    budgets: List[_Budget],
    sizes: _Sizes,
    burn_in: int,
    direct: bool,
    min_batch: int,
) -> List[str]:
    """Find feasible reductions across every resource, preserving valid sampler settings.

    Args:
        budgets: Configured and physical limits, all evaluated on the same snapshot.
        sizes: Requested capacity, learning batch, collection width and disk cache.
        burn_in: Minimum replay capacity required before learning can start.
        direct: An aligned on-policy rollout must keep both batch sizes equal.
        min_batch: Minimum learning batch that can supply all optimizer groups.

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
        elif field == "batch_size":
            low = min_batch
        if direct:
            low = max(low, burn_in)
        high = current - 1
        best = None
        # Costs are monotone over these reductions. A dense uniform sample can
        # become a view at the smallest ring size. When reducing a replay batch,
        # every candidate is smaller than the ring and must allow for a gather.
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
    # Standalone evaluation has only a worker count to reduce. A joint
    # reduction of the replay and learning batch applies only to training.
    if not suggestions and not direct and sizes.batch_size > 0:
        minimum = _Sizes(max(min_batch, burn_in), min_batch, 1, 0)
        if fits(minimum):
            changes = [
                f"{key}={value}"
                for key, value in minimum._asdict().items()
                if value != sizes._asdict()[key]
            ]
            suggestions.append(" and ".join(changes))
    return suggestions


def _check(
    sizes: _Sizes,
    budgets: List[_Budget],
    *,
    burn_in: int = 0,
    direct: bool = False,
    on_policy: bool = False,
    min_batch: int = 1,
    compressed_ram: bool = False,
) -> None:
    """Reject known overallocations and report concrete settings for the current host.

    Args:
        sizes: Active allocations. A zero learning batch denotes standalone evaluation.
        budgets: Separate image budget, host RAM and any active CUDA memory limits.
        burn_in: Minimum replay capacity required before learning starts.
        direct: Whether the rollout goes straight to the learner.
        on_policy: Disk replay is only a possible alternative for off-policy runs.
        min_batch: Smallest learning batch to consider for a size recommendation.
        compressed_ram: Stored record sizes are unknown until the encoder runs.

    Returns:
        None. A fitting configuration is left unchanged.

    Raises:
        ValueError: Observation storage alone exceeds at least one limit.
    """
    failures = [b for b in budgets if b.required(sizes) > b.limit]
    if not failures:
        return
    evaluating = sizes.batch_size == 0
    stage = "evaluation" if evaluating else "replay"
    lines = [f"Insufficient {stage} resources for observations and states."]
    for b in budgets:
        needed = b.required(sizes)
        lines.append(
            f"{b.name}: {needed / MIB:,.2f} MiB required, {b.limit / MIB:,.2f} MiB available."
        )
    if evaluating:
        lines.append(f"Current batch_size_run={sizes.batch_size_run}.")
    else:
        lines.append(
            f"Current buffer_size={sizes.buffer_size}, batch_size={sizes.batch_size}, "
            f"batch_size_run={sizes.batch_size_run}."
        )
    choices = _suggest(budgets, sizes, burn_in, direct, min_batch)
    if len(failures) == 1 and failures[0].name.startswith("image_memory_limit_mib"):
        minimum = (failures[0].required(sizes) + MIB - 1) // MIB
        note = " (minimum for live buffers)" if compressed_ram else ""
        choices.append(f"image_memory_limit_mib={minimum}{note}")
    if choices:
        lines.append("Alternatives that fit this storage estimate (choose one):")
        lines.extend(f"  - {choice}" for choice in choices)
    elif evaluating:
        lines.append("Even one worker exceeds the budget. Free memory or shorten episodes.")
    else:
        lines.append("Even a small batch exceeds the budget. Free memory or shorten episodes.")
    if not direct and any(b.stored for b in failures):
        lines.append("Lossless replay_compression=zstd may help. Savings depend on the data.")
        if not on_policy:
            lines.append("Off-policy replay can also use replay_storage=disk if space permits.")
    if compressed_ram:
        lines.append("Allow extra room for compressed replay records. Sizes depend on the data.")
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


def _image_workspace(
    args: SimpleNamespace,
    obs: Dict[str, Any],
    cnn_only_cuda: bool,
    separate: bool,
) -> Optional[_Workspace]:
    """Describe PPO image preparation independently of the requested batch size.

    Args:
        args: Resolved learner, rollout and image settings.
        obs: Image field with its logical and stored observation shapes.
        cnn_only_cuda: A CPU learner transfers its raw CNN inputs to CUDA.
        separate: CommFormer schedules separate model and graph rollouts.

    Returns:
        A workspace evaluated again for each size suggestion, or None for learners
        without a separate preparation estimate.

    Raises:
        ValueError: A partition count, recurrent chunk length or frame cap is invalid.
    """
    if args.learner not in ("happo_learner", "mat_learner", "commformer_learner"):
        return None

    pixels = obs["image_layout"] == "pixels"
    limit = args.cnn_microbatch_size if pixels else 0
    if type(limit) is not int or limit < 0:
        raise ValueError("cnn_microbatch_size must be a nonnegative integer")
    if args.ppo_num_minibatches < 1:
        raise ValueError("ppo_num_minibatches must be positive")

    frame_bytes = _field_bytes(obs, 1)
    # NatureCNN transfers a compact gather when only the CNN uses CUDA.
    # Restoring a cropped border then allocates a full uint8 frame alongside
    # the crop. Full-size images already have their borders, and frozen
    # features bypass the trainable CNN entirely.
    cnn_bytes = frame_bytes if cnn_only_cuda else 0
    full_frame = math.prod(obs["vshape"]) if pixels else 0
    if full_frame > frame_bytes:
        cnn_bytes += full_frame

    if args.learner == "happo_learner":
        chunk = args.data_chunk_length if args.use_rnn else 1
        if chunk < 1:
            raise ValueError("Recurrent chunk length must be positive")
        return _HappoWorkspace(
            args.episode_limit,
            chunk,
            args.ppo_num_minibatches,
            args.n_agents,
            frame_bytes,
            cnn_bytes,
            limit,
        )

    # Frozen feature targets fit within the dense row allocation. Only the raw
    # target CNN can need a larger gather than the largest PPO minibatch.
    td_target = (
        pixels
        and args.learner == "commformer_learner"
        and args.critic_target_mode == "td_target"
        and args.gamma != 0
    )
    return _TransformerWorkspace(
        args.episode_limit,
        args.ppo_num_minibatches,
        args.n_agents,
        frame_bytes,
        cnn_bytes,
        limit,
        td_target,
        args.graph_training_fraction if separate and not args.freeze_communication_graph else None,
    )


def _rollout_budgets(
    args: SimpleNamespace,
    scheme: Dict[str, Dict[str, Any]],
) -> Tuple[int, Optional[_Budget], _Budget, Optional[_Budget]]:
    """Calculate rollout storage before adding any training allocations.

    Args:
        args: Resolved episode horizon, agent count, devices and image limit.
        scheme: Runner fields with physical shapes and any shared image layout.

    Returns:
        Bytes per episode, the optional configured image budget, host RAM budget
        and optional CUDA budget. Each worker reserves the full horizon plus its
        bootstrap observation even when an episode can terminate early.

    Raises:
        ValueError: The configured image limit is invalid for an image environment.
    """
    obs = scheme["obs"]
    width = sum(_field_bytes(scheme[key], args.n_agents) for key in observation_fields(scheme))
    episode = (args.episode_limit + 1) * width
    configured = None
    if "image_layout" in obs:
        limit = args.image_memory_limit_mib
        if type(limit) is not int or limit <= 0:
            raise ValueError("image_memory_limit_mib must be a positive integer")
        configured = _Budget(f"image_memory_limit_mib={limit}", limit * MIB, collected=episode)

    # Runners allocate directly on the policy device, independently of replay
    # placement. A CUDA-only CNN still needs at least one full float32 input.
    device = th.device(args.device)
    gpu = device.type == "cuda"
    host = _Budget("Host RAM", psutil.virtual_memory().available, collected=0 if gpu else episode)
    pixels = obs.get("image_layout") == "pixels"
    cuda = None
    if gpu or (pixels and th.device(args.device_cnn_modules).type == "cuda"):
        target = device if gpu else th.device(args.device_cnn_modules)
        free, _ = th.cuda.mem_get_info(target)
        cuda = _Budget(
            f"VRAM on {target} (minimum)",
            free,
            collected=episode if gpu else 0,
            fixed=math.prod(obs["vshape"]) * 4 if pixels else 0,
        )
    return episode, configured, host, cuda


def check_evaluation_memory(args: SimpleNamespace, scheme: Dict[str, Dict[str, Any]]) -> None:
    """Check one live rollout for checkpoint evaluation and trajectory or video recording.

    Args:
        args: Evaluation settings with the runner's resolved dimensions and devices.
        scheme: Collection fields before any replay storage options are applied.

    Returns:
        None. Consecutive collections and MAVEN evaluation passes reuse the same
        space. No training batches, replay records, cache or optimizer workspaces
        are needed, regardless of the settings used to train the checkpoint.
        Image trajectory export reserves one additional host workspace while
        all workers' observations remain live.

    Raises:
        ValueError: An image limit is invalid or the rollout cannot fit.
    """
    _, configured, host, cuda = _rollout_budgets(args, scheme)
    if configured is not None and args.save_replay:
        # Export workers sequentially while the entire rollout is still live.
        # Restoration, FP32 conversion and copying the state member all run on
        # the host, even for CUDA rollouts. No additional VRAM is needed.
        workspace = trajectory_workspace_bytes(scheme["obs"], th.device(args.device).type == "cuda")
        configured = configured._replace(fixed=configured.fixed + workspace)
        host = host._replace(fixed=host.fixed + workspace)
    budgets = [budget for budget in (configured, host, cuda) if budget is not None]
    sizes = _Sizes(
        buffer_size=0,
        batch_size=0,
        batch_size_run=args.batch_size_run,
        replay_cache_size_mib=0,
    )
    _check(sizes, budgets)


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
        ValueError: A memory limit or PPO preparation size is invalid, or the
            required observation storage exceeds a configured or physical limit.
    """
    episode, configured, host, cuda = _rollout_budgets(args, scheme)
    obs = scheme["obs"]
    image = configured is not None
    stored = 0 if external or direct else episode
    sample = 0 if direct else episode
    # PER gathers rows by index and external records decode into new tensors.
    # Only the budget containing the dense ring can reuse its storage.
    dense_uniform = not (direct or external or args.prioritized_buffer)
    gpu = th.device(args.device).type == "cuda"
    cpu_buffer = args.buffer_cpu_only or not gpu
    cnn_only_cuda = not gpu and cuda is not None
    # With no edge epoch all episodes train the model. Optional freezing can
    # also restore that full batch later, even if early updates need two groups.
    separate = (
        image
        and args.learner == "commformer_learner"
        and args.bilevel_rollout_mode == "separate"
        and args.use_bilevel
        and args.use_decentralized_actor
        and args.ppo_epochs >= COMMFORMER_EDGE_UPDATE_INTERVAL
    )
    workspace = _image_workspace(args, obs, cnn_only_cuda, separate) if image else None
    host_workspace = None if gpu else workspace
    cuda_workspace = workspace if gpu else None
    if cnn_only_cuda and workspace is not None:
        # The configured budget covers both devices. Physical limits only see
        # their own allocations, including the compact copy on each side.
        host_workspace = workspace._replace(cnn_bytes=0)
        cuda_workspace = workspace._replace(frame_bytes=0)

    scratch = 0
    if external:
        scratch = episode * (3 + int(disk and args.replay_prefetch))
    # Moving only the CNN to CUDA does not move the replay batch. Direct on-policy updates
    # already own the rollout on the learner device and never sample replay.
    transfer = None
    if image and gpu and cpu_buffer and not direct:
        transfer = _ReplayTransfer(episode, scratch)
    # The transfer calculation includes decoding in the sampling peak. Only
    # paths without a transfer need a separate fixed codec allowance.
    fixed_scratch = scratch if transfer is None else 0
    # Variable RAM records need some room beyond the live tensors, even before
    # their compression ratio and actual episode lengths are known.
    minimum_payload = int(external and not disk)
    reserve = fixed_scratch + minimum_payload
    sizes = _Sizes(args.buffer_size, args.batch_size, args.batch_size_run, cache // MIB)
    budgets = []
    remaining = None
    if configured is not None:
        configured = configured._replace(
            stored=stored,
            sampled=sample,
            fixed=reserve,
            cache=True,
            dense_uniform=dense_uniform,
            workspace=workspace,
            transfer=transfer,
        )
        budgets.append(configured)
        # The byte used to require positive space for compressed records is
        # part of their payload allowance. The store checks actual sizes on write.
        remaining = configured.limit - configured.required(sizes) + minimum_payload

    host = host._replace(
        stored=stored if cpu_buffer else 0,
        sampled=sample if cpu_buffer and transfer is None else 0,
        fixed=reserve,
        cache=True,
        dense_uniform=dense_uniform and cpu_buffer,
        workspace=host_workspace,
        transfer=transfer,
    )
    budgets.append(host)
    # A CPU replay sample and its CUDA copy coexist during transfer.
    if cuda is not None:
        budgets.append(
            cuda._replace(
                stored=0 if cpu_buffer else stored,
                sampled=sample if gpu else 0,
                dense_uniform=dense_uniform and not cpu_buffer,
                workspace=cuda_workspace,
            ),
        )
    _check(
        sizes,
        budgets,
        burn_in=args.replay_burn_in_episodes,
        direct=direct,
        on_policy=on_policy,
        min_batch=2 if separate else 1,
        compressed_ram=external and not disk,
    )
    return episode, remaining, fixed_scratch + host.sampling_bytes(sizes)
