from __future__ import annotations

import math
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Dict, Iterator, Sequence, Tuple
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

if TYPE_CHECKING:
    from types import SimpleNamespace

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch

FrameSink = Callable[[int, np.ndarray], None]
_COPY_BYTES = 64 * 1024


def trajectory_workspace_bytes(obs: Dict[str, Any], on_cuda: bool) -> int:
    """Estimate the host image buffers used while exporting a single episode.

    Args:
        obs: Image observation scheme with logical and optional compact shapes.
        on_cuda: Whether a compact agent frame must be transferred to the host.

    Returns:
        Peak explicit image payload bytes beyond the rollout. The state copy can
        hold two successive chunks, but starts after the conversion buffers are
        released. Leave headroom for ZIP internals and non-image fields.
    """
    shape = obs["vshape"]
    if obs["image_layout"] == "pixels":
        compact = obs.get("storage_shape", shape)
        plane = math.prod(shape[-2:])
        conversion = 4 * plane  # Reusable FP32 output channel.
        if compact[-2:] != shape[-2:]:
            conversion += plane  # Border restoration produces one uint8 channel.
        if on_cuda:
            conversion += math.prod(compact)
    else:
        conversion = 4 * shape if on_cuda else 0
    return max(conversion, 2 * _COPY_BYTES)


def _write_image_header(output: BinaryIO, shape: Tuple[int, ...]) -> None:
    """Start a C-order FP32 NPY member without allocating its logical array.

    Args:
        output: Writable ZIP member.
        shape: Complete array dimensions, including the final observation.

    Returns:
        None. The next write starts the array payload.
    """
    np.lib.format.write_array_header_1_0(
        output,
        {"descr": np.dtype(np.float32).str, "fortran_order": False, "shape": shape},
    )


def _write_observations(output: BinaryIO, batch: EpisodeBatch, index: int, count: int) -> None:
    """Stream one worker's observations in time, agent, channel, row and column order.

    Args:
        output: Writable obs.npy member.
        batch: Rollout with compact uint8 pixels or FP32 feature vectors.
        index: Worker in the rollout.
        count: Number of observations including the bootstrap row, excluding padding.

    Returns:
        None. The member contains a detached FP32 array of shape (time, agents,
        channels, height, width) for pixels or (time, agents, features) otherwise.
    """
    obs = batch["obs"][index, :count].detach()
    pixels = batch.image_layout == "pixels"
    if pixels:
        from pymarlzooplus.utils.media.image_encoder_utils import restore_image_border

        shape = batch.scheme["obs"]["vshape"]
        _write_image_header(output, (count, obs.shape[1], *shape))
        plane = np.empty(shape[-2:], dtype=np.float32)
    else:
        _write_image_header(output, tuple(obs.shape))

    for step in range(count):
        for agent in range(obs.shape[1]):
            frame = obs[step, agent].cpu()
            if pixels:
                # Restore padding before casting. Export preserves the original
                # pixel scale, independently of normalization inside the CNN.
                for channel in range(frame.shape[0]):
                    np.copyto(plane, restore_image_border(frame[channel], plane.shape).numpy())
                    output.write(memoryview(plane).cast("B"))
            else:
                output.write(memoryview(frame.contiguous().numpy()).cast("B"))
            del frame  # Release the host copy before transferring the next frame.


def _save_image_trajectory(
    path: Path,
    batch: EpisodeBatch,
    index: int,
    count: int,
    data: Dict[str, Any],
) -> None:
    """Write both model-facing views of the same image payload into a staged NPZ.

    Args:
        path: Private staging path, published only after both ZIP handles close.
        batch: Rollout whose state aliases observations.
        index: Worker in the rollout.
        count: Observations to export, including the final one.
        data: Non-image arrays and episode metadata.

    Returns:
        None. Closes the archive before the caller publishes the completed file.

    Raises:
        OSError: Reading or writing the staging file failed. The caller owns cleanup.
    """
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        with archive.open("obs.npy", "w", force_zip64=True) as output:
            _write_observations(output, batch, index, count)

    # ZIP permits only one active writer. Read the finished member through an
    # independent handle while appending after it. This avoids a second GPU
    # transfer and conversion, without an uncompressed episode on disk or in RAM.
    with ZipFile(path) as source, ZipFile(path, "a", compression=ZIP_DEFLATED) as archive:
        with source.open("obs.npy") as obs, archive.open(
            "state.npy",
            "w",
            force_zip64=True,
        ) as state:
            if batch.image_layout == "features":
                # Only the header changes. Flattening (agents, features) within
                # each timestep preserves the byte order of the FP32 payload.
                np.lib.format.read_magic(obs)
                np.lib.format.read_array_header_1_0(obs)
                _write_image_header(state, (count, batch["state"].shape[-1]))
            shutil.copyfileobj(obs, state, length=_COPY_BYTES)
        for name, value in data.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as output:
                np.save(output, value, allow_pickle=False)


def save_trajectories(
    args: SimpleNamespace,
    batch: EpisodeBatch,
    first_episode: int,
    timestep: int,
    worker_seeds: Sequence[int],
) -> None:
    """Write one pickle-free NumPy archive per completed evaluation episode.

    Args:
        args: Experiment identity and Sacred run directory.
        batch: Rollout with a final observation and possibly different lengths per worker.
        first_episode: One-based episode number of worker zero in this collection.
        timestep: Training step of the restored policy.
        worker_seeds: Initial environment seed per worker, retained across resets.

    Returns:
        None. Arrays are detached CPU copies on disk with time as the leading axis.
        Observations, states and masks include the final observation. Actions and
        rewards only cover actual steps, excluding padding and the bootstrap action.
        For image rollouts, each worker reuses the same host memory allowance.

    Raises:
        OSError: An episode could not be saved. Staging files are discarded and
            any previously published copy of the affected episode remains intact.
    """
    directory = Path(args.results_path) / "replays"
    directory.mkdir(parents=True, exist_ok=True)
    lengths = batch["filled"].sum(dim=1).flatten().tolist()
    with TemporaryDirectory(dir=directory) as staging:
        for index, count in enumerate(lengths):
            steps = int(count) - 1
            episode = first_episode + index
            data: Dict[str, Any] = {}
            fields: Tuple[str, ...] = ("avail_actions", "actions", "reward", "terminated")
            if batch.image_layout is None:
                # Vector environments can supply an independent global state.
                fields = ("obs", "state", *fields)
            for field in fields:
                stop = steps + 1 if field in ("obs", "state", "avail_actions") else steps
                data[field] = batch[field][index, :stop].detach().cpu().numpy()
            # Runners store only genuine terminal events in the learner bootstrap mask.
            truncated = np.zeros_like(data["terminated"], dtype=bool)
            truncated[-1] = ~data["terminated"][-1].astype(bool)
            path = Path(staging) / f"episode_{episode:06d}.npz"
            data.update(
                truncated=truncated,
                episode=episode,
                checkpoint_step=timestep,
                worker_id=index,
                worker_seed=worker_seeds[index],
                env_seed=args.env_args["seed"],
                algorithm=args.name,
                environment=args.env,
                scenario=str(args.env_args.get("key", args.env_args.get("map_name", ""))),
            )
            if batch.image_layout is None:
                np.savez_compressed(path, **data)
            else:
                _save_image_trajectory(path, batch, index, steps + 1, data)
            path.replace(directory / path.name)


@contextmanager
def _encoder(
    executable: str, path: Path, height: int, width: int, fps: int
) -> Iterator[BinaryIO]:
    """Stream one episode to a silent H.264 encoder and reap it on every exit.

    Args:
        executable: Resolved FFmpeg executable.
        path: Temporary MP4 destination.
        height: Input RGB frame height in pixels.
        width: Input RGB frame width in pixels.
        fps: Playback frames per second.

    Yields:
        Binary pipe accepting packed RGB bytes. Odd dimensions are padded at the
        bottom or right for widely supported 4:2:0 playback.

    Raises:
        RuntimeError: FFmpeg failed to encode or finalize the video.
    """
    command = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-filter_threads", "1",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "1",
        str(path),
    ]
    # A file keeps diagnostics available without a full stderr pipe blocking the encoder.
    with TemporaryFile() as errors, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors
    ) as process:
        assert process.stdin is not None
        pipe_error = None
        try:
            with process.stdin:
                yield process.stdin
        except BrokenPipeError as exc:
            pipe_error = exc
        except BaseException:
            process.kill()
            raise
        if process.wait() or pipe_error or not path.is_file() or not path.stat().st_size:
            errors.seek(0)
            detail = errors.read(4096).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg failed to write {path.name}: {detail}") from pipe_error


@contextmanager
def record_videos(results_path: str, first_episode: int, fps: int) -> Iterator[FrameSink]:
    """Open one video stream per active worker and publish only completed videos.

    Args:
        results_path: Sacred run directory.
        first_episode: One-based episode number of the first worker.
        fps: Positive integer playback rate, independent of simulation speed.

    Yields:
        Callback taking a worker index and its current uint8 RGB frame. Collectors
        send the reset frame followed by one frame per executed environment step.

    Raises:
        RuntimeError: FFmpeg is unavailable or the simulator lacks consistent RGB output.
    """
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("save_video requires FFmpeg with libx264 on PATH")
    directory = Path(results_path) / "videos"
    directory.mkdir(parents=True, exist_ok=True)
    streams: Dict[int, Tuple[BinaryIO, Tuple[int, ...]]] = {}
    with TemporaryDirectory(dir=directory) as staging:
        with ExitStack() as stack:

            def write(worker: int, frame: np.ndarray) -> None:
                """Append one RGB frame, opening this worker's stream on first use.

                Args:
                    worker: Stable collection slot, including when other workers finish.
                    frame: RGB pixels with shape (height, width, 3).

                Returns:
                    None. Only the current frame needs to be held in memory.
                """
                if (
                    not isinstance(frame, np.ndarray)
                    or frame.dtype != np.uint8
                    or frame.ndim != 3
                    or frame.shape[2] != 3
                    or frame.size == 0
                ):
                    raise RuntimeError(
                        f"save_video requires uint8 RGB frames (H, W, 3) from worker {worker}"
                    )
                if worker not in streams:
                    path = Path(staging) / f"episode_{first_episode + worker:06d}.mp4"
                    pipe = stack.enter_context(_encoder(executable, path, *frame.shape[:2], fps))
                    streams[worker] = pipe, frame.shape
                pipe, shape = streams[worker]
                if shape != frame.shape:
                    raise RuntimeError(f"Video frame size changed for worker {worker}")
                pipe.write(frame.tobytes())

            yield write
        for path in Path(staging).glob("*.mp4"):
            path.replace(directory / path.name)
