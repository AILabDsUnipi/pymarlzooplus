from __future__ import annotations

import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING, BinaryIO, Callable, Dict, Iterator, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from types import SimpleNamespace

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch

FrameSink = Callable[[int, np.ndarray], None]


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
    """
    directory = Path(args.results_path) / "replays"
    directory.mkdir(parents=True, exist_ok=True)
    lengths = batch["filled"].sum(dim=1).flatten().tolist()
    with TemporaryDirectory(dir=directory) as staging:
        for index, count in enumerate(lengths):
            steps = int(count) - 1
            episode = first_episode + index
            data = {}
            for field in ("obs", "state", "avail_actions", "actions", "reward", "terminated"):
                stop = steps + 1 if field in ("obs", "state", "avail_actions") else steps
                value = batch[field][index, :stop].detach().cpu()
                if field in ("state", "obs") and value.ndim == 5:
                    from pymarlzooplus.utils.media.image_encoder_utils import restore_image_border

                    # Export model-facing observations, independent of replay layout.
                    size = batch.scheme["obs"]["vshape"][-2:]
                    value = restore_image_border(value, size).float()
                data[field] = value.numpy()
            # Runners store only genuine terminal events in the learner bootstrap mask.
            truncated = np.zeros_like(data["terminated"], dtype=bool)
            truncated[-1] = ~data["terminated"][-1].astype(bool)
            path = Path(staging) / f"episode_{episode:06d}.npz"
            np.savez_compressed(
                path,
                **data,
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
