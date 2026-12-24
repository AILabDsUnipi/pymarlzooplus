from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np
import torch

_Environment = TypeVar("_Environment")


def indexed_worker_factory(
    factory: Callable[..., _Environment], count: int
) -> Callable[..., _Environment]:
    """Use small worker IDs in fixtures that inject faults or stagger episode lengths.

    Args:
        factory: Test environment whose seed argument denotes a worker slot.
        count: Number of workers in a parallel fixture rooted at experiment seed zero.

    Returns:
        Callable: Factory mapping each expected child seed to its slot. The mapping
        is independent of process startup order and rejects unexpected seeds.
    """
    slots = {
        int(np.random.SeedSequence(0, spawn_key=(slot,)).generate_state(1)[0]): slot
        for slot in range(count)
    }

    def create(seed: int, **kwargs: Any) -> _Environment:
        """Build the fixture for a seeded worker.

        Args:
            seed: Environment seed received through the production worker protocol.
            **kwargs: Remaining fixture settings.

        Returns:
            _Environment: Backend with the slot as its deterministic observation ID.
        """
        return factory(seed=slots[seed], **kwargs)

    return create


class ContractEnvironment:
    """Model two agents and staggered episode endings without simulator dependencies.

    Args:
        seed (int): Even seeds end at two steps; odd seeds end at four.
        time_limit (bool): Mark termination as a collection limit for bootstrap tests.

    Attributes:
        t (int): Current episode step, reset independently of runner training counts.
        closed (bool): Records whether the owning runner released the environment.
    """

    def __init__(self, seed: int = 0, time_limit: bool = False) -> None:
        """Configure deterministic episode lengths and initial resource state.

        Args:
            seed (int): Selects the deterministic episode length and observation ID.
            time_limit (bool): Whether the final transition remains bootstrappable.

        Returns:
            None: Initializes an open environment at timestep zero.
        """
        self.seed = seed
        self.episode_limit = 4
        self.length = 2 if seed % 2 == 0 else 4
        self.time_limit = time_limit
        self.closed = False
        self.t = 0

    def reset(self) -> None:
        """Start a new episode while retaining the configured agent identity.

        Returns:
            None: Resets the episode timestep to zero.
        """
        self.t = 0

    def get_obs(self) -> np.ndarray:
        """Expose timestep, agent index, and seed as deterministic local features.

        Returns:
            ndarray: Float32 observations shaped ``[2 agents, 3 features]``.
        """
        return np.array([[self.t, 0, self.seed], [self.t, 1, self.seed]], dtype=np.float32)

    def get_state(self) -> np.ndarray:
        """Combine both agents' local observations into a centralized state.

        Returns:
            ndarray: Flattened float32 state containing six features.
        """
        return self.get_obs().reshape(-1)

    def get_avail_actions(self) -> np.ndarray:
        """Reserve one invalid action to expose masking errors during collection.

        Returns:
            ndarray: Int64 availability shaped ``[2 agents, 3 actions]``.
        """
        return np.array([[1, 1, 0], [1, 1, 0]], dtype=np.int64)

    def step(
        self,
        actions: Union[np.ndarray, torch.Tensor, Sequence[int]],
    ) -> Tuple[float, bool, Dict[str, bool]]:
        """Validate chosen actions, advance one transition, and signal the episode end.

        Args:
            actions: Two CPU action indices, one per agent, in any reshapeable layout.

        Returns:
            Tuple[float, bool, Dict[str, bool]]: Unit reward, termination flag, and
            time-limit information consumed by the runner's bootstrap mask.

        Raises:
            AssertionError: A runner selects an unavailable action.
        """
        actions = np.asarray(actions).reshape(2)
        if not self.get_avail_actions()[np.arange(2), actions].all():
            raise AssertionError("Runner selected an unavailable action")
        self.t += 1
        return 1.0, self.t >= self.length, {"episode_limit": self.time_limit}

    def get_env_info(self) -> Dict[str, int]:
        """Declare storage/network dimensions before runner setup.

        Returns:
            Dict[str, int]: Agent/action counts, vector shapes, and episode limit.
        """
        return dict(n_agents=2, n_actions=3, state_shape=6, obs_shape=3, episode_limit=4)

    def get_print_info(self) -> Optional[str]:
        """Read an optional worker diagnostic during startup or collection.

        Returns:
            None by default. Rendering and observation fixtures can emit messages.
        """
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Keep the worker statistics protocol available without simulator metrics.

        Returns:
            Dict[str, Any]: An empty mapping of environment statistics.
        """
        return {}

    def close(self) -> None:
        """Record environment ownership cleanup for assertions.

        Returns:
            None: Marks the environment closed.
        """
        self.closed = True

    def render_frame(self) -> np.ndarray:
        """Identify the worker and timestep in the red and green channels.

        Returns:
            An odd-sized RGB image to exercise encoder padding and frame ordering.
        """
        frame = np.empty((17, 25, 3), dtype=np.uint8)
        frame[:] = (30 + (self.seed % 2) * 120, self.t * 50, 20)
        return frame

    def render(self) -> None:
        """Accept render requests without opening a display.

        Returns:
            None: This deterministic environment has no rendering resources.
        """
        pass

    def save_replay(self) -> None:
        """Accept the replay protocol without creating simulator artifacts.

        Returns:
            None: No replay file is produced by this fixture.
        """
        pass


# Keep this class importable by module name. Serializing it by value from a
# __main__ probe can fill the Windows spawn pipe before both workers have started.
class FaultEnvironment(ContractEnvironment):
    """Use deterministic transitions and actual process-local failures for lifecycle tests.

    Args:
        seed: Worker index and deterministic observation identity.
        mode: Operation/failure scenario, or healthy for normal rollouts.
        output: Directory for per-worker initialization and close evidence.
        time_limit: Preserve the existing fixture's terminal/truncation selection.
    """

    def __init__(
        self,
        seed: int,
        mode: str,
        output: str,
        time_limit: bool = False,
    ) -> None:
        """Record process identity and CPU thread count before backend initialization.

        Args:
            seed: Stable worker index, propagated into policy observations.
            mode: Fault to inject at a documented worker operation.
            output: Existing evidence directory shared with the parent test.
            time_limit: Whether normal episode endings remain bootstrappable.

        Returns:
            None: Creates the same state/action contract as ContractEnvironment.
        """
        self.seed = seed
        self.mode: str = mode
        self.output: Path = Path(output)
        (self.output / "started-{}.txt".format(seed)).write_text(str(os.getpid()))
        (self.output / "threads-{}.json".format(seed)).write_text(
            json.dumps({"initialization": torch.get_num_threads()}),
            encoding="utf-8",
        )
        if mode == "startup_hang" and seed == 1:
            time.sleep(120)
        self._fault("initialize")
        super().__init__(seed, time_limit)

    def _fault(self, command: str) -> None:
        """Inject errors only in the selected process while preserving other workers.

        Args:
            command: Backend operation currently being executed.

        Returns:
            None: Normal commands proceed; injected hangs/exits intentionally never return.

        Raises:
            ValueError: The selected operation is configured to report a remote traceback.
        """
        target = 0 if self.mode in ("render", "save_replay", "close") else 1
        if self.mode == command and self.seed == target:
            raise ValueError("injected {} failure".format(command))
        if command == "step":
            if self.mode == "exit" and self.seed == 1:
                os._exit(23)
            if self.mode in ("hang", "ignore_term") and self.seed == 1:
                if self.mode == "ignore_term" and os.name == "posix":
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                (self.output / "entered-hang.txt").write_text("step")
                time.sleep(120)
            if self.mode == "mixed":
                if self.seed == 0:
                    time.sleep(120)
                raise ValueError("injected step failure")
            if self.mode == "healthy" and self.seed == 0:
                # The later batch slot finishes first. Collection must retain slot
                # ordering even though I/O completion order differs.
                time.sleep(0.03)

    def reset(self) -> None:
        """Reset the real fixture state or inject a worker-local reset exception.

        Returns:
            None: Resets timestep on successful commands.
        """
        self._fault("reset")
        super().reset()

    def step(self, actions: Sequence[int]) -> Tuple[float, bool, Dict[str, bool]]:
        """Run the deterministic action/transition contract after any injected fault.

        Args:
            actions: Two CPU action indices; unavailable actions still fail the test.

        Returns:
            Tuple: Unit reward, per-worker episode ending, and time-limit metadata.
        """
        self._fault("step")
        return super().step(actions)

    def get_env_info(self) -> Dict[str, int]:
        """Exercise metadata errors during the explicit startup handshake.

        Returns:
            Dict[str, int]: Original fixture dimensions and episode limit.
        """
        self._fault("get_env_info")
        return super().get_env_info()

    def get_print_info(self) -> None:
        """Exercise diagnostics errors during startup and rollout requests.

        Returns:
            None: Healthy fixtures have no optional diagnostic text.
        """
        self._fault("get_print_info")
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Exercise an explicit statistics request outside normal collection.

        Returns:
            Dict[str, Any]: Diagnostic RGB array exercising complete large pipe replies,
            plus the actual worker-local PyTorch CPU thread count during operation.
        """
        self._fault("get_stats")
        # This payload exceeds typical pipe buffers. It exercises normal complete
        # transfers as well as the partial-message failure test below.
        frame = np.arange(512 * 512 * 3, dtype=np.uint32).astype(np.uint8).reshape(512, 512, 3)
        return {"frame": frame, "torch_num_threads": torch.get_num_threads()}

    def render(self) -> None:
        """Exercise acknowledgement of rendering and its remote exceptions.

        Returns:
            None: No graphical surface is needed for protocol fault injection.
        """
        self._fault("render")

    def save_replay(self) -> None:
        """Persist a marker before returning a replay acknowledgement.

        Returns:
            None: A successful parent call must observe the marker immediately.
        """
        self._fault("save_replay")
        (self.output / "replay.txt").write_text("saved")

    def close(self) -> None:
        """Record backend cleanup once, including exceptions in the close operation.

        Returns:
            None: Releases the controlled backend's logical resources.
        """
        marker = self.output / "closed-{}.txt".format(self.seed)
        assert not marker.exists(), "backend close called more than once"
        marker.write_text("closing")
        if self.mode == "close_hang" and self.seed == 1:
            time.sleep(120)
        self._fault("close")
        super().close()
        marker.write_text("closed")
