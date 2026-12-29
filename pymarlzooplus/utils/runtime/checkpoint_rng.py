from __future__ import annotations

import base64
import random
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np
import torch as th

if TYPE_CHECKING:
    from pymarlzooplus.envs.multiagentenv import MultiAgentEnv


def _numpy_state(state: tuple) -> List[Any]:
    """Encode the legacy NumPy stream used by replay and MPE worlds.

    Args:
        state: MT19937 tuple returned by NumPy's get_state().

    Returns:
        JSON values including the cached second Gaussian, if any.
    """
    algorithm, keys, position, cached, gaussian = state
    return [algorithm, keys.tolist(), position, cached, gaussian]


def _decode_numpy(state: List[Any]) -> Tuple[str, np.ndarray, int, int, float]:
    """Check MT19937 data before passing it to NumPy's native setter.

    Args:
        state: JSON sequence of algorithm, words, index, cache flag and Gaussian.

    Returns:
        A validated state tuple with unsigned 32-bit words.

    Raises:
        ValueError: Invalid state, including words that would wrap on conversion.
    """
    if not isinstance(state, list) or len(state) != 5:
        raise ValueError("Invalid NumPy random state")
    algorithm, keys, index, cached, gaussian = state
    if (
        algorithm != "MT19937"
        or not isinstance(keys, list)
        or len(keys) != 624
        or any(type(key) is not int or not 0 <= key < 2**32 for key in keys)
        or type(index) is not int
        or not 0 <= index <= 624
        or type(cached) is not int
        or cached not in (0, 1)
        or type(gaussian) is not float
        or not np.isfinite(gaussian)
    ):
        raise ValueError("Invalid NumPy random state")
    return algorithm, np.asarray(keys, dtype=np.uint32), index, cached, gaussian


def _encode_tensor(state: th.Tensor) -> str:
    """Copy an opaque Torch generator state into a pickle-free checkpoint.

    Args:
        state: One-dimensional CPU byte tensor, including for CUDA generators.

    Returns:
        ASCII bytes encoded as a JSON string, safe to send over worker pipes.
    """
    return base64.b64encode(state.numpy().tobytes()).decode("ascii")


def _decode_tensor(encoded: str, device: str) -> th.Tensor:
    """Validate a saved generator on the destination device in isolation.

    Args:
        encoded: Base64 string saved by the corresponding Torch generator.
        device: CPU or a specific CUDA device available to this process.

    Returns:
        A CPU byte tensor accepted by the current generator implementation.

    Raises:
        ValueError: The byte string is malformed or has the wrong size.
        RuntimeError: Torch rejected the generator state.
    """
    raw = base64.b64decode(encoded, validate=True)
    generator = th.Generator(device=device)
    if len(raw) != generator.get_state().numel():
        raise ValueError(f"Incompatible {device} random state size")
    state = th.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    generator.set_state(state)
    return state


def capture_process_rng() -> Dict[str, Any]:
    """Snapshot one process at the boundary between training episodes.

    Returns:
        JSON-compatible Python, NumPy and Torch states. Uniform replay draws
        from NumPy and prioritized replay draws from Python, but either can
        coexist with stochastic policies and minibatch shuffles using Torch.
        CPU-only processes never initialize CUDA just to take a snapshot.
    """
    version, words, cached = random.getstate()
    cuda = th.cuda.get_rng_state_all() if th.cuda.is_initialized() else []
    return {
        "python": [version, list(words), cached],
        "numpy": _numpy_state(np.random.get_state()),
        "cpu": _encode_tensor(th.get_rng_state()),
        "cuda": [_encode_tensor(state) for state in cuda],
    }


def restore_process_rng(snapshot: Dict[str, Any]) -> None:
    """Resume the process streams after model, replay and worker initialization.

    Args:
        snapshot: Complete JSON state returned by capture_process_rng().

    Returns:
        None. Install all validated states, mapping CUDA devices by ordinal.
        Moving between CPU and GPU cannot reproduce draws on a new device.

    Raises:
        ValueError: A stream is missing, malformed or incompatible with Torch.
    """
    if not isinstance(snapshot, dict) or set(snapshot) != {"python", "numpy", "cpu", "cuda"}:
        raise ValueError("Missing or unexpected process random state")
    count = th.cuda.device_count() if th.cuda.is_initialized() else 0
    try:
        version, words, cached = snapshot["python"]
        if version != random.Random.VERSION or (
            cached is not None and (type(cached) is not float or not np.isfinite(cached))
        ):
            raise ValueError("Invalid Python random state")
        python = (version, tuple(words), cached)
        random.Random(0).setstate(python)
        numpy = _decode_numpy(snapshot["numpy"])
        cpu = _decode_tensor(snapshot["cpu"], "cpu")
        cuda = snapshot["cuda"]
        if not isinstance(cuda, list):
            raise ValueError("Expected a list of CUDA generator states")
        states = []
        for index, encoded in enumerate(cuda):
            if index < count:
                states.append(_decode_tensor(encoded, f"cuda:{index}"))
            elif not base64.b64decode(encoded, validate=True):
                raise ValueError("Empty CUDA random state")
    except (TypeError, ValueError, OverflowError, RuntimeError) as error:
        raise ValueError(f"Invalid checkpoint random state: {error}") from error

    if count != len(cuda):
        warnings.warn(
            "CUDA device count changed on resume. Only matching generator indices "
            "can be restored. Subsequent draws may differ.",
            RuntimeWarning,
            stacklevel=2,
        )
    random.setstate(python)
    np.random.set_state(numpy)
    th.set_rng_state(cpu)
    for index, state in enumerate(states):
        th.cuda.set_rng_state(state, device=index)


def _environment_owner(env: MultiAgentEnv, kind: str) -> Any:
    """Locate the simulator that owns randomness across episode resets.

    Args:
        env: Live runner environment between episodes.
        kind: Registered wrapper key, available without importing simulators.

    Returns:
        The native Gym environment or the wrapper itself. PettingZoo draws
        a new backend seed from its wrapper generator on every reset.
    """
    if kind in {"gymma", "capturetarget", "boxpushing", "pressureplate", "overcooked"}:
        return env._env.unwrapped
    return env


def capture_environment_rng(env: MultiAgentEnv, kind: str) -> Dict[str, Any]:
    """Snapshot persistent reset state without serializing an entire simulator.

    Args:
        env: Training environment after the last complete episode.
        kind: Registered wrapper key.

    Returns:
        A JSON mapping of private generators and, for PressurePlate, the
        permutation that the next in-place shuffle starts from. This also covers
        Overcooked's native player assignment. Deterministic fixtures have no state.
    """
    owner = _environment_owner(env, kind)
    state = {}
    if owner is not env or kind == "pettingzoo":
        # PettingZoo owns both generators on the wrapper. Gym wrappers keep
        # the reset stream on the underlying environment. For either API,
        # sampled actions must resume independently of the next reset seed.
        state["actions"] = env._action_rng.bit_generator.state
    # External environments may have no local generator. Only Gymma's particle
    # environments also draw from an independent legacy RandomState on the world.
    generator = getattr(owner, "np_random", None)
    if isinstance(generator, np.random.Generator):
        state["generator"] = generator.bit_generator.state
    elif isinstance(generator, np.random.RandomState):
        state["legacy"] = _numpy_state(generator.get_state())
    if kind == "gymma" and getattr(owner, "world", None) is not None:
        state["world"] = _numpy_state(owner.world.np_random.get_state())
    if kind == "pressureplate":
        state["order"] = list(owner.agent_order)
    return state


def restore_environment_rng(env: MultiAgentEnv, kind: str, state: Dict[str, Any]) -> None:
    """Install the next reset's streams in the same live simulator objects.

    Args:
        env: Freshly constructed training environment, before its next reset.
        kind: Registered wrapper key.
        state: Environment-specific JSON mapping captured at an episode boundary.

    Returns:
        None. Existing references to generator objects remain valid.

    Raises:
        ValueError: The generator layout, state or agent permutation is invalid.
    """
    owner = _environment_owner(env, kind)
    if not isinstance(state, dict) or state.keys() != capture_environment_rng(env, kind).keys():
        raise ValueError("Incompatible environment random state")
    if "order" in state:
        order = state["order"]
        if (
            not isinstance(order, list)
            or any(type(index) is not int for index in order)
            or sorted(order) != list(range(len(owner.agent_order)))
        ):
            raise ValueError("Invalid PressurePlate agent order")
        owner.agent_order[:] = order
    if "world" in state:
        owner.world.np_random.set_state(_decode_numpy(state["world"]))
    if "legacy" in state:
        owner.np_random.set_state(_decode_numpy(state["legacy"]))
    try:
        if "actions" in state:
            env._action_rng.bit_generator.state = state["actions"]
        if "generator" in state:
            owner.np_random.bit_generator.state = state["generator"]
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        raise ValueError("Invalid environment random state") from error
