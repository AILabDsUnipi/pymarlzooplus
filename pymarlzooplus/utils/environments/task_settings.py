from __future__ import annotations

import json
from ast import literal_eval
from typing import Any, Dict, List, Optional, Tuple, Union

BackendOptions = Union[str, Dict[str, Any], List[Any], Tuple[Any, ...]]

# Workers may add a live Gymnasium space. It belongs to the running encoder,
# alongside rendering and execution choices that do not define a transition.
_EXECUTION_OPTIONS = {
    "seed",
    "render",
    "render_mode",
    "image_encoder_batch_size",
    "image_encoder_use_cuda",
    "centralized_image_encoding",
    "given_observation_space",
}


def pettingzoo_options(
    options: BackendOptions,
    max_cycles: Optional[int],
    render_mode: Optional[str],
) -> Dict[str, Any]:
    """Resolve the backend settings seen by both the simulator and checkpoints.

    Args:
        options: Literal text, a dictionary, a name/value pair or a sequence of pairs.
        max_cycles: Wrapper horizon overriding any nested backend setting when supplied.
        render_mode: Wrapper display mode overriding any nested value when supplied.

    Returns:
        A fresh mapping from keyword names to simulator-specific values.

    Raises:
        ValueError: The input cannot be parsed as literal options with string names.
    """
    # Sacred may turn a dotted override into lists while leaving the very
    # same value as text in a nested configuration. Both must reach the
    # simulator unchanged. Treat text as data and never execute expressions.
    if isinstance(options, str):
        text = options.strip()
        try:
            options = literal_eval(text) if text else {}
        except (ValueError, SyntaxError) as error:
            raise ValueError("Invalid literal in PettingZoo kwargs") from error

    if isinstance(options, dict):
        pairs = options.items()
    elif isinstance(options, (list, tuple)):
        pairs = [options] if options and isinstance(options[0], str) else options
    else:
        raise ValueError("PettingZoo kwargs must be a dictionary or name/value pairs")

    normalized: Dict[str, Any] = {}
    for pair in pairs:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not isinstance(pair[0], str)
        ):
            raise ValueError("PettingZoo kwargs require (string name, value) pairs")
        normalized[pair[0]] = pair[1]

    if max_cycles is not None:
        normalized["max_cycles"] = max_cycles
    if render_mode is not None:
        normalized["render_mode"] = render_mode
    return normalized


def task_options(env: str, env_args: Dict[str, Any]) -> Dict[str, Any]:
    """Collect simulator settings for both model and replay identity.

    Args:
        env: Environment registry name.
        env_args: Resolved simulator options, potentially including worker objects.

    Returns:
        A JSON-compatible mapping of scenario, reward, horizon, observation and
        dynamics settings. New simulator options participate by default.

    Raises:
        ValueError: Backend options are invalid or contain nonfinite numbers.
        TypeError: A task setting cannot be represented in checkpoint JSON.
    """
    settings = {key: value for key, value in env_args.items() if key not in _EXECUTION_OPTIONS}
    if settings.get("trainable_cnn"):
        # A policy CNN receives pixels and never consumes the frozen encoder.
        settings.pop("image_encoder", None)
    if env == "pettingzoo":
        # Compare actual backend arguments, independent of how Sacred parsed
        # them. Explicit wrapper horizons replace max_cycles even inside kwargs.
        options = pettingzoo_options(settings.get("kwargs", ""), settings.get("time_limit"), None)
        options.pop("render_mode", None)
        settings["kwargs"] = options

    # Tuples in the Python API and lists read back from disk have the same meaning.
    return json.loads(json.dumps(settings, allow_nan=False))
