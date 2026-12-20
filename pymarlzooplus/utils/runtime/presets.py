from __future__ import annotations

import collections.abc
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"


def _read_preset(path: Path) -> Dict[str, Any]:
    """Read one UTF-8 YAML mapping for the launcher or the training process.

    Args:
        path: Default, environment or algorithm YAML file.

    Returns:
        A fresh mapping of configuration keys to scalars, lists or nested settings.

    Raises:
        OSError: The requested preset cannot be opened.
        ValueError: The YAML is malformed or does not define a mapping.
    """
    with open(path, "r", encoding="utf-8") as stream:
        try:
            settings = yaml.load(stream, Loader=yaml.FullLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"{path.name} error: {exc}") from exc
    if not isinstance(settings, dict):
        raise ValueError(f"{path.name} must contain a configuration mapping")
    return settings


def _get_config(params: List[str], arg_name: str, subfolder: str) -> Optional[Dict[str, Any]]:
    """Remove a named selector from params and load its UTF-8 YAML preset.

    Args:
        params (List[str]): Mutable command-line argument list; the matched selector is
            removed.
        arg_name (str): Selector such as ``--config`` or ``--env-config``.
        subfolder (str): Configuration subdirectory, normally ``algs`` or ``envs``.

    Returns:
        Optional[Dict[str, Any]]: Loaded YAML mapping, or None when the named selector is
            absent.

    Raises:
        OSError: A selected preset cannot be opened.
        ValueError: A preset is malformed or an explicit seed is invalid.
    """
    config_name = None
    for index, option in enumerate(params):
        key, separator, name = option.partition("=")
        if key == arg_name:
            if not separator or not name:
                raise ValueError(f"{arg_name} requires a preset name")
            config_name = name
            del params[index]
            break

    if config_name is None:
        return None

    config_dict = _read_preset(CONFIG_ROOT / subfolder / f"{config_name}.yaml")
    if arg_name == "--env-config":
        for param in params:
            key, separator, value = param.replace(" ", "=", 1).partition("=")
            if key == "env_args.seed" and separator:
                # format_params serializes an explicit null as the Python literal None.
                config_dict["env_args"]["seed"] = None if value == "None" else int(value)
                break
    return config_dict


def recursive_dict_update(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """Merge mapping u into d recursively and return the mutated d.

    Nested mappings retain keys omitted by the override. Other values, including
    lists, replace the earlier value rather than being concatenated.

    Args:
        d: Destination containing the settings already loaded.
        u: Higher-priority values from a preset or explicit API overrides.

    Returns:
        The updated destination with the original nested mappings preserved.
    """
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = recursive_dict_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def load_presets(params: List[str]) -> Dict[str, Any]:
    """Load the same base configuration for grid validation and experiment startup.

    Args:
        params: Mutable command arguments. Consume the environment and algorithm
            selectors, leaving Sacred overrides in their original order.

    Returns:
        A fresh configuration with defaults, then environment and algorithm settings.
        Explicit API and command-line overrides are applied separately by the caller.

    Raises:
        OSError: A requested preset cannot be opened.
        ValueError: The algorithm is missing or a preset or seed is invalid.
    """
    config = _read_preset(CONFIG_ROOT / "default.yaml")
    environment = _get_config(params, "--env-config", "envs")
    algorithm = _get_config(params, "--config", "algs")
    if algorithm is None:
        raise ValueError("Select an algorithm with --config, for example --config=qmix")
    if environment is not None:
        # Only the implicit LBF task inherits the default environment arguments.
        # An explicit preset owns its schema, including intentionally absent keys.
        config.pop("env_args", None)
        recursive_dict_update(config, environment)
    return recursive_dict_update(config, algorithm)
