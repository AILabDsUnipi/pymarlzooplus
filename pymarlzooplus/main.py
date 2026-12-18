from __future__ import annotations

import collections
import inspect
import logging
import os
import random
import sys
from copy import deepcopy
from os.path import abspath, dirname
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch as th
import yaml

from pymarlzooplus.run import resolve_devices, run
from pymarlzooplus.utils.logger_utils import captured_filter, get_logger
from pymarlzooplus.utils.runtime.path_utils import safe_path_component
from pymarlzooplus.utils.runtime.sacred_utils import prepare_sacred_import
from pymarlzooplus.utils.torch_utils import validate_torch_num_threads

if TYPE_CHECKING:
    from sacred.run import Run


logger = get_logger(name="pymarlzooplus")


def generate_seed() -> int:
    """Return an unsigned 32-bit seed derived from operating-system randomness.

    Returns:
        int: an unsigned 32-bit seed derived from operating-system randomness.
    """
    # Generate 16 bytes (128 bits) of cryptographically strong randomness
    secure_bytes = os.urandom(16)
    # Convert those bytes to a (potentially large) integer
    seed_value = int.from_bytes(secure_bytes, byteorder="big")
    # Ensure it's within the 32-bit range (0 <= seed < 2**32)
    return seed_value % (2**32)


def my_main(_run: Run, _config: Dict[str, Any], _log: logging.Logger) -> None:
    """Apply resolved CPU thread limits and the experiment seed before training starts.

    Python, NumPy and PyTorch receive the final resolved seed before runner/model
    construction. This includes Python's random generator used by prioritized replay.

    Args:
        _run (Run): Sacred run containing observers and experiment metadata.
        _config (Dict[str, Any]): Final Sacred configuration, including API/command-line
            overrides, copied before thread-limit validation and seed updates. The
            environment seed takes precedence when present; None generates a new seed.
        _log (logging.Logger): Sacred console logger forwarded unchanged to ``run``.

    Returns:
        None: No value is returned.

    Raises:
        KeyError: A required thread setting is absent from the resolved configuration.
        ValueError: Either PyTorch thread limit is not a positive integer. No runner
            or model is constructed before these configuration checks succeed.
    """

    config = config_copy(_config)
    # Sacred has now applied every override. Configure this process before model
    # construction; spawned environments apply their independent limit themselves.
    for name in ("torch_num_threads", "worker_torch_num_threads"):
        config[name] = validate_torch_num_threads(config[name], name)
    th.set_num_threads(config["torch_num_threads"])

    # Resolve environment-seed precedence before initializing the training RNGs.
    if "seed" in config["env_args"]:
        if config["env_args"]["seed"] is None:
            config["env_args"]["seed"] = generate_seed()
        config["seed"] = config["env_args"]["seed"]
    else:
        if config["seed"] is None:
            config["seed"] = generate_seed()
        config["env_args"]["seed"] = config["seed"]
    # Sacred's earlier seed can differ from the environment override. Replay uses
    # Python's RNG, so reset it alongside NumPy and PyTorch from the final value.
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    th.manual_seed(config["seed"])

    # run the framework
    run(_run, config, _log)


def get_caller_path() -> str:
    """Return the directory of the outermost calling script for result placement.

    Returns:
        str: Directory path containing the outermost calling script.
    """
    frame = inspect.stack()
    return dirname(abspath(frame[-1].filename))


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
        ValueError: A preset is malformed or an explicit seed is invalid.
    """
    config_name = None
    for _i, _v in enumerate(params):
        if _v.split("=")[0] == arg_name:
            config_name = _v.split("=")[1]
            del params[_i]
            break

    if config_name is not None:
        with open(
            os.path.join(
                os.path.dirname(__file__), "config", subfolder, "{}.yaml".format(config_name)
            ),
            "r",
            encoding="utf-8",
        ) as f:
            try:
                config_dict = yaml.load(f, Loader=yaml.FullLoader)
            except yaml.YAMLError as exc:
                raise ValueError(f"{config_name}.yaml error: {exc}") from exc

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
        d (Dict[str, Any]): Nested configuration mapping; u overrides matching entries in
            the destination d.
        u (Dict[str, Any]): Nested configuration mapping; u overrides matching entries in
            the destination d.

    Returns:
        Dict[str, Any]: Merge mapping u into d recursively and return the mutated d.
    """
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = recursive_dict_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def config_copy(config: Dict[str, Any]) -> Any:
    """Recursively copy configuration dictionaries and lists, deep-copying leaves.

    Args:
        config (Dict[str, Any]): Named configuration values passed to the selected
            component; supported keys depend on that component.

    Returns:
        Any: Deep copy of the input configuration value, preserving nested
            mapping/list/scalar structure.
    """
    if isinstance(config, dict):
        return {k: config_copy(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [config_copy(v) for v in config]
    else:
        return deepcopy(config)


def format_params(params_dict: Dict[str, Any]) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """Translate API parameters into Sacred-compatible arguments.

    Args:
        params_dict (Dict[str, Any]): API options containing selectors and optional
            ``env_args`` and ``algo_args`` mappings.

    Returns:
        Tuple[List[str], Optional[Dict[str, Any]]]: Command-line parameters and any external
            configuration mapping selected by the invocation.

    Raises:
        TypeError: An explicit algo_args override is not a dictionary.
    """
    args = []

    for key, value in params_dict.items():
        if key != "env_args" and key != "algo_args" and "env-config" not in key:
            args.append(f"--{key}={value}")

    # Keep the "algo_args" as a dict if exists
    algo_params = None
    if "algo_args" in params_dict:
        if not isinstance(params_dict["algo_args"], dict):
            raise TypeError("algo_args must be a dictionary")
        algo_params = params_dict["algo_args"]

    # Add the "--env-config=..." if exists
    for key, value in params_dict.items():
        if "env-config" in key:
            args.append(f"--{key}={value}")

    # Add the "env_args" if exists
    if "env_args" in params_dict and isinstance(params_dict["env_args"], dict):
        args.append("with")
        for key, value in params_dict["env_args"].items():
            args.append(f"env_args.{key}={value}")

    return args, algo_params


def pymarlzooplus(params: Union[Dict[str, Any], List[str]]) -> None:
    """Run one configured experiment using UTF-8 YAML presets through the API or CLI.

    Leave output capture to Sacred. Its platform default uses Python streams on
    Windows, where the file-descriptor tee can lose training logs, and file
    descriptors on POSIX. Explicit Sacred capture options still take precedence.

    Args:
        params (Union[Dict[str, Any], List[str]]): API parameters or PyMARL/Sacred arguments.
            List selectors are consumed while presets are loaded. Default settings are
            overlaid by environment and algorithm presets, then by API algorithm overrides.
            Sacred applies remaining command-line overrides and calls ``my_main``. Result
            directories use local_results_path. Only directory components are
            encoded for cross-platform filenames; configuration labels remain unchanged.
            When the source and results are on different Windows drives, Sacred
            stores a local snapshot of the experiment sources beside the run.

    Returns:
        None: No value is returned.

    Raises:
        RuntimeError: Wraps an experiment setup or execution exception while
            preserving its original cause.
    """
    try:
        # Sacred probes optional packages during import; prepare its compatibility
        # bridge first, and keep experiment dependencies local to API invocation.
        prepare_sacred_import()
        from sacred import Experiment
        from sacred.observers import FileStorageObserver

        algo_params = None
        if isinstance(params, dict):
            params, algo_params = format_params(params)
            params = ["pymarlzooplus/main.py"] + params[:]

        # Get the defaults from default.yaml
        with open(
            os.path.join(os.path.dirname(__file__), "config", "default.yaml"),
            "r",
            encoding="utf-8",
        ) as f:
            try:
                config_dict = yaml.load(f, Loader=yaml.FullLoader)
            except yaml.YAMLError as exc:
                raise ValueError(f"default.yaml error: {exc}") from exc

        # Load algorithm and env base configs
        env_config = _get_config(params, "--env-config", "envs")
        alg_config = _get_config(params, "--config", "algs")
        # Omitted environment selectors use the bundled LBF defaults. Explicit
        # presets own their argument schema, including any intentionally absent keys.
        if env_config is not None:
            config_dict.pop("env_args", None)
            config_dict = recursive_dict_update(config_dict, env_config)
        if alg_config is None:
            raise ValueError("Select an algorithm with --config, for example --config=qmix")
        config_dict = recursive_dict_update(config_dict, alg_config)
        if algo_params is not None:
            # Apply explicit API algorithm settings after the two presets.
            config_dict = recursive_dict_update(config_dict, algo_params)

        # Sacred reapplies explicit command-line values after config hooks. Resolve
        # conflicts and explicit randomization before those values become immutable.
        seed_flags = {}
        for index, option in enumerate(params):
            key, separator, value = option.replace(" ", "=", 1).partition("=")
            if separator and key in ("seed", "env_args.seed"):
                seed_flags[index] = (key, None if value == "None" else int(value))
        if seed_flags:
            overrides = dict(seed_flags.values())
            seed = overrides.get(
                "env_args.seed", config_dict["env_args"].get("seed", overrides.get("seed"))
            )
            if seed is None:
                seed = generate_seed()
            if "env_args.seed" in overrides:
                config_dict["env_args"]["seed"] = seed
            for index, (key, _) in seed_flags.items():
                params[index] = f"{key}={seed}"

        # Sacred reapplies CLI overrides after config hooks. Merge device and output
        # options into the preset first so the hook can record their effective values.
        from pymarlzooplus.utils.runtime.sacred_utils import merge_runtime_options

        merge_runtime_options(config_dict, params)
        caller = get_caller_path()

        # Create a fresh Sacred experiment
        ex = Experiment("pymarlzooplus", save_git_info=os.name != "nt")
        if os.name == "nt" and ex.sources:
            from pymarlzooplus.utils.runtime.sacred_utils import record_windows_git_metadata

            record_windows_git_metadata(ex.sources)
        ex.logger = logger
        ex.captured_out_filter = captured_filter

        # now add all the config to sacred
        ex.add_config(config_dict)

        @ex.config_hook
        def resolve_run(
            config: Dict[str, Any], command_name: str, logger: logging.Logger
        ) -> Dict[str, Any]:
            """Resolve seeds, devices and the observer directory from final settings.

            Args:
                config: Sacred's merged copy of the experiment configuration.
                command_name: Command selected by Sacred.
                logger: Experiment logger used to report device fallbacks.

            Returns:
                Effective settings for both the stored configuration and training.
                An explicit environment seed takes precedence over the experiment seed.
            """
            env_args = config["env_args"]
            seed = env_args.get("seed", config.get("seed"))
            if seed is None:
                seed = generate_seed()
            resolve_devices(config, logger)

            # Local search children can run a main.py outside the launch directory.
            # Attach the observer after overrides so logging and plotting agree.
            base = os.getcwd() if config["search_id"] else caller
            requested = os.path.expanduser(config["local_results_path"])
            root = os.path.abspath(os.path.join(base, requested))
            sacred_root = config["search_sacred_path"] or os.path.join(root, "sacred")
            map_name = env_args["map_name"] if "map_name" in env_args else env_args["key"]
            file_obs_path = os.path.join(
                sacred_root,
                safe_path_component(str(config["name"])),
                safe_path_component(str(map_name)),
            )
            # A relative source path cannot span Windows drives or UNC shares.
            source_drive = os.path.splitdrive(os.path.abspath(__file__))[0]
            results_drive = os.path.splitdrive(file_obs_path)[0]
            copy_sources = os.path.normcase(source_drive) != os.path.normcase(results_drive)
            ex.observers = [FileStorageObserver(file_obs_path, copy_sources=copy_sources)]

            env_updates = {"seed": seed}
            if "image_encoder_use_cuda" in env_args:
                env_updates["image_encoder_use_cuda"] = env_args["image_encoder_use_cuda"]
            return {
                "seed": seed,
                "env_args": env_updates,
                "local_results_path": root,
                "use_cuda": config["use_cuda"],
                "use_cuda_cnn_modules": config["use_cuda_cnn_modules"],
            }

        # Define the main function to run
        # Sacred injects the finalized configuration and logger into my_main;
        # the rest of the framework receives ordinary dictionaries and namespaces.
        ex.main(my_main)

        # Run it
        ex.run_commandline(params)

    except Exception as e:
        raise RuntimeError(f"pymarlzooplus failed with error:\n{e}") from e


if __name__ == "__main__":
    _params = deepcopy(sys.argv)
    pymarlzooplus(_params)
