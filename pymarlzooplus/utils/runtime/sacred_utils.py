from __future__ import annotations

import importlib.util
import os
import pkgutil
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

if TYPE_CHECKING:
    from importlib.abc import Loader

    from sacred.dependencies import Source


def _find_loader(fullname: str) -> Optional[Loader]:
    """Preserve the removed pkgutil lookup contract using importlib's supported API.

    Sacred 0.8.7 probes optional packages while importing itself. Its handling of
    ``ImportError`` also covers modules cached without a valid ``__spec__``, so
    returning a ModuleSpec or exposing importlib's ValueError changes that behavior.
    This adapter follows CPython 3.13's ``Lib/pkgutil.py:find_loader`` contract,
    without its warning about the removal that has already happened in Python 3.14.

    Args:
        fullname (str): Absolute module name. Looking up a dotted name can import
            its parent package, just as the original pkgutil function did.

    Returns:
        Optional[Loader]: The spec's actual loader, or None for a missing module
            or a namespace spec without a loader. The target module is not executed.

    Raises:
        ImportError: The name is relative, or discovery raises ImportError,
            AttributeError, TypeError, or ValueError. Wrapped errors retain their
            original cause; unrelated finder exceptions propagate unchanged.
    """
    if fullname.startswith("."):
        raise ImportError("Relative module name {!r} not supported".format(fullname))
    try:
        spec = importlib.util.find_spec(fullname)
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        # Sacred intentionally catches ImportError for optional dependency probes.
        message = "Error while finding loader for {!r} ({}: {})"
        raise ImportError(message.format(fullname, type(error), error)) from error
    return spec.loader if spec is not None else None


def prepare_sacred_import() -> None:
    """Restore only the missing API needed by Sacred before its first import.

    This temporary bridge keeps the official Sacred distribution usable after
    Python 3.14 removed ``pkgutil.find_loader``. It does nothing when that attribute
    exists, preserving older Python implementations and any caller-supplied shim.
    Importing this utility alone neither loads Sacred nor changes pkgutil.

    Returns:
        None: If necessary, installs a process-wide pkgutil attribute that remains
            available for later optional-dependency checks. Repeated calls are safe.
            Remove this bridge when the supported Sacred release uses find_spec.
    """
    if not hasattr(pkgutil, "find_loader"):
        pkgutil.find_loader = _find_loader


def merge_runtime_options(config: Dict[str, Any], params: List[str]) -> None:
    """Let Sacred's hook resolve encoder, device, path, evaluation and EOI options.

    Args:
        config: Presets and API settings already merged before experiment creation.
        params: Remaining Sacred arguments, including any CLI updates after "with".

    Returns:
        None. Move only known runtime options into the preset. Keep unknown keys,
        ordinary training settings and named configurations for Sacred to validate.
    """
    if "with" not in params:
        return
    start = params.index("with") + 1
    # Sacred reapplies explicit overrides after the hook. Move the requested
    # count here so it cannot overwrite the effective multiple of batch_size_run.
    options = {"use_cuda", "use_cuda_cnn_modules", "local_results_path", "test_nepisode"}
    if "eoi_mode" in config:
        # Otherwise Sacred reapplies an explicit "auto" after the hook and
        # records a different mode from the learner and checkpoint.
        options.add("eoi_mode")
    env_options = {"centralized_image_encoding", "image_encoder_use_cuda"}.intersection(
        config["env_args"]
    )
    if env_options:
        options.add("env_args")
        options.update(f"env_args.{key}" for key in env_options)
    remaining = []
    for arg in params[start:]:
        name, separator, _ = arg.partition("=")
        if not separator or name.strip() not in options:
            remaining.append(arg)
            continue

        from sacred.arg_parser import get_config_updates

        updates, _ = get_config_updates([arg])
        if "env_args" not in updates:
            config.update(updates)
            continue

        # A grid may supply a whole env_args mapping instead of dotted CLI keys.
        # Extract just the resolved fields in argument order. Leave unrelated
        # settings (including unknown keys) for Sacred's normal validation.
        nested = updates["env_args"]
        if not isinstance(nested, dict) or env_options.isdisjoint(nested):
            remaining.append(arg)
            continue
        for key in env_options.intersection(nested):
            config["env_args"][key] = nested.pop(key)
        if nested:
            remaining.append(f"env_args={nested!r}")

    params[start:] = remaining
    if len(params) == start:
        params.pop()


def record_windows_git_metadata(sources: Iterable[Source]) -> None:
    """Attach repository details without leaving persistent Git pipes open on Windows.

    Sacred's default revision lookup reads a commit object through GitPython's
    long-lived cat-file process. After multiple experiments its finalizer can poll
    a closed Windows handle during interpreter shutdown. Ask Git for the revision
    directly and close each repository before control returns to Sacred.

    Args:
        sources: Source records discovered by the current Sacred experiment.

    Returns:
        None: Populates the usual repository URL, commit and dirty flag in place.
        Files outside a Git working tree retain their source hashes alone.
    """
    from git import InvalidGitRepositoryError, Repo

    # Cache only within this experiment. A later launch can see a new checkout.
    revisions: Dict[str, Optional[Tuple[str, str, bool]]] = {}
    for source in sources:
        directory = os.path.dirname(source.filename)
        if directory not in revisions:
            try:
                with Repo(directory, search_parent_directories=True) as repo:
                    try:
                        url = repo.remote().url
                    except ValueError:
                        url = "git:/" + repo.working_dir
                    commit = repo.git.rev_parse("--verify", "HEAD")
                    revisions[directory] = (url, commit, repo.is_dirty())
            except InvalidGitRepositoryError:
                revisions[directory] = None
        revision = revisions[directory]
        if revision is not None:
            source.repo, source.commit, source.is_dirty = revision
