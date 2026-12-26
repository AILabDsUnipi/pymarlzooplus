from __future__ import annotations

import ast
import logging
import os
import random
import shlex
import signal
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

if os.name == "nt":
    import _winapi
    import ctypes
    import msvcrt
    from ctypes import wintypes

import click
import yaml

# Direct execution sets the import root to the package directory. Resolve the
# shared preset loader and validators from the same checkout as this script.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from pymarlzooplus.utils.runtime.config_utils import (
    resolve_image_encoding,
    validate_algorithm_config,
    validate_replay_config,
)
from pymarlzooplus.utils.runtime.presets import load_presets

if TYPE_CHECKING:
    from click import Context
    from click.utils import LazyFile


MAIN_PY_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "main.py")
_SHUTDOWN_TIMEOUT = 5.0  # Seconds allowed for interrupted training processes to exit.


@dataclass
class SearchContext:
    """Share prepared search inputs explicitly between the Click commands.

    Args:
        combinations: Ordered argument bundles, including hypergroup and seed overrides.
        config: Loaded YAML mapping containing grids and optional plotting settings.
        plot: Whether locally should produce aggregate plots after every experiment succeeds.
        yes: Whether locally should omit its interactive launch confirmation.

    Attributes:
        combinations: Each entry describes one experiment; single indexes this list only.
        config: Original heterogeneous configuration, owned by this CLI invocation.
        plot: Plotting preference shared with the locally command.
        yes: Confirmation preference shared with the locally command.
    """

    combinations: List[List[str]]
    config: Dict[str, Any]
    plot: bool
    yes: bool


def _default_cpus() -> int:
    """Reserve one logical CPU when possible while permitting single-core machines.

    Returns:
        int: At least one concurrent experiment. os.cpu_count may return None when
            the operating system cannot determine the count, which also selects one.
    """
    return max(1, (os.cpu_count() or 1) - 1)


def _search_seeds(config: Dict[str, Any], cli_count: Optional[int]) -> Sequence[int]:
    """Resolve the repetitions shared by every setting in a search.

    Args:
        config: Search YAML with an optional top-level seeds count or list.
        cli_count: Explicit --seeds count, or None when the option was omitted.

    Returns:
        The requested seed order before shuffling. Counts expand from zero,
        defaulting to three repetitions if neither source supplied seeds.

    Raises:
        click.BadParameter: Both sources supplied seeds, the list repeats a
            seed, or a seed falls outside NumPy's unsigned 32-bit range.
    """
    if "seeds" in config and cli_count is not None:
        raise click.BadParameter(
            "Specify seeds once, in YAML or via --seeds.", param_hint="--seeds"
        )
    spec = config.get("seeds", 3 if cli_count is None else cli_count)
    if type(spec) is int and 1 <= spec <= 2**32:
        return range(spec)
    if not isinstance(spec, list) or not spec:
        raise click.BadParameter(
            "Expected a positive count or a nonempty list of integers.", param_hint="seeds"
        )
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in spec):
        raise click.BadParameter(
            "Each seed must be an integer from 0 to 4294967295.", param_hint="seeds"
        )
    if len(set(spec)) != len(spec):
        raise click.BadParameter("Duplicate seeds would repeat an experiment.", param_hint="seeds")
    return spec


def _grid_option(key: str, value: Any) -> str:
    """Format one grid option while reserving seed selection for repetitions.

    Args:
        key: Algorithm, environment or training setting from either grid.
        value: YAML value for this setting, including structured environment options.

    Returns:
        A single argument consumed by the experiment launcher.

    Raises:
        click.BadParameter: A grid setting would override the selected run seed.
    """
    if key in ("seed", "seeds", "env_args.seed") or (
        key == "env_args" and isinstance(value, dict) and "seed" in value
    ):
        raise click.BadParameter(
            "Move seed values out of the grid and into top-level seeds.", param_hint=key
        )
    return f"{key}={value}"


def _exclusion_rules(config: Dict[str, Any], grid_keys: Set[str]) -> List[Dict[str, Any]]:
    """Validate every rule before matching any candidate settings.

    Args:
        config: Search YAML with an optional list of parameter-to-value mappings.
        grid_keys: Names explicitly declared in the shared grid or any group.
            A key can be valid even when it is absent from some architectures.

    Returns:
        The rules in YAML order, or an empty list when filtering is disabled.

    Raises:
        click.BadParameter: A rule is malformed or names a key outside the grid.
    """
    rules = config.get("exclude")
    if rules is None:
        return []
    if not isinstance(rules, list):
        raise click.BadParameter("Expected a list of mappings or null.", param_hint="exclude")
    for index, rule in enumerate(rules):
        hint = f"exclude[{index}]"
        # An empty condition would match every setting and erase the whole search.
        if not isinstance(rule, dict) or not rule:
            raise click.BadParameter("Expected a nonempty parameter mapping.", param_hint=hint)
        for key in rule:
            if not isinstance(key, str) or key not in grid_keys:
                raise click.BadParameter(
                    f"Unknown grid parameter {key!r}. Use a key from grid-search or "
                    "grid-search-groups.",
                    param_hint=hint,
                )
    return rules


def _is_excluded(setting: Dict[str, Any], rules: Sequence[Dict[str, Any]]) -> bool:
    """Match any complete rule against one setting's original YAML values.

    Args:
        setting: Explicit shared and grouped parameters before seed expansion.
        rules: Validated partial mappings of parameter names to required values.

    Returns:
        True when all keys in at least one rule are present and equal. An absent
        parameter differs from an explicit null. Compare booleans separately
        because Python otherwise equates False with 0 and True with 1.
    """
    return any(
        all(
            key in setting
            and isinstance(setting[key], bool) == isinstance(value, bool)
            and setting[key] == value
            for key, value in rule.items()
        )
        for rule in rules
    )


def _compute_combinations(
    config: Dict[str, Any],
    shuffle: bool,
    seeds: Optional[int] = None,
) -> List[List[str]]:
    """Build command-line combinations for independent grids, groups, and seeds.

    Each group contributes one inseparable option bundle. Remove excluded settings
    before assigning consecutive hypergroup labels and expanding seeds. Both CLI
    modes validate and index the same remaining runs, optionally shuffled with
    the fixed seed 1337 for reproducibility.

    Args:
        config: Search YAML with shared options, grouped alternatives and optional
            exclusion rules and seeds.
        shuffle: Whether to randomize the order of generated experiment combinations.
        seeds: Explicit CLI repetition count, or None to use YAML seeds or the default.

    Returns:
        One list of command arguments per retained setting and seed.

    Raises:
        click.BadParameter: An exclusion rule or seed selection is invalid.
    """
    repetitions = _search_seeds(config, seeds)
    grid = config["grid-search"]

    # Pair each YAML choice with its arguments. Match the original values and
    # share the formatted strings across all settings that use the same choice.
    dimensions = []
    preview = []
    for key, values in grid.items():
        if not isinstance(values, list):
            values = [values]
        flags = [_grid_option(key, value) for value in values]
        dimensions.append([({key: value}, (flag,)) for value, flag in zip(values, flags)])
        preview.append(str(flags))

    # All options in a group vary together along one dimension, regardless of
    # how many mappings the group contains.
    groups = []
    bundles = []
    for entries in config["grid-search-groups"].values():
        group = {}
        for entry in entries:
            group.update(entry)
        groups.append(group)
        bundles.append(tuple(_grid_option(key, value) for key, value in group.items()))
    if groups:
        dimensions.append(list(zip(groups, bundles)))
        preview.append(str(bundles))

    rules = _exclusion_rules(config, set(grid).union(*groups))
    click.echo("Found following combinations: ")
    click.echo(click.style(" X ", fg="red", bold=True).join(preview))

    retained = []
    excluded = 0
    candidates = product(*dimensions) if dimensions else ()
    for parts in candidates:
        if rules:
            # The last override of a key wins as in _validate_combinations.
            setting = {key: value for values, _ in parts for key, value in values.items()}
            if _is_excluded(setting, rules):
                excluded += 1
                continue
        # Preserve argument order and duplicate selectors for preset validation.
        arguments = [arg for _, bundle in parts for arg in bundle]
        retained.append([f"hypergroup=hp_grp_{len(retained)}", *arguments])

    if rules:
        click.echo(f"Excluded {excluded} settings ({excluded * len(repetitions)} runs).")
    configs = [[*setting, f"seed={seed}"] for setting in retained for seed in repetitions]

    if shuffle:
        random.Random(1337).shuffle(configs)

    return configs


def _apply_overrides(
    config: Dict[str, Any],
    overrides: Dict[str, Any],
    prefix: str = "",
) -> List[str]:
    """Apply declared training settings and collect unsupported keys in a single pass.

    Args:
        config: Private copy of a merged preset or one of its nested mappings.
        overrides: Parsed command values, including dotted paths and YAML mappings.
        prefix: Parent path for reporting nested errors.

    Returns:
        Fully qualified unknown keys. Existing fields are updated in place so the
        algorithm checks see the complete candidate configuration.
    """
    unknown = []
    for key, value in overrides.items():
        field, dot, child = key.partition(".")
        if field not in config:
            unknown.append(prefix + key)
        elif dot or isinstance(value, dict):
            if not isinstance(config[field], dict):
                unknown.append(prefix + key)
                continue
            nested = {child: value} if dot else value
            unknown.extend(_apply_overrides(config[field], nested, prefix + field + "."))
        else:
            config[field] = value
    return unknown


def _validate_combinations(combinations: Sequence[Sequence[str]]) -> None:
    """Check each distinct setting before the launcher can start training processes.

    Args:
        combinations: Expanded grid with the generated hypergroup first and seed last.

    Returns:
        None. Resolve encoder sharing on each private copy after overrides.
        Preserve the original arguments and launch order so each training process
        resolves and records the same effective setting from its own inputs.

    Raises:
        click.BadParameter: A selector, override path or training setting is invalid.
            The diagnostic identifies the first affected command and its presets.
    """
    presets: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    checked = set()
    for index, combination in enumerate(combinations):
        # The launcher owns the hypergroup and seed. Repetitions have the same schema
        # and component contracts, even when shuffling separates them in the grid.
        setting = tuple(combination[1:-1])
        if setting in checked:
            continue
        checked.add(setting)
        selectors = tuple(arg for arg in setting if arg.startswith(("--config=", "--env-config=")))
        try:
            if selectors not in presets:
                remaining = list(selectors)
                presets[selectors] = load_presets(remaining)
                if remaining:
                    raise ValueError(f"Duplicate preset selector {remaining[0]}")
            config = deepcopy(presets[selectors])
            overrides = {}
            for argument in setting:
                if argument.startswith("--"):
                    continue
                key, _, value = argument.partition("=")
                key, value = key.strip(), value.strip()
                # Follow Sacred's literal parsing while keeping training dependencies
                # out of the launcher. Only the first '=' separates the key and value.
                try:
                    overrides[key] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    overrides[key] = value
            unknown = _apply_overrides(config, overrides)
            if unknown:
                raise ValueError("Unsupported settings: " + ", ".join(sorted(unknown)))
            args = SimpleNamespace(**config)
            resolve_image_encoding(args.env_args, args.batch_size_run, logging.getLogger(__name__))
            validate_algorithm_config(args)
            validate_replay_config(args)
        except (OSError, ValueError, AssertionError, AttributeError, TypeError) as error:
            context = f"Combination {index}"
            if selectors:
                context += f" ({' '.join(selectors)})"
            raise click.BadParameter(f"{context}: {error}", param_hint="--config") from error


def _build_command(combination: Sequence[str]) -> List[str]:
    """Build training argv without reinterpreting spaces, quotes or shell metacharacters.

    Args:
        combination: Configuration flags and Sacred overrides for one experiment.

    Returns:
        List[str]: The current Python executable, main.py, configuration flags, the
            Sacred 'with' delimiter, and overrides. Each input remains one argument.
    """
    options = [argument for argument in combination if argument.startswith("--")]
    overrides = [argument for argument in combination if not argument.startswith("--")]
    return [sys.executable, MAIN_PY_PATH, *options, "with", *overrides]


if os.name == "nt":
    # Keep search.py usable as a standalone script. Popen closes the primary thread
    # handle, so use the same Windows creation API directly to retain it until resume.
    _CREATE_SUSPENDED = 0x00000004
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    class _JobLimits(ctypes.Structure):
        """Match JOBOBJECT_EXTENDED_LIMIT_INFORMATION with pointer-sized fields.

        Attributes:
            limit_flags: Only KILL_ON_JOB_CLOSE is enabled. The other fields model
                the native structure's layout and retain their zero defaults.
        """

        # The basic limits are followed by six 64-bit IO_COUNTERS and four SIZE_T
        # memory limits. Native alignment must match both 32- and 64-bit interpreters.
        _fields_ = [
            ("process_time", ctypes.c_longlong),
            ("job_time", ctypes.c_longlong),
            ("limit_flags", wintypes.DWORD),
            ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t),
            ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority_class", wintypes.DWORD),
            ("scheduling_class", wintypes.DWORD),
            ("io_counters", ctypes.c_ulonglong * 6),
            ("memory_limits", ctypes.c_size_t * 4),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.POINTER(_JobLimits),
        wintypes.DWORD,
    ]
    _kernel.SetInformationJobObject.restype = wintypes.BOOL
    _kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel.ResumeThread.argtypes = [wintypes.HANDLE]
    _kernel.ResumeThread.restype = wintypes.DWORD

    def _redirect_output(stream: IO, handles: ExitStack) -> subprocess.STARTUPINFO:
        """Duplicate standard handles for one redirected child without sharing the job.

        Args:
            stream: Caller-owned open file receiving both stdout and stderr.
            handles: Startup cleanup stack that closes temporary inheritable duplicates.

        Returns:
            subprocess.STARTUPINFO: Explicit handle list restricted to shared streams.

        Raises:
            OSError: A standard handle could not be duplicated.
        """
        owner = _winapi.GetCurrentProcess()
        inherited = []

        def duplicate(handle: int) -> int:
            """Make one temporary inheritable copy while retaining caller ownership.

            Args:
                handle: Native file or console handle of the launching process.

            Returns:
                int: Windows handle valid through the upcoming CreateProcess call.
            """
            copy = _winapi.DuplicateHandle(
                owner,
                handle,
                owner,
                0,
                True,
                _winapi.DUPLICATE_SAME_ACCESS,
            )
            handles.callback(_winapi.CloseHandle, copy)
            # As in subprocess.Popen, special console handles cannot appear in the
            # explicit inheritance list. Windows supplies them via the console.
            if copy & 3 != 3 or _winapi.GetFileType(copy) != _winapi.FILE_TYPE_CHAR:
                inherited.append(copy)
            return copy

        output = duplicate(msvcrt.get_osfhandle(stream.fileno()))
        stdin = _winapi.GetStdHandle(_winapi.STD_INPUT_HANDLE)
        return subprocess.STARTUPINFO(
            dwFlags=_winapi.STARTF_USESTDHANDLES,
            hStdInput=duplicate(stdin) if stdin is not None else None,
            hStdOutput=output,
            hStdError=output,
            lpAttributeList={"handle_list": inherited},
        )

    class _Experiment:
        """Own one Windows training process and every worker it starts.

        Args:
            command: Executable followed by the unquoted training arguments.
            cwd: Optional working directory for the command.
            env: Optional complete environment for the command.
            stdout: Optional caller-owned file for both output streams.

        Attributes:
            _job: Private, non-inheritable Windows job handle for this process tree.
            _process: Direct child handle retained until its exit status is collected.
            _status: Cached exit code, or None until it is successfully collected.
            _closed: True once handle release has begun, including on cleanup errors.
        """

        def __init__(
            self,
            command: Sequence[str],
            *,
            cwd: Optional[Union[str, os.PathLike]] = None,
            env: Optional[Dict[str, str]] = None,
            stdout: Optional[IO] = None,
        ) -> None:
            """Start a suspended process so no child can escape the job during setup.

            Args:
                command: Argument vector, including the selected Python executable.
                cwd: Child working directory, defaulting to the current directory.
                env: Child environment, inherited when omitted.
                stdout: Open file to receive stdout and stderr, inherited when omitted.

            Returns:
                None: The process starts running only after assignment succeeds.

            Raises:
                OSError: Creation, job assignment or resumption failed. A suspended
                    child is terminated and all partially acquired handles are closed.
            """
            self._closed: bool = False
            self._status: Optional[int] = None
            arguments = subprocess.list2cmdline(command)
            directory = os.fsdecode(cwd) if cwd is not None else None
            sys.audit("subprocess.Popen", None, arguments, directory, env)
            self._job: int = _kernel.CreateJobObjectW(None, None)
            if not self._job:
                raise ctypes.WinError(ctypes.get_last_error())
            with ExitStack() as rollback:
                rollback.callback(_winapi.CloseHandle, self._job)
                # The launcher owns the only job handle. Windows therefore also
                # stops training and workers if the launcher itself is killed.
                limits = _JobLimits(limit_flags=_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
                if not _kernel.SetInformationJobObject(
                    self._job,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    ctypes.byref(limits),
                    ctypes.sizeof(limits),
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                with ExitStack() as streams:
                    startup = subprocess.STARTUPINFO()
                    if stdout is not None:
                        startup = _redirect_output(stdout, streams)
                    self._process: int
                    self._process, thread, _, _ = _winapi.CreateProcess(
                        None,
                        arguments,
                        None,
                        None,
                        bool(startup.lpAttributeList["handle_list"]),
                        _CREATE_SUSPENDED,
                        env,
                        directory,
                        startup,
                    )
                rollback.callback(_winapi.CloseHandle, self._process)
                rollback.callback(_winapi.TerminateProcess, self._process, 1)
                try:
                    if not _kernel.AssignProcessToJobObject(self._job, self._process):
                        raise ctypes.WinError(ctypes.get_last_error())
                    if _kernel.ResumeThread(thread) == 0xFFFFFFFF:
                        raise ctypes.WinError(ctypes.get_last_error())
                finally:
                    _winapi.CloseHandle(thread)
                rollback.pop_all()

        def poll(self) -> Optional[int]:
            """Check completion without waiting for a running experiment.

            Returns:
                Optional[int]: Original child exit code once stopped, otherwise None.
                    Reap any remaining workers when their training process exits.
            """
            if not self._closed:
                if _winapi.WaitForSingleObject(self._process, 0) == _winapi.WAIT_OBJECT_0:
                    self.close()
            return self._status

        def close(self) -> None:
            """Terminate this job's remaining processes and release both owned handles.

            Returns:
                None: Repeated cleanup preserves the collected exit code.

            Raises:
                OSError: Windows could not terminate the job or read the exit status.
                TimeoutError: The direct child did not exit within the shutdown budget.
            """
            if self._closed:
                return
            self._closed = True
            try:
                _winapi.CloseHandle(self._job)
                timeout_ms = int(_SHUTDOWN_TIMEOUT * 1000)
                if _winapi.WaitForSingleObject(self._process, timeout_ms) != _winapi.WAIT_OBJECT_0:
                    raise TimeoutError("Windows training process did not stop in time")
                self._status = _winapi.GetExitCodeProcess(self._process)
            finally:
                _winapi.CloseHandle(self._process)

else:
    _Experiment = subprocess.Popen


def _start_process(command: Sequence[str]) -> _Experiment:
    """Start an experiment in its own operating-system process group or Windows job.

    Args:
        command: Executable and unquoted arguments, passed without a shell.

    Returns:
        _Experiment: A directly owned process with a nonblocking exit-status check.

    Raises:
        OSError: The command could not start or its process tree could not be isolated.
    """
    if os.name == "nt":
        return _Experiment(command)
    return subprocess.Popen(list(command), shell=False, start_new_session=True)


def _stop_processes(processes: Sequence[_Experiment]) -> None:
    """Stop owned experiments and their workers, then reap every direct child.

    Args:
        processes: Processes started by this launcher that remain registered as active.

    Returns:
        None: POSIX process groups receive SIGTERM and then SIGKILL after a shared grace
            period. Windows stops the private job for each experiment, including workers.

    Raises:
        OSError: The operating system refuses process cleanup.
        TimeoutError: A Windows process did not stop within the shutdown budget.
        subprocess.TimeoutExpired: A child remains unreaped even after forced termination.
    """
    if not processes:
        return
    if os.name == "nt":
        # Attempt every cleanup even if Windows reports an error for one job.
        with ExitStack() as cleanup:
            for process in processes:
                cleanup.callback(process.close)
        return

    # Each experiment has its own session/process group, so signals cannot reach
    # another search or the invoking terminal. Signal all groups before waiting.
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass  # The process group already exited between polling and signaling.
    deadline = time.monotonic() + _SHUTDOWN_TIMEOUT
    try:
        for process in processes:
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                break
    finally:
        # A parent may exit before its environment workers. Kill the group even if
        # the parent's return code is available, then collect each direct child.
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for process in processes:
            process.wait(timeout=_SHUTDOWN_TIMEOUT)


def _run_commands(commands: Sequence[Sequence[str]], cpus: int) -> List[int]:
    """Run a bounded number of experiments while retaining ownership of their processes.

    Args:
        commands: Argument vectors in search order; subprocesses inherit stdout and stderr.
        cpus: Positive maximum number of concurrent experiments, independent of each
            experiment's parallel environment count and PyTorch thread settings.

    Returns:
        List[int]: Exit statuses in input order. Nonzero exits do not prevent the remaining
            combinations from running; the calling CLI reports the complete failure list.

    Raises:
        ValueError: cpus is not a positive integer.
        click.ClickException: A process cannot start; already-started experiments are stopped.
        KeyboardInterrupt: The user interrupts the search; active experiments are stopped.
    """
    if isinstance(cpus, bool) or not isinstance(cpus, int) or cpus < 1:
        raise ValueError("cpus must be a positive integer")
    active: Dict[int, _Experiment] = {}
    statuses = [0] * len(commands)
    next_index = 0
    try:
        while next_index < len(commands) or active:
            while next_index < len(commands) and len(active) < cpus:
                try:
                    active[next_index] = _start_process(commands[next_index])
                except OSError as error:
                    raise click.ClickException(
                        f"Cannot start combination {next_index}: {error}"
                    ) from error
                next_index += 1
            for index, process in list(active.items()):
                status = process.poll()
                if status is not None:
                    statuses[index] = status
                    del active[index]
            if active:
                time.sleep(0.05)
    finally:
        _stop_processes(list(active.values()))
    return statuses


def work(cmd: Sequence[str]) -> int:
    """Run one argument vector with the same cleanup contract as a local search.

    Args:
        cmd: Executable and individual arguments, without shell quoting or string splitting.

    Returns:
        int: Subprocess exit status; zero indicates successful completion.

    Raises:
        click.ClickException: The subprocess cannot start.
        KeyboardInterrupt: Interrupted execution, after the owned process is stopped.
    """
    return _run_commands([cmd], cpus=1)[0]


@click.group()
def cli() -> None:
    """Expose the root Click command group for hyperparameter searches.

    Returns:
        None: No value is returned.
    """
    pass


@cli.group()
@click.option("--config", type=click.File(lazy=True, encoding="utf-8"), default="config.yaml")
@click.option("--shuffle/--no-shuffle", default=True)
@click.option("--yes", is_flag=True, default=False, help="Skip confirmation prompt")
@click.option(
    "--seeds",
    type=click.IntRange(min=1),
    default=None,
    help="Run seeds 0 through N-1. Omit when using YAML seeds. Defaults to 3 repetitions.",
)
@click.option("--plot/--no-plot", default=True, help="Whether to plot results after running")
@click.pass_context
def run(
    ctx: Context,
    config: LazyFile,
    shuffle: bool,
    seeds: Optional[int],
    plot: bool,
    yes: bool,
) -> None:
    """Load the search YAML and validate the grid before dispatching either command.

    Args:
        ctx (Context): Click invocation context shared with the selected subcommand.
        config (LazyFile): UTF-8 YAML file opened only when the validated command reads it.
            The read context closes owned files immediately while preserving stdin.
        shuffle (bool): Whether to randomize the order of generated experiment combinations.
        seeds: Explicit CLI repetition count, or None to use YAML seeds or the default.
        plot (bool): Whether locally should generate plots after a successful search.
        yes (bool): Whether to run the selected experiment commands without the interactive
            prompt.

    Returns:
        None: Stores an explicitly typed SearchContext for the selected subcommand.

    Raises:
        click.BadParameter: Invalid YAML, grid mappings, exclusions, seeds, preset
            selectors or incompatible training settings in the remaining grid.
        click.ClickException: The grid produces no experiments.
    """
    try:
        # Delay opening until option validation succeeds, and close immediately after
        # reading. A later subcommand error must not retain an open file in its traceback.
        with config as stream:
            settings = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise click.BadParameter(str(error), param_hint="--config") from error
    if not isinstance(settings, dict) or any(
        not isinstance(settings.get(key), dict) for key in ("grid-search", "grid-search-groups")
    ):
        raise click.BadParameter(
            "Expected 'grid-search' and 'grid-search-groups' mappings.",
            param_hint="--config",
        )
    combos = _compute_combinations(settings, shuffle, seeds)
    if len(combos) == 0:
        raise click.ClickException("No valid combinations. Aborted!")
    _validate_combinations(combos)
    ctx.obj = SearchContext(combos, settings, plot, yes)


@run.command()
@click.option(
    "--cpus",
    type=click.IntRange(min=1),
    default=_default_cpus,
    show_default=True,
    help="How many processes to run in parallel",
)
@click.pass_obj
def locally(obj: SearchContext, cpus: int) -> None:
    """Execute the prepared search with bounded concurrency and explicit process ownership.

    Args:
        obj (SearchContext): Prepared combinations, YAML settings and CLI preferences.
        cpus (int): Maximum number of concurrent training subprocesses. After the subprocesses
            return, optional aggregate plots are generated from the configured Sacred
            directories. Each distinct results root gets its own plots. Plotting failures
            are reported separately.

    Returns:
        None: Prints exit statuses and optionally plots results after all runs succeed.

    Raises:
        click.ClickException: Launching fails or one or more experiments exit unsuccessfully.
        click.Abort: The user declines confirmation or interrupts the search.
    """
    config = obj.config
    # A new local invocation can reuse hypergroup numbers from previous grids.
    # Persist its identity in Sacred so concurrent and historical runs stay separate.
    search_id = "search_" + uuid.uuid4().hex
    click.echo(f"Search ID: {search_id}")
    plot_config = config.get("plotting") if obj.plot else None
    plot_inputs: Dict[str, List[str]] = {}
    commands = []
    for combo in obj.combinations:
        overrides = [*combo, f"search_id={search_id}"]
        if plot_config is not None:
            options = dict(argument.split("=", 1) for argument in combo)
            # A grid override controls where that experiment writes. Otherwise the
            # plotting preset supplies the shared directory, even outside the checkout.
            if "local_results_path" in options:
                target = os.path.join(options["local_results_path"], "sacred")
            else:
                target = plot_config.get("base_sacred_path", os.path.join("results", "sacred"))
            sacred_root = os.path.abspath(os.path.expanduser(target))
            overrides.append(f"search_sacred_path={sacred_root}")
            algorithms = plot_inputs.setdefault(sacred_root, [])
            if "--config" in options and options["--config"] not in algorithms:
                algorithms.append(options["--config"])
        commands.append(_build_command(overrides))
    if not obj.yes:
        click.confirm(
            f"There are {click.style(str(len(commands)), fg='red')} combinations of configurations "
            "(taking into account the number of seeds). "
            f"Up to {cpus} will run in parallel. "
            "Continue?",
            abort=True,
        )
    statuses = _run_commands(commands, cpus)
    click.echo(f"Experiment exit codes: {statuses}")
    failures = [f"{index} (exit {status})" for index, status in enumerate(statuses) if status != 0]
    if failures:
        raise click.ClickException("Failed combinations: " + ", ".join(failures))

    if plot_config is not None:
        print("\nHyperparameter search finished. Triggering plots...")
        try:
            # Plotting dependencies are unnecessary for command generation or --no-plot.
            from pymarlzooplus.utils.plotting.plot_utils import plot_multiple_experiment_results
            from pymarlzooplus.utils.runtime.path_utils import safe_path_component

            base_save_path = os.path.expanduser(plot_config["base_save_path"])
            env_name = plot_config["env_name"]
            environment_dir = safe_path_component(str(env_name))
            legend_map = plot_config.get("algorithm_legend_map", {})
            # Keep the YAML algorithm order stable when launch order is shuffled.
            configured = config["grid-search"].get("--config", [])
            order = configured if isinstance(configured, list) else [configured]
            if not order:
                order = [
                    options["--config"]
                    for group in config["grid-search-groups"].values()
                    for options in group
                    if "--config" in options
                ]
            for index, base_sacred_path in enumerate(sorted(plot_inputs), 1):
                algorithms = plot_inputs[base_sacred_path]
                if not algorithms:
                    raise click.ClickException("Auto-plotting requires --config in the grid")
                algorithms.sort(key=lambda name: order.index(name) if name in order else len(order))
                paths_to_results = [
                    os.path.join(base_sacred_path, safe_path_component(name), environment_dir)
                    for name in algorithms
                ]
                path_to_save = os.path.join(base_save_path, environment_dir)
                if len(plot_inputs) > 1:
                    # Distinct output roots must not overwrite each other's plots.
                    path_to_save = os.path.join(path_to_save, f"root_{index}")
                os.makedirs(path_to_save, exist_ok=True)
                plot_multiple_experiment_results(
                    paths_to_results=paths_to_results,
                    algo_names=[legend_map.get(name, name.upper()) for name in algorithms],
                    env_name=env_name,
                    path_to_save=path_to_save,
                    plot_train=plot_config.get("plot_train", False),
                    plot_legend_bool=plot_config.get("plot_legend_bool", False),
                    search_id=search_id,
                )
                print(f"\nSuccessfully generated plots and saved to: {path_to_save}")

        except click.ClickException:
            raise
        except Exception as exc:
            raise click.ClickException(f"Plotting failed: {exc}") from exc
    else:
        print("\nHyperparameter search finished. Plotting is disabled or not configured.")


@run.command()
@click.argument(
    "index",
    type=click.IntRange(min=0),
)
@click.pass_obj
def single(obj: SearchContext, index: int) -> None:
    """Execute exactly one entry from the same ordered grid used by locally.

    Args:
        obj (SearchContext): Prepared combinations and search preferences supplied by run.
        index (int): Nonnegative position in the expanded, optionally shuffled grid.

    Returns:
        None: Prints the command and completes only if the selected experiment succeeds.

    Raises:
        click.BadParameter: index is outside the expanded grid.
        click.ClickException: The selected subprocess cannot start or exits unsuccessfully.
    """
    if index >= len(obj.combinations):
        raise click.BadParameter(
            f"Must be below {len(obj.combinations)} for this search.",
            param_hint="INDEX",
        )
    cmd = _build_command(obj.combinations[index])
    click.echo(shlex.join(cmd))  # Display only; execution receives the original argv list.
    status = work(cmd)
    if status != 0:
        raise click.ClickException(f"Combination {index} failed with exit status {status}")


if __name__ == "__main__":
    cli()
