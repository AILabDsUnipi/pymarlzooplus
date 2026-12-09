from __future__ import annotations

import multiprocessing
import os
import random
import subprocess
from itertools import product
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Sequence

import click
import yaml

from pymarlzooplus.utils.plot_utils import plot_multiple_experiment_results

if TYPE_CHECKING:
    from click import Context


_CPU_COUNT = multiprocessing.cpu_count() - 1
MAIN_PY_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "main.py")


def _flatten_lists(_object: Iterable[Any]) -> Iterator[Any]:
    """Yield leaves from nested lists, tuples, and sets while preserving traversal order.

    Args:
        _object (Iterable[Any]): Possibly nested list, tuple, or set of values to flatten
            recursively.

    Yields:
        Any: Non-container leaf values yielded in depth-first input order.
    """
    for item in _object:
        if isinstance(item, (list, tuple, set)):
            yield from _flatten_lists(item)
        else:
            yield item


def _compute_combinations(
    config: Dict[str, Any], shuffle: bool, seeds: Sequence[int]
) -> List[List[Any]]:
    """Build command-line combinations for independent grids, groups, and seeds.

    Each grouped mapping contributes one inseparable option bundle. Hypergroup
    labels identify parameter combinations before seed expansion. When requested,
    the final order is shuffled with the fixed seed 1337 for reproducibility.

    Args:
        config (Dict[str, Any]): Search configuration or expanded parameter combinations
            passed between Click subcommands.
        shuffle (bool): Whether to randomize the order of generated experiment combinations.
        seeds (Sequence[int]): Random seeds used to repeat each experiment configuration.

    Returns:
        List[List[Any]]: Cartesian products of the search option values, optionally
            shuffled.
    """
    combinations = []
    for k, v in config["grid-search"].items():
        if type(v) is not list:
            v = [v]
        combinations.append([f"{k}={v_i}" for v_i in v])

    group_comb = []
    for _, v in config["grid-search-groups"].items():
        d = {}
        for d_i in v:
            d.update(d_i)

        group_comb.append(tuple([f"{k}={v_i}" for k, v_i in d.items()]))
    combinations.append(group_comb)

    click.echo("Found following combinations: ")
    click.echo(click.style(" X ", fg="red", bold=True).join([str(s) for s in combinations]))

    # Form the parameter grid before adding seeds, so repetitions of the same
    # setting share a hypergroup label in downstream result aggregation.
    configs = list(product(*combinations))
    configs = [list(_flatten_lists(c)) for c in configs]

    configs = [[f"hypergroup=hp_grp_{i}"] + c for i, c in enumerate(configs)]

    configs = list(product(configs, [f"seed={i}" for i in range(seeds)]))
    configs = [list(_flatten_lists(c)) for c in configs]

    if shuffle:
        random.Random(1337).shuffle(configs)

    return configs


def work(cmd: str) -> int:
    """Execute a space-delimited training command without a shell and return its exit code.

    Args:
        cmd (str): Experiment command executed by the subprocess worker.

    Returns:
        int: Subprocess exit status; zero indicates successful completion.
    """
    cmd = cmd.split(" ")
    return subprocess.call(cmd, shell=False)


@click.group()
def cli() -> None:
    """Expose the root Click command group for hyperparameter searches.

    Returns:
        None: No value is returned.
    """
    pass


@cli.group()
@click.option("--config", type=click.File(), default="config.yaml")
@click.option("--shuffle/--no-shuffle", default=True)
@click.option("--yes", is_flag=True, default=False, help="Skip confirmation prompt")
@click.option("--seeds", default=3, show_default=True, help="How many seeds to run")
@click.option("--plot/--no-plot", default=True, help="Whether to plot results after running")
@click.pass_context
def run(
    ctx: Context, config: Dict[str, Any], shuffle: bool, seeds: Sequence[int], plot: bool, yes: bool
) -> None:
    """Load the search YAML and store combinations, plotting options, and confirmation settings in
    Click context.

    Args:
        ctx (Context): Click invocation context shared with the selected subcommand.
        config (Dict[str, Any]): Search configuration or expanded parameter combinations
            passed between Click subcommands.
        shuffle (bool): Whether to randomize the order of generated experiment combinations.
        seeds (Sequence[int]): Random seeds used to repeat each experiment configuration.
        plot (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior.
        yes (bool): Whether to run the selected experiment commands without the interactive
            prompt.

    Returns:
        None: No value is returned.
    """
    config = yaml.load(config, Loader=yaml.FullLoader)
    combos = _compute_combinations(config, shuffle, seeds)
    if len(combos) == 0:
        click.echo("No valid combinations. Aborted!")
        exit(1)
    ctx.obj = (combos, config, plot, yes)


@run.command()
@click.option(
    "--cpus",
    default=_CPU_COUNT,
    show_default=True,
    help="How many processes to run in parallel",
)
@click.pass_obj
def locally(obj: Dict[str, Any], cpus: int) -> None:
    """Execute prepared experiment commands in a local multiprocessing pool.

    Args:
        obj (Dict[str, Any]): Prepared combinations, YAML settings, plotting flag, and
            confirmation flag.
        cpus (int): Maximum number of concurrent worker processes. After the subprocesses
            return, optional aggregate plots are generated from the configured Sacred
            directories. Plotting failures are reported separately.

    Returns:
        None: No value is returned.
    """
    (combos, config, plot, yes) = obj
    configs = [
        f"python {MAIN_PY_PATH} "
        + " ".join([c for c in combo if c.startswith("--")])
        + " with "
        + " ".join([c for c in combo if not c.startswith("--")])
        for combo in combos
    ]
    if not yes:
        click.confirm(
            f"There are {click.style(str(len(combos)), fg='red')} combinations of configurations "
            "(taking into account the number of seeds). "
            f"Up to {cpus} will run in parallel. "
            "Continue?",
            abort=True,
        )
    pool = multiprocessing.Pool(processes=cpus)
    print(pool.map(work, configs))

    if plot and "plotting" in config:
        print("\nHyperparameter search finished. Triggering plots...")
        try:
            plot_config = config["plotting"]

            base_sacred_path = os.path.expanduser(plot_config["base_sacred_path"])
            base_save_path = os.path.expanduser(plot_config["base_save_path"])
            env_name = plot_config["env_name"]

            if "--config" not in config.get("grid-search", {}):
                print(
                    "\nError: 'grid-search' block must contain '--config' list to auto-generate plots. Skipping plotting."
                )
                return

            algo_configs = config["grid-search"]["--config"]

            legend_map = plot_config.get("algorithm_legend_map", {})

            algo_names = []
            paths_to_results = []
            for algo_config in algo_configs:
                legend_name = legend_map.get(algo_config, algo_config.upper())
                algo_names.append(legend_name)
                path = os.path.join(base_sacred_path, algo_config, env_name)
                os.makedirs(path, exist_ok=True)
                paths_to_results.append(path)

            path_to_save = os.path.join(base_save_path, env_name)

            plot_train = plot_config.get("plot_train", False)
            plot_legend_bool = plot_config.get("plot_legend_bool", False)

            os.makedirs(path_to_save, exist_ok=True)

            plot_multiple_experiment_results(
                paths_to_results=paths_to_results,
                algo_names=algo_names,
                env_name=env_name,
                path_to_save=path_to_save,
                plot_train=plot_train,
                plot_legend_bool=plot_legend_bool,
            )
            print(f"\nSuccessfully generated plots and saved to: {path_to_save}")

        except KeyError as e:
            print(
                f"\nError in 'plotting' config: Missing key {e}. Please ensure 'base_sacred_path', 'base_save_path', and 'env_name' are set."
            )
        except Exception as e:
            print(f"\nAn error occurred during plotting: {e}. Skipping plotting.")
    else:
        print("\nHyperparameter search finished. No 'plotting' section in config, skipping plots.")


@run.command()
@click.argument(
    "index",
    type=int,
)
@click.pass_obj
def single(combos: List[Dict[str, Any]], index: int) -> None:
    """Execute the indexed entry from a supplied list of command-line combinations.

    Args:
        combos (List[Dict[str, Any]]): Sequence whose selected entry contains the experiment
            arguments.
        index (int): Zero-based position of the combination to execute.

    Returns:
        None: No value is returned.
    """

    config = combos[index]
    cmd = (
        f"python {MAIN_PY_PATH} "
        + " ".join([c for c in config if c.startswith("--")])
        + " with "
        + " ".join([c for c in config if not c.startswith("--")])
    )
    print(cmd)
    work(cmd)


if __name__ == "__main__":
    cli()
