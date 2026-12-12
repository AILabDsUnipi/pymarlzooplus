from __future__ import annotations

import importlib
import json
import math
import pkgutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List
from unittest import mock

import torch

if TYPE_CHECKING:
    from sacred.run import Run

    from tests.test_runners import ContractEnvironment


def experiment_body(rate: float, steps: int, _run: Run) -> float:
    """Log deterministic values through real Sacred configuration injection.

    Args:
        rate (float): Numeric command-line-style configuration override.
        steps (int): Iteration count supplied by the named configuration.
        _run (Run): Active Sacred run owning metrics and persistent information.

    Returns:
        float: Final value, also serialized into the completed run record.
    """
    for step in range(steps):
        _run.log_scalar("probe", rate * (step + 1), step)
    _run.info["configured_steps"] = steps
    print("Sacred compatibility experiment completed")
    return rate * steps


def verify_training(directory: Path) -> bool:
    """Train real QMIX through the public API and check persistence and cleanup.

    Args:
        directory (Path): Owned output directory for this subprocess invocation.

    Returns:
        bool: True after the runner has closed its deterministic environment.

    Raises:
        AssertionError: Training, configuration, metrics, or saved weights are invalid.
    """
    from pymarlzooplus import pymarlzooplus
    from pymarlzooplus.envs import REGISTRY
    from tests.test_runners import ContractEnvironment

    main = importlib.import_module("pymarlzooplus.main")
    environments: List[ContractEnvironment] = []

    def make_environment(**kwargs: Any) -> ContractEnvironment:
        """Adapt the existing two-agent fixture to the environment registry.

        Args:
            **kwargs (Any): Gymma configuration fields; only seed selects fixture
                dynamics. The fixture produces [2 agents, 3 features] observations.

        Returns:
            ContractEnvironment: New instance owned and closed by the real runner.
        """
        environment = ContractEnvironment(seed=kwargs["seed"])
        environments.append(environment)
        return environment

    params: Dict[str, Any] = {
        "config": "qmix",
        "env-config": "gymma",
        "env_args": {"key": "sacred-smoke", "seed": 19, "time_limit": 4},
        "algo_args": {
            "t_max": 8,
            "batch_size": 1,
            "batch_size_run": 1,
            "buffer_size": 4,
            "hidden_dim": 8,
            "mixing_embed_dim": 8,
            "hypernet_hidden_dim": 8,
            "test_nepisode": 1,
            "test_interval": 4,
            "log_interval": 1,
            "runner_log_interval": 1,
            "learner_log_interval": 1,
            "save_model": True,
            "save_model_interval": 4,
            "use_cuda": False,
            "use_cuda_cnn_modules": False,
        },
    }
    # Only the simulator and output root are substituted. Sacred, capture, logging,
    # episode collection, replay, optimizer updates, checkpointing and plots are real.
    with mock.patch.dict(REGISTRY, {"gymma": make_environment}), mock.patch.object(
        main,
        "get_caller_path",
        return_value=str(directory),
    ):
        pymarlzooplus(params)

    assert len(environments) == 1 and environments[0].closed
    saved = directory / "results" / "sacred" / "qmix" / "sacred-smoke" / "1"
    config = json.loads((saved / "config.json").read_text())
    record = json.loads((saved / "run.json").read_text())
    metrics = json.loads((saved / "metrics.json").read_text())
    info = json.loads((saved / "info.json").read_text())
    assert record["status"] == "COMPLETED", record
    assert config["env_args"]["seed"] == 19 and config["hidden_dim"] == 8
    for key in ("loss", "training_time_seconds", "return_mean"):
        values = metrics[key]["values"]
        assert values and all(math.isfinite(value) for value in values), (key, values)
        assert len(values) == len(metrics[key]["steps"])
        assert len(info[key]) == len(info[key + "_T"])
    assert metrics["training_time_seconds"]["values"][0] > 0
    assert "Finished Training" in (saved / "cout.txt").read_text()
    checkpoints = sorted((saved / "models").iterdir(), key=lambda path: int(path.name))
    assert len(checkpoints) >= 2
    first = torch.load(checkpoints[0] / "agent.th", map_location="cpu", weights_only=True)
    last = torch.load(checkpoints[-1] / "agent.th", map_location="cpu", weights_only=True)
    assert all(torch.isfinite(value).all() for value in last.values())
    assert any(not torch.equal(first[key], last[key]) for key in first)
    return environments[0].closed


def verify_experiment(directory: Path) -> float:
    """Check named configuration, overrides, captured output, and serialized results.

    Args:
        directory (Path): Owned output directory containing the observer's files.

    Returns:
        float: Verified experiment result from both memory and the run JSON file.
    """
    # Training must have bootstrapped Sacred already; importing it here must not
    # rescue a broken first-import path in the public training entry point.
    from sacred import Experiment
    from sacred.observers import FileStorageObserver

    experiment = Experiment("sacred_compatibility")
    experiment.add_config({"rate": 0.1, "steps": 5})
    experiment.add_named_config("short", {"steps": 2})
    experiment.observers.append(FileStorageObserver(str(directory / "experiment")))
    experiment.main(experiment_body)
    result = experiment.run(
        named_configs=["short"],
        config_updates={"rate": 0.25},
        options={"--capture": "fd"},
    )
    saved = directory / "experiment" / str(result._id)
    record = json.loads((saved / "run.json").read_text())
    config = json.loads((saved / "config.json").read_text())
    metrics = json.loads((saved / "metrics.json").read_text())
    assert result.status == record["status"] == "COMPLETED"
    assert result.result == record["result"] == 0.5
    assert config["rate"] == 0.25 and config["steps"] == 2
    assert metrics["probe"]["values"] == [0.25, 0.5]
    assert metrics["probe"]["steps"] == [0, 1]
    assert "experiment completed" in (saved / "cout.txt").read_text()
    return result.result


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "missing":
        # Reproduce Python 3.14's removed attribute on older matrix interpreters.
        pkgutil.__dict__.pop("find_loader", None)
    closed = verify_training(output)
    value = verify_experiment(output)
    (output / "verified.json").write_text(
        json.dumps(
            {
                "weights_changed": True,
                "environment_closed": closed,
                "experiment_result": value,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
