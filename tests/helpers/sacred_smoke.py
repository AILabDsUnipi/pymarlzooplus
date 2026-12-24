from __future__ import annotations

import importlib
import json
import math
import pkgutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union
from unittest import mock

import torch

if TYPE_CHECKING:
    from sacred.run import Run

    from tests.helpers.contract_environment import ContractEnvironment


def experiment_body(rate: float, steps: int, _run: Run) -> float:
    """Log deterministic values and exercise Sacred capture of both Python streams.

    Args:
        rate (float): Numeric command-line-style configuration override.
        steps (int): Iteration count supplied by the named configuration.
        _run (Run): Active Sacred run owning metrics and persistent information.

    Returns:
        float: Final value, also serialized into the completed run record.

    Raises:
        AssertionError: The observer never sees both test messages.
    """
    for step in range(steps):
        _run.log_scalar("probe", rate * (step + 1), step)
    _run.info["configured_steps"] = steps
    print("Sacred compatibility metrics recorded", file=sys.stderr, flush=True)
    print("Sacred compatibility experiment completed", flush=True)

    # POSIX capture uses two asynchronous tee processes. A short experiment
    # can close its capture file before the last write reaches Sacred. Require
    # a heartbeat to see both streams while capture is still open. The caller
    # separately checks that the observer persisted both lines to cout.txt.
    deadline = time.monotonic() + 5.0
    markers = ("experiment completed", "metrics recorded")
    while not all(marker in _run.captured_out for marker in markers):
        if time.monotonic() >= deadline:
            raise AssertionError(f"Sacred did not capture both streams: {_run.captured_out!r}")
        time.sleep(0.01)
    return rate * steps


def verify_training(
    directory: Path,
    use_cli: bool = False,
    eoi_mode: Optional[str] = None,
) -> bool:
    """Train plain QMIX or EOI with the documented QMIX options through the public entry point.

    Args:
        directory (Path): Owned output directory for this subprocess invocation.
        use_cli: Supply Sacred command-line overrides or API ``algo_args``.
        eoi_mode: Expected EOI mode for QMIX. None runs plain QMIX. The exploration
            test omits the mode override to check the learner-dependent default.

    Returns:
        bool: True after both environments close, training and evaluation metrics
        are persisted, Sacred captures the log using its platform default, and
        both runners see the selected thread count during construction.

    Raises:
        AssertionError: Training, configuration, metrics, or saved weights are invalid.
    """
    from pymarlzooplus import pymarlzooplus
    from pymarlzooplus.envs import REGISTRY
    from tests.helpers.contract_environment import ContractEnvironment

    main = importlib.import_module("pymarlzooplus.main")
    environments: List[ContractEnvironment] = []
    expected_threads = 3 if use_cli else 2

    def make_environment(**kwargs: Any) -> ContractEnvironment:
        """Check the applied CPU thread limit and construct the real two-agent fixture.

        Args:
            **kwargs (Any): Gymma configuration fields; only seed selects fixture
                dynamics. The fixture produces [2 agents, 3 features] observations.

        Returns:
            ContractEnvironment: New instance owned and closed by the real runner.

        Raises:
            AssertionError: The finalized thread limit was not applied before initialization.
        """
        assert torch.get_num_threads() == expected_threads
        environment = ContractEnvironment(seed=kwargs["seed"])
        environments.append(environment)
        return environment

    preset = "qmix" if eoi_mode is None else "eoi"
    params: Dict[str, Any] = {
        "config": preset,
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
            "torch_num_threads": expected_threads,
            "worker_torch_num_threads": 1,
        },
    }
    if eoi_mode is not None:
        # Keep the EOI identity so Sacred logs the correct experiment. Select
        # QMIX using only the documented changes to the EOI preset.
        params["algo_args"].update(
            runner="episode",
            learner="q_learner",
            agent_output_type="q",
            action_selector="epsilon_greedy",
        )
        if eoi_mode != "exploration":
            params["algo_args"]["eoi_mode"] = eoi_mode
    invocation: Union[Dict[str, Any], List[str]] = params
    if use_cli:
        # A null environment override explicitly requests fresh entropy, even
        # when the launcher has already supplied a top-level seed.
        params["env_args"]["seed"] = None
        invocation = [
            "pymarlzooplus/main.py",
            f"--config={preset}",
            "--env-config=gymma",
            "with",
            "seed=0",
            *[f"env_args.{name}={value}" for name, value in params["env_args"].items()],
            *[f"{name}={value}" for name, value in params["algo_args"].items()],
        ]
    # Fix the entropy source, simulator and output root. Sacred, capture, logging,
    # episode collection, replay, optimizer updates, checkpointing and plots are real.
    with mock.patch.dict(REGISTRY, {"gymma": make_environment}), mock.patch.object(
        main,
        "get_caller_path",
        return_value=str(directory),
    ), mock.patch.object(main, "generate_seed", return_value=19) as entropy:
        pymarlzooplus(invocation)
        assert entropy.call_count == int(use_cli)

    assert torch.get_num_threads() == expected_threads
    assert len(environments) == 2
    training, evaluation = environments
    assert training.seed == 19 and evaluation.seed != training.seed
    assert training.closed and evaluation.closed
    saved = directory / "results" / "sacred" / preset / "sacred-smoke" / "1"
    config = json.loads((saved / "config.json").read_text())
    record = json.loads((saved / "run.json").read_text())
    metrics = json.loads((saved / "metrics.json").read_text())
    info = json.loads((saved / "info.json").read_text())
    assert record["status"] == "COMPLETED", record
    assert config["seed"] == config["env_args"]["seed"] == 19
    assert config["hidden_dim"] == 8
    assert config["torch_num_threads"] == expected_threads
    assert config["worker_torch_num_threads"] == 1
    for key in ("loss", "training_time_seconds", "return_mean"):
        values = metrics[key]["values"]
        assert values and all(math.isfinite(value) for value in values), (key, values)
        assert len(values) == len(metrics[key]["steps"])
        assert len(info[key]) == len(info[key + "_T"])
    assert metrics["training_time_seconds"]["values"][0] > 0
    assert "Finished Training" in (saved / "cout.txt").read_text(encoding="utf-8")
    checkpoints = sorted((saved / "models").iterdir(), key=lambda path: int(path.name))
    assert len(checkpoints) >= 2
    if eoi_mode is not None:
        assert config["eoi_mode"] == eoi_mode
        assert config["learner"] == "q_learner" and config["mixer"] == "qmix"
        assert (checkpoints[-1] / "mixer.th").is_file()
        assert (checkpoints[-1] / "eoi_net.th").is_file()
        for filename in ("ivf.th", "ivf_tar.th", "ivf_optimizer.th"):
            assert (checkpoints[-1] / filename).is_file() == (eoi_mode != "reward_shaping")
        if eoi_mode == "auxiliary_gradient":
            for key in ("eoi_ivf_loss", "eoi_auxiliary_value"):
                values = metrics[key]["values"]
                assert values and all(math.isfinite(value) for value in values)
    # Each step pays one unit. The two seeds can give different episode lengths.
    # EOI may shape TD targets but must preserve both reported environment returns.
    for prefix, env in (("", training), ("test_", evaluation)):
        key = prefix + "return_mean"
        assert metrics[key]["values"] and set(metrics[key]["values"]) == {float(env.length)}
        for suffix, expected in (("normalized_return_mean", 1.0), ("normalized_return_std", 0.0)):
            normalized = prefix + suffix
            assert metrics[normalized]["steps"] == metrics[key]["steps"]
            assert metrics[normalized]["values"] == [expected] * len(metrics[key]["steps"])
            assert info[normalized + "_T"] == info[key + "_T"]
    assert metrics["test_return_mean"]["steps"] == [4, 8]
    first = torch.load(checkpoints[0] / "agent.th", map_location="cpu", weights_only=True)
    last = torch.load(checkpoints[-1] / "agent.th", map_location="cpu", weights_only=True)
    assert all(torch.isfinite(value).all() for value in last.values())
    assert any(not torch.equal(first[key], last[key]) for key in first)
    return training.closed and evaluation.closed


def verify_experiment(directory: Path) -> float:
    """Check named configuration, overrides and both streams in a second Sacred run.

    Use the default capture mode again so a global override left behind by training
    can also be detected by the independent experiment on Windows.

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
        options={"--beat-interval": 0.1},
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
    captured = (saved / "cout.txt").read_text(encoding="utf-8")
    assert "experiment completed" in captured
    assert "metrics recorded" in captured
    return result.result


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "missing":
        # Reproduce Python 3.14's removed attribute on older matrix interpreters.
        pkgutil.__dict__.pop("find_loader", None)
    use_cli = sys.argv[2] == "missing"
    closed = verify_training(output, use_cli=use_cli)
    value = verify_experiment(output)
    eoi_mode = "exploration" if use_cli else "reward_shaping"
    verify_training(output, use_cli=use_cli, eoi_mode=eoi_mode)
    if use_cli:
        verify_training(output / "auxiliary", use_cli=True, eoi_mode="auxiliary_gradient")
    (output / "verified.json").write_text(
        json.dumps(
            {
                "weights_changed": True,
                "eoi_mode": eoi_mode,
                "environment_closed": closed,
                "experiment_result": value,
                "configuration_source": "cli" if use_cli else "api",
                "torch_num_threads": torch.get_num_threads(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
