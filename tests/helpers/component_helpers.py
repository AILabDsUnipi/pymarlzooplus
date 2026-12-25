"""Small, reproducible fixtures using real algorithm components and no simulators."""

from __future__ import annotations

import copy
import importlib
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Tuple

import pyro
import torch

from tests.helpers.import_helpers import isolated_project_imports
from tests.algorithms.test_algorithm_configs import configured_args
from tests.components.test_ices_explorer import EXPLORERS
from tests.components.test_prioritized_replay import (
    REGISTRIES as REGISTRIES,
)
from tests.components.test_prioritized_replay import (
    ROOT,
    EpisodicMemoryBuffer,
    Logger,
    buffers,
    config,
    make_data,
    make_learner,
)


def seed_everything(seed=19):
    """Reset both model randomness and Pyro's global parameter store between cases."""
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    torch.set_num_threads(1)


def load_modules(*names: str) -> Tuple[ModuleType, ...]:
    """Load production components while isolating only the project's package namespace.

    Args:
        *names: Module paths relative to pymarlzooplus, in the requested return order.

    Returns:
        Tuple[ModuleType, ...]: Real component modules. Native dependencies imported
            while loading them remain cached after temporary package stubs are removed.
    """
    packages = {}
    for suffix in ("", ".components", ".modules", ".utils", ".runners"):
        name = "pymarlzooplus" + suffix
        package = ModuleType(name)
        package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        packages[name] = package
    with isolated_project_imports(packages):
        return tuple(importlib.import_module("pymarlzooplus." + name) for name in names)


def small_args(name: str, **overrides: object) -> SimpleNamespace:
    """Build a CPU fixture with the selected algorithm's training rules.

    Args:
        name: Algorithm preset to load.
        **overrides: Explicit test settings applied after the size reductions.

    Returns:
        Merged configuration. CommFormer runs through its first edge epoch
        and inherits the actual graph warmup unless the test overrides it.
    """
    values = dict(
        hidden_dim=8,
        transformer_embed_dim=8,
        mixing_embed_dim=8,
        hypernet_hidden_dim=8,
        observation_predictor_hidden_dim=8,
        world_latent_dim=2,
        world_action_embed_dim=2,
        batch_size=2,
        batch_size_run=1,
        t_max=100,
        ppo_epochs=1,
        data_chunk_length=2,
        prioritized_buffer=False,
        eoi_batch_size=4,
        replay_burn_in_episodes=0,
    )
    if name == "commformer":
        values["ppo_epochs"] = 5
    values.update(overrides)
    return config(name, **values) if name == "qtran" else configured_args(name, **values)


@dataclass
class AlgorithmCase:
    args: SimpleNamespace
    mac: object
    learner: object
    batch: object
    explorer: object


def make_case(name: str, **overrides: object) -> AlgorithmCase:
    """Wire a small real learner to the same external explorer used by collection.

    Args:
        name: Shipped algorithm preset.
        **overrides: Environment dimensions and settings for the selected algorithm.

    Returns:
        An initialized CPU fixture with a pair of fully populated episodes by default.
    """
    args = small_args(name, **overrides)
    scheme, groups, data, _ = make_data(args, count=args.batch_size)
    mac, learner, explorer = make_learner(args, scheme, groups)
    if args.has_explorer and name != "ices":
        explorer = EXPLORERS[args.explorer](scheme, groups, args, args.episode_limit, Logger())
        learner.explorer = explorer
    scheme = {key: value for key, value in scheme.items() if key != "filled"}
    for key in args.extra_in_buffer:
        width = args.hidden_dim if key.startswith("hidden_states") else 1
        scheme[key] = {"vshape": (width,), "group": "agents"}
    batch = buffers.EpisodeBatch(scheme, groups, args.batch_size, data.max_seq_length)
    for key in data.scheme:
        batch[key].copy_(data[key])
    batch["terminated"].zero_()
    batch["terminated"][:, -2] = 1
    batch["filled"].fill_(1)
    return AlgorithmCase(args, mac, learner, batch, explorer)


def collect_actions(case, test_mode=False):
    """Record real behavior actions, log probabilities, values, and recurrent states."""
    case.mac.init_hidden(case.batch.batch_size)
    selected = []
    with torch.no_grad():
        for t in range(case.batch.max_seq_length):
            if case.args.name == "happo":
                for key, value in case.mac.get_hidden_states().items():
                    if key in case.batch.scheme:
                        case.batch[key][:, t].copy_(value.reshape_as(case.batch[key][:, t]))
            actions, extras = case.mac.select_actions(case.batch, t, 10, test_mode=test_mode)
            selected.append(
                actions.detach().clone().reshape(case.batch.batch_size, case.args.n_agents)
            )
            case.batch["actions"][:, t].copy_(actions.reshape_as(case.batch["actions"][:, t]))
            case.batch["actions_onehot"][:, t].copy_(
                torch.nn.functional.one_hot(selected[-1], case.args.n_actions)
            )
            for key in ("values", "log_probs"):
                if key in case.batch.scheme:
                    case.batch[key][:, t].copy_(extras[key].reshape_as(case.batch[key][:, t]))
    return torch.stack(selected, dim=1)


def episodic_memory(case):
    """Populate real EMC memory before training or synchronizing its target networks."""
    memory = EpisodicMemoryBuffer(case.args, case.batch.scheme)
    memory.update_ec(case.batch)
    memory.update_kdtree()
    return memory


def train_case(case, t_env=10):
    """Perform a real update, supplying EMC's required episodic memory."""
    if case.args.name == "emc":
        return case.learner.train(case.batch, t_env, 0, ec_buffer=episodic_memory(case))
    return case.learner.train(case.batch, t_env, 0)


def learner_units(case):
    """Expose the separately optimized HAPPO agents and EMC curiosity learner."""
    if case.args.name == "happo":
        return case.learner.learners
    if case.args.name == "emc":
        return [case.learner, case.learner.vdn_learner]
    return [case.learner]


def policy_parameters(case):
    """Return the policies actually trained by this algorithm."""
    units = case.learner.learners if case.args.name == "happo" else [case.learner]
    return [parameter for unit in units for parameter in unit.mac.parameters()]


def optimizer_snapshot(case):
    """Capture every core optimizer and its model weights, including auxiliary optimizers."""
    result = {}
    for index, unit in enumerate(learner_units(case)):
        for name, value in vars(unit).items():
            if isinstance(value, torch.optim.Optimizer):
                result[f"{index}.{name}"] = {
                    "optimizer": copy.deepcopy(value.state_dict()),
                    "parameters": [
                        p.detach().clone() for group in value.param_groups for p in group["params"]
                    ],
                }
    if not result:
        raise AssertionError("No optimizer was covered by this algorithm fixture")
    return result


def assert_nested_equal(test, actual, expected):
    """Compare checkpoint tensors and optimizer structures recursively."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        test.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            assert_nested_equal(test, actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        test.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected):
            assert_nested_equal(test, left, right)
    else:
        test.assertEqual(actual, expected)
