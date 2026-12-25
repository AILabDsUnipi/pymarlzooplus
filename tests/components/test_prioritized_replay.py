from __future__ import annotations

import ast
import copy
import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union
from unittest import mock

import numpy as np
import pyro
import torch
import yaml

from tests.helpers.import_helpers import isolated_project_imports
from tests.components.test_ices_explorer import TRAINING, compile_block

if TYPE_CHECKING:
    from torch import Tensor


ROOT = Path(__file__).resolve().parents[2]


def load_units() -> Tuple[Dict[str, Any], Any, Any, Any, Any, Any]:
    """Load the real components under test while stubbing unrelated package dependencies.

    Returns:
        Tuple[Dict[str, Any], Any, Any, Any, Any, Any]: Tuple containing ``registries``,
            ``buffers``, ``per_buffers``, ``onehot``, ``explorer``, ``memory`` in that
            order.
    """
    packages = {}
    for suffix in [
        "",
        ".components",
        ".controllers",
        ".learners",
        ".modules",
        ".modules.agents",
        ".modules.explorers",
        ".modules.critics",
        ".utils",
    ]:
        name = "pymarlzooplus" + suffix
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        packages[name] = package
    registries = {}
    with isolated_project_imports(packages):
        for suffix in ["modules.agents", "modules.critics", "controllers", "learners"]:
            name = "pymarlzooplus." + suffix
            spec = importlib.util.spec_from_file_location(
                name, ROOT.joinpath(*name.split("."), "__init__.py")
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            registries[suffix] = module.REGISTRY
        buffers = importlib.import_module("pymarlzooplus.components.buffers.regular_buffer")
        per_buffers = importlib.import_module("pymarlzooplus.components.buffers.per_buffer")
        onehot = importlib.import_module(
            "pymarlzooplus.components.data_processing.transforms"
        ).OneHot
        explorer = importlib.import_module(
            "pymarlzooplus.modules.explorers.ices_explorer"
        ).icesExplorer
        memory = importlib.import_module(
            "pymarlzooplus.components.buffers.emc_buffer"
        ).EpisodicMemoryBuffer
    return registries, buffers, per_buffers, onehot, explorer, memory


REGISTRIES, buffers, per_buffers, OneHot, icesExplorer, EpisodicMemoryBuffer = load_units()
OFF_POLICY = [
    "qmix",
    "vdn",
    "iql",
    "updet",
    "maser",
    "qplex",
    "cds",
    "emc",
    "maven",
    "maddpg",
    "ices",
    "qmix_ns",
    "vdn_ns",
    "iql_ns",
    "maddpg_ns",
]


class Logger:
    """Minimal test logger recording statistics without external logging backends."""

    def __init__(self) -> None:
        """Initialize the in-memory statistics recorded by the test logger.

        Returns:
            None: Initializes the instance in place.
        """
        self.console_logger = SimpleNamespace(info=lambda message: None)
        self.stats = {}

    def log_stat(self, name: str, value: Union[float, Tensor], t_env: int) -> None:
        """Record a statistic for assertions without invoking external logging services.

        Args:
            name (str): Identifier selecting the environment, algorithm, component, or named
                resource used by this operation.
            value (Union[float, Tensor]): Scalar training statistic captured by the test logger,
                including scalar tensors before conversion.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts. Accepted for interface
                compatibility; this implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        self.stats[name] = value


def config(name: str, **overrides: Any) -> SimpleNamespace:
    """Build a minimal training configuration and apply the requested test overrides.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        overrides (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.

    Returns:
        SimpleNamespace: Build a minimal training configuration and apply the requested test
            overrides.
    """
    values = yaml.safe_load((ROOT / "pymarlzooplus/config/default.yaml").read_text())
    filename = "qmix" if name == "qtran" else name
    values.update(
        yaml.safe_load((ROOT / ("pymarlzooplus/config/algs/" + filename + ".yaml")).read_text())
    )
    values.update(
        env="synthetic",  # These three features have no simulator-specific layout.
        n_agents=2,
        n_actions=3,
        state_shape=6,
        unit_dim=3,
        hidden_dim=8,
        batch_size=3,
        buffer_size=16,
        episode_limit=4,
        t_max=100,
        device="cpu",
        device_cnn_modules="cpu",
        use_cuda=False,
        use_cuda_cnn_modules=False,
        mixing_embed_dim=8,
        hypernet_hidden_dim=8,
        observation_predictor_hidden_dim=8,
        world_latent_dim=2,
        world_action_embed_dim=2,
        emdqn_buffer_size=64,
        replay_burn_in_episodes=0,
        prioritized_buffer=True,
    )
    if name == "qtran":
        values.update(
            name="qtran",
            learner="qtran_learner",
            mixer="qtran_base",
            network_size="small",
            qtran_arch="qtran_paper",
            rnn_hidden_dim=8,
            optimizer="rmsprop",
            optim_alpha=0.99,
            optim_eps=0.00001,
            opt_loss=1.0,
            nopt_min_loss=1.0,
            target_update_interval_episodes=200,
        )
    values.update(overrides)
    return SimpleNamespace(**values)


def make_data(args: SimpleNamespace, count: int = 6) -> Tuple[Any, Dict[str, Any], Any, Any]:
    """Construct synthetic episode transitions and their matching replay-buffer scheme.

    Args:
        args (SimpleNamespace): Merged algorithm settings used to construct the components
            in this regression fixture.
        count (int): Number of entries or samples requested by the operation. Defaults to
            ``6``.

    Returns:
        Tuple[Any, Dict[str, Any], Any, Any]: Tuple containing ``buffer.scheme``,
            ``groups``, ``batch``, ``buffer`` in that order.
    """
    from pymarlzooplus.utils.learning.training_utils import add_policy_fields

    scheme = {
        "state": {"vshape": args.state_shape},
        "obs": {"vshape": 3, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (args.n_actions,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    add_policy_fields(scheme, args)
    if args.name == "maven":
        scheme["noise"] = {"vshape": (args.num_latent_skills,)}
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    length = args.episode_limit + 1
    batch = buffers.EpisodeBatch(scheme, groups, count, length, preprocess=preprocess)
    terminated = torch.zeros(count, length, 1, dtype=torch.uint8)
    terminated[:, -2] = 1
    terminated[0] = 0
    terminated[0, 1] = 1
    data = {
        "state": torch.randn(count, length, args.state_shape),
        "obs": torch.randn(count, length, args.n_agents, 3),
        "actions": torch.randint(args.n_actions, (count, length, args.n_agents, 1)),
        "avail_actions": torch.ones(count, length, args.n_agents, args.n_actions, dtype=torch.int),
        "reward": torch.randn(count, length, 1),
        "terminated": terminated,
    }
    if args.name == "maven":
        data["noise"] = torch.nn.functional.one_hot(
            torch.arange(count) % args.num_latent_skills, args.num_latent_skills
        ).float()
        data["noise"] = data["noise"].unsqueeze(1).expand(-1, length, -1)
    batch.update(data)
    batch["filled"][0, 3:] = 0
    if args.prioritized_buffer:
        buffer = per_buffers.PrioritizedReplayBuffer(
            scheme,
            groups,
            args.buffer_size,
            length,
            args.prioritized_buffer_alpha,
            preprocess=preprocess,
            burn_in_period=args.replay_burn_in_episodes,
        )
    else:
        buffer = buffers.ReplayBuffer(
            scheme,
            groups,
            args.buffer_size,
            length,
            preprocess=preprocess,
            burn_in_period=args.replay_burn_in_episodes,
        )
    buffer.insert_episode_batch(batch)
    return buffer.scheme, groups, batch, buffer


def make_learner(
    args: SimpleNamespace, scheme: Dict[str, Dict[str, Any]], groups: Dict[str, int]
) -> Tuple[Any, Any, Optional[icesExplorer]]:
    """Construct the configured controller, learner, and optional explorer for an update test.

    Args:
        args (SimpleNamespace): Merged algorithm settings used to construct the components
            in this regression fixture.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents.

    Returns:
        Tuple[Any, Any, Optional[icesExplorer]]: Configured controller, learner, and an ICES
            explorer when required; the explorer entry is None for other algorithms.
    """
    mac = REGISTRIES["controllers"][args.mac](scheme, groups, args)
    learner = REGISTRIES["learners"][args.learner](mac, scheme, Logger(), args)
    mac.learner = learner
    explorer = None
    if args.name == "ices":
        explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        learner.explorer = explorer
    return mac, learner, explorer


def episodic_memory_blocks() -> Tuple[Any, Any]:
    """Extract EMC memory setup/update blocks from run.py without launching an environment.

    Returns:
        Tuple[Any, Any]: Tuple containing ``computed value``, ``computed value`` in that
            order.
    """
    tree = ast.parse((ROOT / "pymarlzooplus/run.py").read_text())
    run = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_sequential"
    )
    setup = next(
        node
        for node in ast.walk(run)
        if isinstance(node, ast.If)
        and any(
            # Select the assignment's own guard, excluding the enclosing
            # training/evaluation choice that also contains replay setup.
            isinstance(child, ast.Assign)
            and isinstance(child.value, ast.Call)
            and isinstance(child.value.func, ast.Name)
            and child.value.func.id == "EpisodicMemoryBuffer"
            for child in node.body
        )
    )
    update = next(
        node
        for node in ast.walk(run)
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Expr)
            and isinstance(child.value, ast.Call)
            and isinstance(child.value.func, ast.Attribute)
            and child.value.func.attr == "update_ec"
            for child in node.body
        )
    )
    setup_body = ast.parse("ec_buffer = None").body + [setup]
    setup_body.append(ast.Return(value=ast.Name(id="ec_buffer", ctx=ast.Load())))
    return (
        compile_block("memory_setup", "args, scheme, EpisodicMemoryBuffer", setup_body),
        compile_block("memory_update", "args, ec_buffer, episode_batch", [update]),
    )


MEMORY_SETUP, MEMORY_UPDATE = episodic_memory_blocks()


class TestReplayUtilities(unittest.TestCase):
    """Check replay masks, sampling schedules, capabilities, and episode/priority alignment."""

    def test_episodic_memory_is_exclusive_to_emc(self) -> None:
        """Verify episodic memory is exclusive to emc.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ["emc", "qmix", "ices"]:
            with self.subTest(algorithm=name):
                args = SimpleNamespace(
                    name=name, learner=f"{name}_learner", explorer=None, prioritized_buffer=False
                )
                scheme, episode_batch, sample = {}, object(), object()
                memory_factory, learner = mock.Mock(), mock.Mock()
                memory = MEMORY_SETUP(args, scheme, memory_factory)
                MEMORY_UPDATE(args, memory, episode_batch)
                TRAINING(
                    args,
                    learner,
                    None,
                    sample,
                    SimpleNamespace(t_env=20),
                    1,
                    object(),
                    memory,
                    None,
                )
                if name == "emc":
                    memory_factory.assert_called_once_with(args, scheme)
                    memory.update_ec.assert_called_once_with(episode_batch)
                    learner.train.assert_called_once_with(sample, 20, 1, ec_buffer=memory)
                else:
                    memory_factory.assert_not_called()
                    self.assertIsNone(memory)
                    learner.train.assert_called_once_with(sample, 20, 1)

    def test_masked_priorities_ignore_padding_agents_and_loss_weights(self) -> None:
        """Verify masked priorities ignore padding agents and loss weights.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        error = torch.tensor(
            [[[1.0, -3.0], [100.0, 100.0]], [[-2.0, 4.0], [2.0, 8.0]]], requires_grad=True
        )
        mask = torch.tensor([[[1.0], [0.0]], [[1.0], [1.0]]])
        priorities = per_buffers.episode_priorities(error, mask)
        np.testing.assert_array_equal(priorities, [2.0, 4.0])
        loss = per_buffers.weight_episodes(error.square() * mask, [0.25, 1.0]).sum()
        loss.backward()
        torch.testing.assert_close(error.grad[0, 0], torch.tensor([0.5, -1.5]))
        torch.testing.assert_close(error.grad[0, 1], torch.zeros(2))
        torch.testing.assert_close(error.grad[1], 2 * error.detach()[1])
        self.assertIs(per_buffers.weight_episodes(error), error)
        np.testing.assert_array_equal(
            per_buffers.episode_priorities(error, torch.zeros_like(mask)), [0.0, 0.0]
        )

    def test_beta_annealing(self) -> None:
        """Verify beta annealing.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config("qmix")
        self.assertAlmostEqual(per_buffers.replay_beta(args, 0), 0.4)
        self.assertAlmostEqual(per_buffers.replay_beta(args, 50), 0.7)
        self.assertAlmostEqual(per_buffers.replay_beta(args, 1000), 1.0)

    def test_every_configuration_checks_learner_capability(self) -> None:
        """Verify every configuration checks learner capability.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        accepted, rejected = [], []
        for path in (ROOT / "pymarlzooplus/config/algs").glob("*.yaml"):
            name = path.stem
            args = config(name)
            cls = REGISTRIES["learners"][args.learner]
            if name in OFF_POLICY:
                per_buffers.validate_replay_config(args, cls)
                accepted.append(name)
            else:
                with self.assertRaisesRegex(ValueError, "On-policy"):
                    per_buffers.validate_replay_config(args, cls)
                rejected.append(name)
            args.prioritized_buffer = False
            per_buffers.validate_replay_config(args, cls)
        self.assertEqual(set(accepted), set(OFF_POLICY))
        self.assertTrue(
            {"magic", "commformer", "mappo", "ippo", "happo", "mat_dec", "coma", "eoi"}.issubset(
                rejected
            )
        )

    def test_grid_capabilities_match_every_registered_learner(self) -> None:
        """Compare lightweight replay checks with the training registry.

        Returns:
            None. Grid validation agrees with each learner, including QTRAN
            which does not have a shipped preset.
        """
        args = config("qmix")
        for name, cls in REGISTRIES["learners"].items():
            with self.subTest(learner=name):
                args.learner = name
                if cls.supports_per:
                    per_buffers.validate_replay_config(args)
                else:
                    with self.assertRaisesRegex(ValueError, "prioritized_buffer"):
                        per_buffers.validate_replay_config(args)

    def test_replay_schedule_boundaries(self) -> None:
        """Check numeric bounds and disabled replay for both validation paths.

        Returns:
            None. Zero and one are valid endpoints. Disabled replay ignores
            the unused schedule, even when its values would otherwise be invalid.
        """
        args = config("qmix", prioritized_buffer_beta=0, prioritized_buffer_beta_finish=1)
        for cls in (None, REGISTRIES["learners"][args.learner]):
            per_buffers.validate_replay_config(args, cls)
            for field in ("alpha", "beta", "beta_finish"):
                key = "prioritized_buffer_" + field
                for value in (True, "0.5", None, -0.1, 1.1, float("inf"), float("nan")):
                    with self.subTest(learner_class=cls, key=key, value=value):
                        bad = copy.copy(args)
                        setattr(bad, key, value)
                        with self.assertRaisesRegex(ValueError, key):
                            per_buffers.validate_replay_config(bad, cls)
                        bad.prioritized_buffer = False
                        per_buffers.validate_replay_config(bad, cls)

    def test_buffer_wraparound_keeps_data_and_priority_cursor_aligned(self) -> None:
        """Verify buffer wraparound keeps data and priority cursor aligned.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config("qmix", buffer_size=8)
        scheme, groups, batch, buffer = make_data(args)
        batch["reward"][:] = torch.arange(6).reshape(6, 1, 1)
        # A fresh buffer lets the reward mark insertion order unambiguously.
        input_scheme = {name: info for name, info in scheme.items() if name != "filled"}
        buffer = per_buffers.PrioritizedReplayBuffer(
            input_scheme, groups, 8, batch.max_seq_length, 0.6
        )
        buffer.insert_episode_batch(batch)
        newer = copy.deepcopy(batch[:5])
        newer["reward"][:] = torch.arange(6, 11).reshape(5, 1, 1)
        buffer.insert_episode_batch(newer)
        self.assertEqual(buffer.buffer_index, 3)
        self.assertEqual(buffer.proportional.tree.cursor, 3)
        self.assertEqual(buffer.proportional.tree.filled_size(), 8)
        np.testing.assert_array_equal(buffer["reward"][:, 0, 0].numpy(), [8, 9, 10, 3, 4, 5, 6, 7])
        indices, sample = buffer.sample(3, newest=True)
        np.testing.assert_array_equal(sample["reward"][:, 0, 0].numpy(), [8, 9, 10])
        buffer.update_priority(range(8), np.arange(1, 9))
        indices, sample, weights = buffer.sample(8, beta=1)
        expected = np.asarray([1 / (i + 1) ** 0.6 for i in indices])
        np.testing.assert_allclose(weights, expected, rtol=1e-6)
        self.assertEqual(sample.batch_size, 8)

    def test_per_honors_burn_in(self) -> None:
        """Verify per honors burn in.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config("qmix", replay_burn_in_episodes=7)
        _, _, batch, buffer = make_data(args)
        self.assertFalse(buffer.can_sample(3))
        buffer.insert_episode_batch(batch[:1])
        self.assertTrue(buffer.can_sample(3))


class TestOffPolicyLearners(unittest.TestCase):
    """Check real off-policy updates with uniform and prioritized episode replay."""

    @classmethod
    def setUpClass(cls) -> None:
        """Limit PyTorch to one CPU thread for these component tests.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def tearDown(self) -> None:
        """Release per-test resources and reset mutable runtime state before the next test.

        Returns:
            None: No value is returned.
        """
        pyro.clear_param_store()

    def test_real_updates_with_per_and_regular_replay(self) -> None:
        """Verify real updates with per and regular replay.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in OFF_POLICY + ["qtran"]:
            for prioritized in [False, True]:
                with self.subTest(algorithm=name, prioritized=prioritized):
                    pyro.clear_param_store()
                    pyro.set_rng_seed(12)
                    args = config(name, prioritized_buffer=prioritized)
                    scheme, groups, batch, buffer = make_data(args)
                    mac, learner, explorer = make_learner(args, scheme, groups)
                    before = [p.detach().clone() for p in mac.parameters()]
                    memory = None
                    if args.name == "emc":
                        memory = EpisodicMemoryBuffer(args, scheme)
                        for i in range(batch.batch_size):
                            memory.update_ec(batch[i : i + 1])
                        memory.update_kdtree()
                    if prioritized:
                        buffer.update_priority(range(6), np.arange(1, 7))
                        indices, sample, weights = buffer.sample(args.batch_size, beta=0.7)
                        stored = list(buffer.proportional.tree.tree)
                        with mock.patch.object(
                            buffer, "update_priority", wraps=buffer.update_priority
                        ) as update:
                            TRAINING(
                                args,
                                learner,
                                explorer,
                                sample,
                                SimpleNamespace(t_env=20),
                                1,
                                buffer,
                                memory,
                                indices,
                                weights,
                            )
                        update.assert_called_once()
                        received_indices, priorities = update.call_args.args
                        self.assertEqual(priorities.shape, (args.batch_size,))
                        self.assertTrue(np.isfinite(priorities).all())
                        self.assertTrue((priorities >= 0).all())
                        self.assertNotEqual(stored, buffer.proportional.tree.tree)
                        for i in set(received_indices):
                            priority = max(
                                p for j, p in zip(received_indices, priorities) if j == i
                            )
                            expected = (
                                max(priority, buffer.proportional.epsilon)
                                ** args.prioritized_buffer_alpha
                            )
                            self.assertAlmostEqual(
                                buffer.proportional.tree.get_val(i), expected, places=5
                            )
                    else:
                        sample = buffer.sample(args.batch_size)
                        TRAINING(
                            args,
                            learner,
                            explorer,
                            sample,
                            SimpleNamespace(t_env=20),
                            1,
                            buffer,
                            memory,
                            None,
                        )
                    self.assertTrue(
                        any(not torch.equal(p, q) for p, q in zip(before, mac.parameters()))
                    )
                    self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))

    def test_emc_episodic_memory_updates_targets_and_priorities(self) -> None:
        """Train both EMC mixers using every episode from one complete collection batch.

        Returns:
            None: All sampled transitions find their memory successors, real parameters
            change, PER remains aligned, and the scheduled index rebuild runs once.
        """
        for mixer in ["qplex", "qplex_qatten"]:
            with self.subTest(mixer=mixer):
                pyro.set_rng_seed(12)
                args = config("emc", mixer=mixer, target_update_interval_episodes=1)
                scheme, groups, batch, buffer = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                memory = MEMORY_SETUP(args, scheme, EpisodicMemoryBuffer)
                MEMORY_UPDATE(args, memory, batch)
                memory.update_kdtree()
                self.assertEqual(memory.ec_buffer.curr_capacity, 3 + 5 * (batch.batch_size - 1))
                sample = batch[: args.batch_size]
                before = [parameter.detach().clone() for parameter in learner.params]
                with mock.patch.object(
                    memory, "update_kdtree", wraps=memory.update_kdtree
                ) as rebuild:
                    priorities = learner.train(
                        sample, 20, 1, ec_buffer=memory, per_weights=np.ones(args.batch_size)
                    )
                rebuild.assert_called_once()
                self.assertEqual(memory.update_counter, 1)
                self.assertEqual(memory.qec_found, 2 + 4 * (args.batch_size - 1))
                self.assertGreater(learner.logger.stats["emdqn_loss"], 0)
                self.assertTrue(np.isfinite(learner.logger.stats["emdqn_loss"]))
                self.assertEqual(learner.last_target_update_episode, 1)
                self.assertEqual(priorities.shape, (args.batch_size,))
                self.assertTrue(np.isfinite(priorities).all())
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, learner.params)))
                buffer.update_priority(range(args.batch_size), priorities)

    def test_zero_importance_weights_block_q_gradient_but_not_priorities(self) -> None:
        """Verify zero importance weights block q gradient but not priorities.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        pyro.set_rng_seed(12)
        args = config("qmix")
        scheme, groups, batch, _ = make_data(args)
        _, learner, _ = make_learner(args, scheme, groups)
        before = [p.detach().clone() for p in learner.params]
        priorities = learner.train(
            batch[: args.batch_size], 20, 1, per_weights=np.zeros(args.batch_size)
        )
        self.assertTrue((priorities > 0).all())
        for actual, expected in zip(learner.params, before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_unit_importance_weights_preserve_uniform_update(self) -> None:
        """Verify unit importance weights preserve uniform update.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ["qmix", "vdn", "iql", "updet", "maser", "maven", "maddpg"]:
            results = []
            for weights in [None, np.ones(3)]:
                pyro.set_rng_seed(21)
                args = config(name, prioritized_buffer=False)
                scheme, groups, batch, _ = make_data(args)
                mac, learner, _ = make_learner(args, scheme, groups)
                result = learner.train(batch[: args.batch_size], 20, 1, per_weights=weights)
                self.assertIsNone(result)
                results.append([p.detach().clone() for p in mac.parameters()])
            with self.subTest(algorithm=name):
                for actual, expected in zip(*results):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
