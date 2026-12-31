from __future__ import annotations

import ast
import copy
import importlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, Sequence, Tuple, Union
from unittest import mock

import numpy as np
import pyro
import torch
import yaml

from tests.helpers.import_helpers import isolated_project_imports

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


ROOT = Path(__file__).resolve().parents[2]


def load_units() -> Tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Load the real components under test while stubbing unrelated package dependencies.

    Returns:
        Tuple[Any, Any, Any, Any, Any, Any, Any]: Tuple containing
            ``explorer.icesExplorer``, ``learner.icesLearner``, ``buffers``,
            ``per_buffers``, ``registry.REGISTRY``, ``controller.icesController``,
            ``transforms.OneHot`` in that order.
    """
    # Avoid importing optional environment dependencies through the package entry point.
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
    with isolated_project_imports(packages):
        agent = importlib.import_module("pymarlzooplus.modules.agents.rnn_agent")
        packages["pymarlzooplus.modules.agents"].REGISTRY = {"rnn": agent.rnnAgent}
        controller = importlib.import_module("pymarlzooplus.controllers.ices_controller")
        explorer = importlib.import_module("pymarlzooplus.modules.explorers.ices_explorer")
        learner = importlib.import_module("pymarlzooplus.learners.ices_learner")
        buffers = importlib.import_module("pymarlzooplus.components.buffers.regular_buffer")
        per_buffers = importlib.import_module("pymarlzooplus.components.buffers.per_buffer")
        transforms = importlib.import_module("pymarlzooplus.components.data_processing.transforms")
        registry_path = ROOT / "pymarlzooplus/modules/explorers/__init__.py"
        spec = importlib.util.spec_from_file_location(
            "pymarlzooplus.modules.explorers", registry_path
        )
        registry = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = registry
        spec.loader.exec_module(registry)
    return (
        explorer.icesExplorer,
        learner.icesLearner,
        buffers,
        per_buffers,
        registry.REGISTRY,
        controller.icesController,
        transforms.OneHot,
    )


icesExplorer, icesLearner, buffers, per_buffers, EXPLORERS, icesController, OneHot = load_units()


class Logger:
    """Minimal test logger recording statistics without external logging backends."""

    def __init__(self) -> None:
        """Initialize the in-memory statistics recorded by the test logger.

        Returns:
            None: Initializes the instance in place.
        """
        self.stats = []
        self.console_logger = SimpleNamespace(info=lambda message: None)

    def log_stat(self, name: str, value: Union[float, Tensor], t_env: int) -> None:
        """Record a statistic for assertions without invoking external logging services.

        Args:
            name (str): Identifier selecting the environment, algorithm, component, or named
                resource used by this operation.
            value (Union[float, Tensor]): Scalar training statistic captured by the test logger,
                including scalar tensors before conversion.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.

        Returns:
            None: No value is returned.
        """
        self.stats.append((name, value, t_env))


def config(**overrides: Any) -> SimpleNamespace:
    """Build a minimal training configuration and apply the requested test overrides.

    Args:
        overrides (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.

    Returns:
        SimpleNamespace: Build a minimal training configuration and apply the requested test
            overrides.
    """
    with (ROOT / "pymarlzooplus/config/default.yaml").open() as stream:
        values = yaml.safe_load(stream)
    with (ROOT / "pymarlzooplus/config/algs/ices.yaml").open() as stream:
        values.update(yaml.safe_load(stream))
    values.update(
        n_agents=2,
        n_actions=3,
        state_shape=4,
        hidden_dim=8,
        world_latent_dim=2,
        world_action_embed_dim=2,
        mixing_embed_dim=8,
        hypernet_hidden_dim=8,
        batch_size=2,
        buffer_size=8,
        episode_limit=4,
        t_max=100,
        device="cpu",
        use_cuda=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def sample_data(args: SimpleNamespace) -> Tuple[Any, Dict[str, Any], Any, Any]:
    """Construct a small episode batch and replay buffer with valid observation/action fields.

    Args:
        args (SimpleNamespace): Merged algorithm settings used to construct the components
            in this regression fixture.

    Returns:
        Tuple[Any, Dict[str, Any], Any, Any]: Tuple containing ``buffer.scheme``,
            ``groups``, ``batch``, ``buffer`` in that order.
    """
    scheme = {
        "state": {"vshape": args.state_shape},
        "obs": {"vshape": 3, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (args.n_actions,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    batch_size, length = 4, args.episode_limit + 1
    batch = buffers.EpisodeBatch(
        scheme, groups, batch_size, length, preprocess=preprocess, device="cpu"
    )
    terminated = torch.zeros(batch_size, length, 1, dtype=torch.uint8)
    terminated[:, -2] = 1
    batch.update(
        {
            "state": torch.randn(batch_size, length, args.state_shape),
            "obs": torch.randn(batch_size, length, args.n_agents, 3),
            "actions": torch.randint(args.n_actions, (batch_size, length, args.n_agents, 1)),
            "avail_actions": torch.ones(
                batch_size, length, args.n_agents, args.n_actions, dtype=torch.int
            ),
            "reward": torch.randn(batch_size, length, 1),
            "terminated": terminated,
        }
    )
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


def snapshot(module: Module) -> Dict[str, Any]:
    """Clone network state tensors so later optimization cannot mutate the reference snapshot.

    Args:
        module (Module): Neural-network module participating in the operation; target
            modules provide detached learning targets where used.

    Returns:
        Dict[str, Any]: Clone network state tensors so later optimization cannot mutate the
            reference snapshot.
    """
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def changed(before: Sequence[Tensor], module: Module) -> bool:
    """Return whether any network state tensor differs from the saved snapshot.

    Args:
        before (Sequence[Tensor]): Detached copies of parameters before the update, used to
            detect learning changes.
        module (Module): Neural-network module participating in the operation; target
            modules provide detached learning targets where used.

    Returns:
        bool: whether any network state tensor differs from the saved snapshot.
    """
    return any(not torch.equal(before[name], value) for name, value in module.state_dict().items())


def compile_block(name: str, parameters: str, body: Sequence[ast.stmt]) -> Callable[..., Any]:
    """Compile a selected production-code AST block into a callable with explicit test
    dependencies.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        parameters (str): Python parameter-list source inserted into the isolated test
            function definition.
        body (Sequence[ast.stmt]): Production AST statements copied into the isolated
            regression-test function.

    Returns:
        Callable[..., Any]: Compiled fixture callable whose explicit arguments provide the
            production block dependencies.
    """
    wrapper = ast.parse("def {}({}):\n    pass\n".format(name, parameters))
    wrapper.body[0].body = copy.deepcopy(body)
    from pymarlzooplus.utils.learning.exploration_utils import make_explorer_hooks
    from pymarlzooplus.utils.runtime.config_utils import ON_POLICY_LEARNERS

    namespace = {
        "make_explorer_hooks": make_explorer_hooks,
        "ON_POLICY_LEARNERS": ON_POLICY_LEARNERS,
    }
    exec(compile(ast.fix_missing_locations(wrapper), name, "exec"), namespace)
    return namespace[name]


def run_blocks() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    """Extract explorer setup and training dispatch from run.py for focused integration checks.

    Returns:
        Tuple[Callable[..., Any], Callable[..., Any]]: Tuple containing ``setup``,
            ``training`` in that order.
    """
    tree = ast.parse((ROOT / "pymarlzooplus/run.py").read_text())
    run = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_sequential"
    )
    run_body = next(node.body for node in run.body if isinstance(node, ast.Try))
    learner_index = next(
        i
        for i, node in enumerate(run_body)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "learner" for target in node.targets)
    )
    setup_body = run_body[learner_index : learner_index + 3]
    setup_body.append(ast.Return(value=ast.Name(id="learner", ctx=ast.Load())))
    setup = compile_block(
        "setup", "args, mac, buffer, logger, explorer, has_explorer, le_REGISTRY", setup_body
    )
    dispatch = next(
        node
        for node in ast.walk(run)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "train_kwargs" for target in node.targets
        )
    )
    # The replay guard owns the dispatch statements. The logging context
    # above it uses an IfExp whose body is a single Call, not a statement list.
    parent = next(
        node for node in ast.walk(run) if isinstance(node, ast.If) and dispatch in node.body
    )
    dispatch_index = parent.body.index(dispatch)
    training = compile_block(
        "training",
        "args, learner, explorer, episode_sample, runner, episode, buffer, ec_buffer, sample_indices, importance_weights=None",
        [
            next(
                node
                for node in run_body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "explorer_hooks"
                    for target in node.targets
                )
            )
        ]
        + parent.body[dispatch_index:],
    )
    return setup, training


SETUP, TRAINING = run_blocks()


class TestICESExplorer(unittest.TestCase):
    """Check ICES model training, replay integration, parameter isolation, and checkpoint
    restoration.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Limit PyTorch to one CPU thread for these component tests.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def setUp(self) -> None:
        """Clear Pyro parameters and seed its random generators before each test.

        Returns:
            None: No value is returned.
        """
        pyro.clear_param_store()
        pyro.set_rng_seed(12)

    def tearDown(self) -> None:
        """Release per-test resources and reset mutable runtime state before the next test.

        Returns:
            None: No value is returned.
        """
        pyro.clear_param_store()

    def test_registry_and_configuration(self) -> None:
        """Verify registry and configuration.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config()
        self.assertTrue(args.has_explorer)
        self.assertEqual(args.world_lr_decay_mode, "original")
        self.assertIs(EXPLORERS[args.explorer], icesExplorer)
        self.assertIn("eoi", EXPLORERS)
        self.assertIn("maven", EXPLORERS)
        self.assertNotIn("statepredbl", EXPLORERS)
        self.assertNotIn("statepredcvae", EXPLORERS)

    def test_shared_setup_preserves_internally_managed_explorers(self) -> None:
        """Verify shared setup preserves internally managed explorers.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        internal, external = object(), object()
        for enabled in [False, True]:
            learner = SimpleNamespace(explorer=internal)
            mac = SimpleNamespace()
            actual = SETUP(
                SimpleNamespace(learner="dummy"),
                mac,
                SimpleNamespace(scheme={}),
                Logger(),
                external,
                enabled,
                {"dummy": lambda *args: learner},
            )
            self.assertIs(actual.explorer, external if enabled else internal)
            self.assertIs(mac.learner, actual)

    def test_real_world_updates_with_regular_and_prioritized_replay(self) -> None:
        """Verify real world updates with regular and prioritized replay.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for prioritized in [False, True]:
            with self.subTest(prioritized=prioritized):
                args = config(prioritized_buffer=prioritized)
                scheme, groups, batch, buffer = sample_data(args)
                explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                before_global = snapshot(explorer.world_bl_global)
                before_local = snapshot(explorer.world_bl_local)
                before_generation = snapshot(explorer.world_model.generation_net)
                priorities = (
                    [buffer.proportional.tree.get_val(i) for i in range(4)] if prioritized else None
                )
                with mock.patch.object(buffer, "sample", wraps=buffer.sample) as sampling:
                    explorer.train(buffer, 20)
                self.assertEqual(sampling.call_count, args.world_train_steps)
                self.assertTrue(changed(before_global, explorer.world_bl_global))
                self.assertTrue(changed(before_local, explorer.world_bl_local))
                self.assertTrue(changed(before_generation, explorer.world_model.generation_net))
                self.assertTrue(explorer.world_flag)
                self.assertTrue(
                    all(
                        torch.isfinite(parameter).all()
                        for parameter in explorer.world_model.parameters()
                    )
                )
                if prioritized:
                    np.testing.assert_allclose(
                        priorities, [buffer.proportional.tree.get_val(i) for i in range(4)]
                    )
                rewards = explorer.get_intrinsic_rewards(batch)
                self.assertEqual(tuple(rewards.shape), (4, args.episode_limit, args.n_agents))
                self.assertFalse(rewards.requires_grad)
                self.assertTrue(torch.isfinite(rewards).all())
                self.assertTrue(
                    all(
                        parameter.device.type == "cpu"
                        for parameter in explorer.world_model.parameters()
                    )
                )

    def test_configurable_update_count(self) -> None:
        """Verify configurable update count.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for steps in [0, 3]:
            with self.subTest(steps=steps):
                args = config(world_train_steps=steps)
                scheme, groups, batch, buffer = sample_data(args)
                explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                before = snapshot(explorer.world_model)
                with mock.patch.object(buffer, "sample", wraps=buffer.sample) as sampling:
                    explorer.train(buffer, 20)
                self.assertEqual(sampling.call_count, steps)
                self.assertEqual(explorer.world_flag, steps % 2 == 0)
                self.assertEqual(changed(before, explorer.world_model), steps > 0)

    def test_unit_decay_keeps_both_variational_models_learning(self) -> None:
        """Verify that disabling decay keeps the configured rate on both branches.

        Returns:
            None. Each prior learns from a real Pyro update at the budget boundary.
            Baselines have separate optimizers and cannot satisfy these checks.
        """
        for mode in ("original", "env_steps"):
            with self.subTest(mode=mode):
                args = config(world_lr_decay_mode=mode, world_lr_decay_factor=1)
                scheme, groups, _, buffer = sample_data(args)
                explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                model = explorer.world_model
                priors = (model.prior_net_global, model.prior_net_local)
                before = [snapshot(prior) for prior in priors]
                explorer.train(buffer, args.t_max)
                for prior, saved in zip(priors, before):
                    self.assertTrue(changed(saved, prior))
                    self.assertTrue(all(torch.isfinite(p).all() for p in prior.parameters()))
                for optimizer in (explorer.world_optimizer_global, explorer.world_optimizer_local):
                    self.assertTrue(optimizer.optim_objs)
                    for live in optimizer.optim_objs.values():
                        self.assertEqual(live.param_groups[0]["lr"], args.world_lr)

    def test_decay_supports_budgets_shorter_than_one_episode(self) -> None:
        """Check short/zero budgets, prediction horizons, and unchanged long-run decay.

        Returns:
            None: Asserts the global/local optimizers receive the expected decay,
            including the single-episode floor used by simulator smoke tests.
        """
        for budget, horizon, expected_steps in (
            (0, 1, 1),
            (10, 1, 1),
            (10, 3, 3),
            (119, 1, 9),
            (120, 1, 10),
        ):
            with self.subTest(budget=budget, horizon=horizon):
                args = config(t_max=budget, episode_limit=12, world_prediction_horizon=horizon)
                scheme, groups, _, _ = sample_data(args)
                explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                expected_decay = args.world_lr_decay_factor ** (1 / expected_steps)
                for optimizer in (explorer.world_optimizer_global, explorer.world_optimizer_local):
                    self.assertAlmostEqual(optimizer.pt_optim_args["lrd"], expected_decay)

    def test_world_lr_modes_and_logging(self) -> None:
        """Check the rates used by real Pyro optimizers and forwarded to W&B.

        Returns:
            None. Every horizon steps each branch's optimizer in original mode.
            In env_steps mode a second replay draw at the same time leaves the
            rate unchanged. Baseline optimizers keep their own fixed rates.
        """
        from pymarlzooplus.utils.logger_utils import Logger as TrainingLogger

        for mode in ("original", "env_steps"):
            with self.subTest(mode=mode):
                args = config(
                    world_lr_decay_mode=mode,
                    world_prediction_horizon=3,
                    learner_log_interval=1,
                )
                scheme, groups, _, buffer = sample_data(args)
                logger = TrainingLogger(mock.Mock())
                logger.use_wandb = True
                logger._wandb_run = mock.Mock()
                explorer = icesExplorer(scheme, groups, args, args.episode_limit, logger)
                before = snapshot(explorer.world_model)
                # First fit at 20, midpoint at 60, then hit and exceed the budget.
                draws = ((20, 0.0), (60, 0.5), (60, 0.5), (100, 1.0), (120, 1.0))
                for draw, (step, progress) in enumerate(draws, start=1):
                    explorer.train(buffer, step)
                    # Three steps per branch out of 25 * 3 planned in original mode.
                    exponent = draw / 25 if mode == "original" else progress
                    expected = args.world_lr * args.world_lr_decay_factor**exponent
                    for optimizer, branch in (
                        (explorer.world_optimizer_global, "global"),
                        (explorer.world_optimizer_local, "local"),
                    ):
                        self.assertTrue(optimizer.optim_objs)
                        for live in optimizer.optim_objs.values():
                            group = live.param_groups[0]
                            self.assertAlmostEqual(group["lr"], expected, places=14)
                        # The second draw at 60 is below the logging interval.
                        if draw != 3:
                            key = "world_lr_" + branch
                            stamp, rate = logger.stats[key][-1]
                            self.assertEqual(stamp, step)
                            self.assertAlmostEqual(rate, expected, places=14)
                            logger._wandb_run.log.assert_any_call({key: rate}, step=step)
                for branch in ("global", "local"):
                    self.assertEqual(len(logger.stats["world_lr_" + branch]), 4)
                for baseline in (
                    explorer.world_bl_optimizer_global,
                    explorer.world_bl_optimizer_local,
                ):
                    self.assertEqual(baseline.param_groups[0]["lr"], args.world_baseline_lr)
                self.assertTrue(changed(before, explorer.world_model))
                self.assertTrue(
                    all(torch.isfinite(p).all() for p in explorer.world_model.parameters())
                )

    def test_env_steps_ignores_empty_samples_and_clamps_short_budgets(self) -> None:
        """Start the shared schedule on the first nonempty horizon, including short runs.

        Returns:
            None. Empty replay rows neither trigger logging nor consume warm-up.
            If no training budget remains, even the first update uses the final rate.
        """
        for first in (20, 100, 110):
            with self.subTest(first=first):
                args = config(world_lr_decay_mode="env_steps")
                scheme, groups, batch, buffer = sample_data(args)
                logger = Logger()
                explorer = icesExplorer(scheme, groups, args, args.episode_limit, logger)
                empty = copy.deepcopy(batch)
                empty["filled"].zero_()
                with pyro.get_param_store().scope(explorer._param_store_state):
                    explorer._train_world(empty, 5)
                self.assertFalse(logger.stats)
                explorer.train(buffer, first)
                expected = args.world_lr
                if first >= args.t_max:
                    expected *= args.world_lr_decay_factor
                rates = [value for key, value, _ in logger.stats if key.startswith("world_lr_")]
                self.assertEqual(rates, [expected, expected])

    def test_short_budget_runs_real_world_and_policy_updates(self) -> None:
        """Exercise the exact ten-step budget and twelve-step limit used by simulator CI.

        Returns:
            None: Requires both world-model and policy parameters to change after
            real optimizer steps and checks that world-model parameters stay finite.
        """
        args = config(t_max=10, episode_limit=12)
        scheme, groups, batch, buffer = sample_data(args)
        explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        before = snapshot(explorer.world_model)
        explorer.train(buffer, 12)
        self.assertTrue(changed(before, explorer.world_model))
        mac = icesController(scheme, groups, args)
        learner = icesLearner(mac, scheme, Logger(), args)
        learner.explorer = explorer
        before_policy = snapshot(mac.agent)
        learner.train(batch, 12, 0)
        self.assertTrue(changed(before_policy, mac.agent))
        self.assertTrue(all(torch.isfinite(p).all() for p in explorer.world_model.parameters()))

    def test_controller_schedules_exploration_without_rollout_diagnostics(self) -> None:
        """Exercise the real selector through decay, its floor and evaluation.

        Returns:
            None. The selector receives the scheduled probability without the
            controller reading tensor scalars or calculating rollout entropy.
        """
        args = config(intrinsic_action_prob_start=0.8, intrinsic_action_prob_finish=0.1)
        scheme, groups, batch, _ = sample_data(args)
        mac = icesController(scheme, groups, args)
        selector = mac.action_selector
        cases = ((0, False, 0.8), (50, False, 0.4), (100, False, 0.1), (50, True, 0.0))
        with mock.patch.object(selector, "select_action", wraps=selector.select_action) as select:
            for step, evaluation, expected in cases:
                with self.subTest(step=step, evaluation=evaluation):
                    mac.init_hidden(batch.batch_size)
                    with torch.no_grad(), mock.patch.object(
                        torch.Tensor, "item", side_effect=AssertionError("Rollout scalar read")
                    ), mock.patch.object(
                        torch.distributions.Categorical,
                        "entropy",
                        side_effect=AssertionError("Rollout entropy"),
                    ):
                        _, extras = mac.select_actions(batch, 0, step, test_mode=evaluation)
                    self.assertEqual(extras, {})
                    self.assertAlmostEqual(select.call_args.kwargs["int_ratio"], expected)

    def test_constant_intrinsic_schedule_selects_the_requested_policy(self) -> None:
        """Distinguish both policies using fixed action heads and no epsilon exploration.

        Returns:
            None. Zero selects the extrinsic action throughout training, one
            selects the intrinsic action, and evaluation always uses the former.
        """
        for probability in (0, 1):
            args = config(
                epsilon_start=0,
                epsilon_finish=0,
                intrinsic_action_prob_start=probability,
                intrinsic_action_prob_finish=probability,
            )
            scheme, groups, batch, _ = sample_data(args)
            mac = icesController(scheme, groups, args)
            with torch.no_grad():
                # Make each policy choose a different legal action with certainty.
                for action, agent in enumerate((mac.agent, mac.int_agent)):
                    agent.fc2.weight.zero_()
                    agent.fc2.bias.zero_()
                    agent.fc2.bias[action] = 1000.0
                for step, evaluation in ((0, False), (args.t_max, False), (0, True)):
                    with self.subTest(probability=probability, step=step, evaluation=evaluation):
                        mac.init_hidden(batch.batch_size)
                        actions, _ = mac.select_actions(batch, 0, step, test_mode=evaluation)
                        expected = 0 if evaluation else probability
                        self.assertTrue(torch.equal(actions, torch.full_like(actions, expected)))

    def test_policy_training_reads_shared_explorer_without_updating_it(self) -> None:
        """Verify policy training reads shared explorer without updating it.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for use_rnn in [True, False]:
            with self.subTest(use_rnn=use_rnn):
                args = config(use_rnn=use_rnn)
                scheme, groups, batch, buffer = sample_data(args)
                explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                mac = icesController(scheme, groups, args)
                learner = SETUP(
                    args, mac, buffer, Logger(), explorer, True, {"ices_learner": icesLearner}
                )
                critic_inputs = mac._build_int_inputs(batch, 0)
                hidden = torch.randn(
                    batch.batch_size, args.n_agents, args.hidden_dim, requires_grad=True
                )
                values, next_hidden = learner.int_critic(critic_inputs, hidden)
                self.assertEqual(tuple(values.shape), (batch.batch_size, args.n_agents, 1))
                self.assertEqual(tuple(next_hidden.shape), tuple(hidden.shape))
                (history_gradient,) = torch.autograd.grad(values.sum(), hidden, allow_unused=True)
                if use_rnn:
                    self.assertIsNotNone(history_gradient)
                    self.assertTrue(history_gradient.abs().sum() > 0)
                else:
                    self.assertIsNone(history_gradient)
                world_before = snapshot(explorer.world_model)
                policy_before = snapshot(mac.agent)
                intrinsic_before = snapshot(mac.int_agent)
                critic_before = snapshot(learner.int_critic)
                with mock.patch.object(
                    explorer, "get_intrinsic_rewards", wraps=explorer.get_intrinsic_rewards
                ) as rewards:
                    result = learner.train(batch, 20, 1)
                self.assertIsNone(result)
                rewards.assert_called_once_with(batch)
                self.assertTrue(changed(policy_before, mac.agent))
                self.assertTrue(changed(intrinsic_before, mac.int_agent))
                self.assertTrue(changed(critic_before, learner.int_critic))
                self.assertFalse(changed(world_before, explorer.world_model))
                self.assertFalse(hasattr(learner, "world_model"))
                self.assertFalse(hasattr(learner, "train_world_from_buffer"))
                batch["avail_actions"][:, 0, :, 0] = 0
                for test_mode in [False, True]:
                    mac.init_hidden(batch.batch_size)
                    modes = mac.agent.training, mac.int_agent.training
                    with torch.no_grad():
                        actions, extras = mac.select_actions(
                            batch, 0, 20, bs=slice(0, 2), test_mode=test_mode
                        )
                    self.assertEqual(tuple(actions.shape), (2, args.n_agents))
                    self.assertEqual(
                        tuple(mac.hidden_states.shape),
                        (batch.batch_size, args.n_agents, args.hidden_dim),
                    )
                    self.assertEqual(
                        tuple(mac.int_hidden_states.shape),
                        (batch.batch_size, args.n_agents, args.hidden_dim),
                    )
                    available = batch["avail_actions"][:2, 0].gather(-1, actions.unsqueeze(-1))
                    self.assertTrue(available.all())
                    self.assertEqual((mac.agent.training, mac.int_agent.training), modes)
                    self.assertEqual(extras, {})

    def test_actual_per_training_dispatch(self) -> None:
        """Verify actual per training dispatch.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config(prioritized_buffer=True)
        scheme, groups, batch, buffer = sample_data(args)
        explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        learner = SETUP(
            args,
            icesController(scheme, groups, args),
            buffer,
            Logger(),
            explorer,
            True,
            {"ices_learner": icesLearner},
        )
        indices, sample, importance_weights = buffer.sample(args.batch_size, beta=1)
        before = [buffer.proportional.tree.get_val(i) for i in range(4)]
        with mock.patch.object(buffer, "update_priority", wraps=buffer.update_priority) as update:
            with mock.patch.object(explorer, "train", wraps=explorer.train) as train_world:
                TRAINING(
                    args,
                    learner,
                    explorer,
                    sample,
                    SimpleNamespace(t_env=20),
                    1,
                    buffer,
                    None,
                    indices,
                    importance_weights,
                )
        update.assert_called_once()
        train_world.assert_called_once_with(buffer, 20)
        priority_indices, priorities = update.call_args.args
        self.assertEqual(priorities.shape, (args.batch_size,))
        self.assertTrue(np.isfinite(priorities).all())
        for index in set(priority_indices):
            value = max(p for i, p in zip(priority_indices, priorities) if i == index)
            before[index] = max(value, buffer.proportional.epsilon) ** args.prioritized_buffer_alpha
        np.testing.assert_allclose(before, [buffer.proportional.tree.get_val(i) for i in range(4)])

    def test_training_dispatch_uses_explorer_setting(self) -> None:
        """Verify training dispatch uses explorer setting.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name, explorer_name, expected_calls in [
            ("custom_run", "ices", 1),
            ("ices", None, 0),
            ("ices", "eoi", 0),
        ]:
            with self.subTest(name=name, explorer=explorer_name):
                args = SimpleNamespace(
                    name=name,
                    learner="ices_learner",
                    explorer=explorer_name,
                    prioritized_buffer=False,
                )
                learner, explorer, buffer = mock.Mock(), mock.Mock(), object()
                TRAINING(
                    args,
                    learner,
                    explorer,
                    object(),
                    SimpleNamespace(t_env=20),
                    1,
                    buffer,
                    None,
                    None,
                )
                self.assertEqual(explorer.train.call_count, expected_calls)
                learner.train.assert_called_once()

    def test_parameter_stores_are_isolated(self) -> None:
        """Verify parameter stores are isolated.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        outside = pyro.param("outside", torch.tensor(7.0))
        args = config()
        scheme, groups, batch, buffer = sample_data(args)
        first = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        second = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        second_before = snapshot(second.world_model)
        first.train(buffer, 20)
        first.get_intrinsic_rewards(batch)
        self.assertFalse(changed(second_before, second.world_model))
        self.assertEqual(list(pyro.get_param_store().keys()), ["outside"])
        self.assertIs(pyro.param("outside"), outside)

    def test_resave_preserves_lazy_optimizers_and_next_update(self) -> None:
        """Resume across zero or one alternating update before saving again.

        Returns:
            None. Compare both sets of moments and the next seeded world-model step.
        """
        args = config(world_train_steps=1)
        scheme, groups, _, buffer = sample_data(args)
        trained = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        trained.train(buffer, 10)
        trained.train(buffer, 20)
        with tempfile.TemporaryDirectory() as directory:
            trained.save_models(directory)
            path = Path(directory) / "ices_explorer.th"
            baseline = torch.load(path, weights_only=True)
            for name in ("world_optimizer_local", "world_optimizer_global"):
                self.assertTrue(baseline[name])
            for steps in (0, 1):
                with self.subTest(steps=steps):
                    restored = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                    restored.load_models(directory)
                    if steps:
                        restored.train(buffer, 30)
                    restored.save_models(directory)
                    resaved = torch.load(path, weights_only=True)
                    torch.testing.assert_close(
                        resaved["world_optimizer_local"], baseline["world_optimizer_local"]
                    )
                    if not steps:
                        torch.testing.assert_close(resaved, baseline)
                    else:
                        with pyro.get_param_store().scope(restored._param_store_state):
                            live = restored.world_optimizer_global.get_state()
                        torch.testing.assert_close(resaved["world_optimizer_global"], live)

                    resumed = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                    resumed.load_models(directory)
                    for explorer in (restored, resumed):
                        pyro.set_rng_seed(72)
                        explorer.train(buffer, 40)
                    torch.testing.assert_close(
                        resumed.world_model.state_dict(), restored.world_model.state_dict()
                    )

    def test_env_steps_resumes_after_unequal_branch_updates(self) -> None:
        """Check lazy optimizer restoration and a change of budget after replay warm-up.

        Returns:
            None. Immediate resaves retain both branches' moments. Each branch uses
            its own most recent update time and the same original start time, even
            when logging is infrequent and the next update is on the other branch.
        """
        args = config(world_lr_decay_mode="env_steps", world_train_steps=1)
        scheme, groups, _, buffer = sample_data(args)
        trained = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        for step in (20, 40, 60):
            trained.train(buffer, step)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ices_explorer.th"
            trained.save_models(directory)
            saved = torch.load(path, weights_only=True)
            resumed = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
            resumed.load_models(directory)
            resumed.save_models(directory)
            torch.testing.assert_close(torch.load(path, weights_only=True), saved)
            for explorer in (trained, resumed):
                pyro.set_rng_seed(72)
                explorer.train(buffer, 80)
            torch.testing.assert_close(
                resumed.world_model.state_dict(), trained.world_model.state_dict()
            )

            # Reopen the step-60 file under a longer schedule. The last logged
            # global step was 20, but its latest optimizer step was 60.
            settings = config(
                world_lr_decay_mode="env_steps",
                world_train_steps=1,
                world_lr=0.0008,
                world_lr_decay_factor=0.0625,
                t_max=180,
            )
            updated = icesExplorer(scheme, groups, settings, args.episode_limit, Logger())
            with self.assertLogs("pymarlzooplus", level="WARNING"):
                updated.load_models(directory)
            updated.save_models(directory)
            immediate = torch.load(path, weights_only=True)
            for branch, progress in (("global", 0.25), ("local", 0.125)):
                key = "world_optimizer_" + branch
                expected = settings.world_lr * settings.world_lr_decay_factor**progress
                for name, state in immediate[key].items():
                    torch.testing.assert_close(state["state"], saved[key][name]["state"])
                    group = state["param_groups"][0]
                    self.assertAlmostEqual(group["lr"], expected, places=14)
                    self.assertEqual(group["lrd"], 1.0)

            # Local first consumes its pending moments at the midpoint. Global
            # remains pending until its own first call three quarters of the way in.
            for step, optimizer, rate in (
                (100, updated.world_optimizer_local, 0.0002),
                (140, updated.world_optimizer_global, 0.0001),
            ):
                updated.train(buffer, step)
                self.assertTrue(optimizer.optim_objs)
                for live in optimizer.optim_objs.values():
                    self.assertAlmostEqual(live.param_groups[0]["lr"], rate, places=14)

    def test_switch_from_original_decay_with_and_without_saved_times(self) -> None:
        """Check the env_steps origin when switching modes at a checkpoint.

        Returns:
            None. Preserve the first update time across mode changes. Reject
            missing or contradictory clocks before changing live weights.
        """
        args = config()
        scheme, groups, _, buffer = sample_data(args)
        original = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        original.train(buffer, 20)
        settings = config(world_lr_decay_mode="env_steps")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ices_explorer.th"
            original.save_models(directory)
            resumed = icesExplorer(scheme, groups, settings, args.episode_limit, Logger())
            with self.assertLogs("pymarlzooplus", level="WARNING"):
                resumed.load_models(directory)
            resumed.train(buffer, 60)
            expected = settings.world_lr * 0.1
            for optimizer in (resumed.world_optimizer_global, resumed.world_optimizer_local):
                self.assertTrue(optimizer.optim_objs)
                for live in optimizer.optim_objs.values():
                    group = live.param_groups[0]
                    self.assertEqual(group["lrd"], 1.0)
                    self.assertAlmostEqual(group["lr"], expected, places=14)

            saved = torch.load(path, weights_only=True)
            missing = dict(saved)
            del missing["world_start_t"], missing["world_last_t"]
            for invalid in (
                missing,
                dict(saved, world_start_t=None),
                dict(saved, world_last_t={"global": 20}),
                dict(saved, world_log_stats_t={"global": 21, "local": 20}),
                dict(saved, world_log_stats_t={"global": True, "local": 20}),
            ):
                torch.save(invalid, path)
                with mock.patch.object(resumed.world_model, "load_state_dict") as install:
                    with self.assertRaisesRegex(ValueError, "ICES .*world-model"):
                        resumed.load_models(directory)
                    install.assert_not_called()

    def test_world_reports_after_interval_change_during_warmup(self) -> None:
        """Resume ICES before either fit and between the first two branch updates.

        Returns:
            None. An increased interval cannot delay an untrained branch's first
            report. A previously trained branch waits for its own next deadline.
            An immediate resave must preserve that distinction.
        """
        args = config(world_train_steps=1, learner_log_interval=1, t_max=180)
        scheme, groups, _, buffer = sample_data(args)
        settings = config(world_train_steps=1, learner_log_interval=100, t_max=180)
        for partial in (False, True):
            with self.subTest(partial=partial), tempfile.TemporaryDirectory() as directory:
                source = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
                if partial:
                    source.train(buffer, 20)
                source.save_models(directory)
                logger = Logger()
                resumed = icesExplorer(scheme, groups, settings, args.episode_limit, logger)
                resumed.load_models(directory)
                resumed.save_models(directory)
                resumed.load_models(directory)
                if not partial:
                    resumed.train(buffer, 20)
                # Local first fits at 30. At 120 the local branch has waited
                # only 90 steps, while global has waited the full 100.
                for step in (30, 40, 120, 120, 130):
                    resumed.train(buffer, step)
                for branch, expected in (
                    ("global", [120] if partial else [20, 120]),
                    ("local", [30, 130]),
                ):
                    for metric in ("world_lr_", "pred_loss_", "pred_bl_loss_"):
                        steps = [t for key, _, t in logger.stats if key == metric + branch]
                        self.assertEqual(steps, expected)

    def test_world_clipping_switch_survives_resume(self) -> None:
        """Toggle clipping across ICES checkpoint restores before and after Pyro steps.

        Returns:
            None. The new setting reaches both world branches immediately without
            losing their moments. Unclipped baseline and variational updates still
            produce finite, nonzero gradients despite both configured limits being zero.
        """
        args = config(world_train_steps=2, world_prediction_horizon=1, learner_log_interval=1)
        scheme, groups, _, buffer = sample_data(args)
        previous = None
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ices_explorer.th"
            for step, enabled in enumerate((True, False, True), start=1):
                settings = copy.copy(args)
                settings.use_grad_norm_clip = enabled
                if not enabled:
                    settings.grad_norm_clip = 0
                    settings.world_grad_clip = 0
                bound = args.world_grad_clip if enabled else float("inf")
                logger = Logger()
                explorer = icesExplorer(scheme, groups, settings, args.episode_limit, logger)
                if previous is not None:
                    with self.assertLogs("pymarlzooplus", level="WARNING"):
                        explorer.load_models(directory)
                    explorer.save_models(directory)
                    pending = torch.load(path, weights_only=True)
                    for branch in ("global", "local"):
                        key = "world_optimizer_" + branch
                        self.assertEqual(pending[key].keys(), previous[key].keys())
                        for name, state in pending[key].items():
                            torch.testing.assert_close(state["state"], previous[key][name]["state"])
                            self.assertEqual(state["param_groups"][0]["clip_norm"], bound)

                with mock.patch.object(
                    torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
                ) as clip:
                    explorer.train(buffer, step * 10)
                self.assertEqual(clip.call_count, 2 if enabled else 0)
                stats = {name: value for name, value, _ in logger.stats}
                explorer.save_models(directory)
                previous = torch.load(path, weights_only=True)
                for branch in ("global", "local"):
                    for metric in ("world_grad_norm_", "world_bl_grad_norm_"):
                        self.assertTrue(0 < stats[metric + branch] < float("inf"))
                    slots = previous["world_optimizer_" + branch]
                    self.assertTrue(slots)
                    for state in slots.values():
                        self.assertEqual(state["param_groups"][0]["clip_norm"], bound)

    def test_resume_applies_world_settings_after_unequal_branch_updates(self) -> None:
        """Check effective rates for live and deferred global and local Pyro slots.

        Returns:
            None. Immediate resaves retain moments, clipping and the new schedule.
            Each branch then advances independently from its completed horizons.
        """
        args = config(world_train_steps=1, world_prediction_horizon=2)
        scheme, groups, _, buffer = sample_data(args)
        trained = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        for step in (10, 20, 30):
            trained.train(buffer, step)
        settings = config(
            world_train_steps=1,
            world_prediction_horizon=2,
            world_baseline_lr=0.0007,
            optim_eps=0.00003,
            weight_decay=0.004,
            world_lr=0.0008,
            world_lr_decay_factor=0.1,
            world_grad_clip=0.21,
        )
        horizons = settings.t_max // settings.episode_limit * settings.world_prediction_horizon
        decay = settings.world_lr_decay_factor ** (1 / horizons)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ices_explorer.th"
            trained.save_models(directory)
            saved = torch.load(path, weights_only=True)
            restored = icesExplorer(scheme, groups, settings, settings.episode_limit, Logger())
            with self.assertLogs("pymarlzooplus", level="WARNING") as logs:
                restored.load_models(directory)
            self.assertIn("clip_norm", " ".join(logs.output))
            self.assertIn("lrd", " ".join(logs.output))
            restored.save_models(directory)
            immediate = torch.load(path, weights_only=True)
            for branch, count in (("global", 4), ("local", 2)):
                baseline = "world_bl_optimizer_" + branch
                torch.testing.assert_close(immediate[baseline]["state"], saved[baseline]["state"])
                group = immediate[baseline]["param_groups"][0]
                self.assertEqual(group["lr"], settings.world_baseline_lr)
                self.assertEqual(group["eps"], settings.optim_eps)
                self.assertEqual(group["weight_decay"], settings.weight_decay)
                key = "world_optimizer_" + branch
                self.assertEqual(immediate[key].keys(), saved[key].keys())
                for name, state in immediate[key].items():
                    torch.testing.assert_close(state["state"], saved[key][name]["state"])
                    group = state["param_groups"][0]
                    self.assertAlmostEqual(group["lr"], settings.world_lr * decay**count, places=14)
                    self.assertEqual(group["clip_norm"], settings.world_grad_clip)
                    self.assertEqual(group["lrd"], decay)

            # The next call trains the local branch only. The global entries
            # must survive a second load and resave without a second decay.
            restored.load_models(directory)
            restored.train(buffer, 40)
            restored.save_models(directory)
            updated = torch.load(path, weights_only=True)
            torch.testing.assert_close(
                updated["world_optimizer_global"], immediate["world_optimizer_global"]
            )
            for state in updated["world_optimizer_local"].values():
                rate = state["param_groups"][0]["lr"]
                self.assertAlmostEqual(rate, settings.world_lr * decay**4, places=14)

    def test_checkpoint_round_trip_and_resumed_updates(self) -> None:
        """Verify checkpoint round trip and resumed updates.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        args = config(world_train_steps=3)
        scheme, groups, batch, buffer = sample_data(args)
        explorer = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
        explorer.train(buffer, 20)
        expected = snapshot(explorer.world_model)
        with tempfile.TemporaryDirectory() as directory:
            explorer.save_models(directory)
            restored = icesExplorer(scheme, groups, args, args.episode_limit, Logger())
            restored.load_models(directory)
        self.assertEqual(restored.world_flag, explorer.world_flag)
        self.assertEqual(restored.world_log_stats_t, explorer.world_log_stats_t)
        for name, value in restored.world_model.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        self.assertTrue(restored.world_bl_optimizer_global.state_dict()["state"])
        self.assertTrue(restored.world_bl_optimizer_local.state_dict()["state"])
        restored.train(buffer, 40)
        self.assertTrue(changed(expected, restored.world_model))
        self.assertTrue(torch.isfinite(restored.get_intrinsic_rewards(batch)).all())
        with pyro.get_param_store().scope(restored._param_store_state):
            self.assertTrue(restored.world_optimizer_global.get_state())
            self.assertTrue(restored.world_optimizer_local.get_state())


if __name__ == "__main__":
    unittest.main()
