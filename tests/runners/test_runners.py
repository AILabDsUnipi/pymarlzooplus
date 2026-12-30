from __future__ import annotations

import threading
import unittest
import weakref
from contextlib import contextmanager
from multiprocessing import Pipe
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from unittest import mock

import numpy as np
import torch

from pymarlzooplus.utils.runtime.evaluation import EvaluationStreams
from tests.components.test_prioritized_replay import OneHot
from tests.helpers.component_helpers import (
    Logger,
    load_modules,
    make_case,
    make_learner,
    seed_everything,
    small_args,
    train_case,
)
from tests.helpers.contract_environment import ContractEnvironment, indexed_worker_factory

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.runners.parallel_runner import ParallelRunner
    from tests.helpers.component_helpers import AlgorithmCase


class BoundedConnection:
    """Bound worker receives so a broken protocol cannot hang the test suite.

    Args:
        connection (Connection): One endpoint of a real multiprocessing pipe.

    Attributes:
        connection (Connection): Wrapped endpoint; send/close retain pipe semantics.
    """

    def __init__(self, connection: Connection, owns_connection: bool = True) -> None:
        """Retain the pipe endpoint whose receive wait will be bounded.

        Args:
            connection (Connection): Endpoint owned by this wrapper.
            owns_connection (bool): Close the actual handle when this proxy closes.
                Thread fixtures transfer ownership to a child proxy without duplicating
                an OS handle; real subprocess ownership is tested separately.

        Returns:
            None: Stores the endpoint without reading or writing it.
        """
        self.connection = connection
        self.owns_connection = owns_connection

    def recv(self) -> Any:
        """Read the next worker-protocol message within the test timeout.

        Returns:
            Any: Command-dependent payload, such as a transition mapping or stats.

        Raises:
            TimeoutError: No worker response arrives within five seconds.
        """
        if not self.connection.poll(5):
            raise TimeoutError("Environment worker did not answer within five seconds")
        return self.connection.recv()

    def send(self, value: Any) -> None:
        """Send a command or response without altering the worker protocol.

        Args:
            value (Any): Pickleable command tuple or worker response payload.

        Returns:
            None: Writes the payload to the underlying pipe endpoint.
        """
        self.connection.send(value)

    def close(self) -> None:
        """Release the wrapped endpoint using the real pipe close behavior.

        Returns:
            None: The underlying connection becomes closed.
        """
        if self.owns_connection:
            self.connection.close()


class ThreadWorker(threading.Thread):
    """Host the real worker loop in fast CPU contracts with explicit endpoint ownership.

    Args:
        target: Production env_worker entry point.
        args: Child connection, serialized environment factory, and optional encoder.
        daemon: Match production lifetime settings for the test-hosted worker.
    """

    def __init__(self, target: Callable[..., None], args: Tuple[Any, ...], daemon: bool) -> None:
        """Give the worker an owning proxy distinct from the parent's non-owning copy.

        Args:
            target: Function serving the production request/reply protocol.
            args: Worker arguments whose first element wraps the real pipe endpoint.
            daemon: Whether the test thread should be a daemon.

        Returns:
            None: Prepares a thread; normal Thread.start performs the actual launch.
        """
        child = BoundedConnection(args[0].connection)
        super().__init__(target=target, args=(child, *args[1:]), daemon=daemon)

    @property
    def exitcode(self) -> Optional[int]:
        """Expose the successful-exit convention needed by the real runner monitor.

        Returns:
            Optional[int]: None while running, otherwise zero. Abrupt process exits
            and termination are exercised by the separate spawned-worker regressions.
        """
        return None if self.is_alive() else 0


def bounded_pipe() -> Tuple[BoundedConnection, BoundedConnection]:
    """Create a real bidirectional pipe with timeout-aware receive endpoints.

    Returns:
        Tuple[BoundedConnection, BoundedConnection]: Parent and worker endpoints
        suitable for the production runner's messaging interface.
    """
    parent, worker = Pipe()
    return BoundedConnection(parent), BoundedConnection(worker, owns_connection=False)


@contextmanager
def runner_case(
    name: str,
    parallel: bool = False,
    time_limit: bool = False,
    batch_size_run: Optional[int] = None,
    **overrides: Any,
) -> Iterator[Tuple[AlgorithmCase, Union[EpisodeRunner, ParallelRunner]]]:
    """Wire real algorithm components to the deterministic environment and pipe protocol.

    Args:
        name (str): Algorithm configuration used to create the real controller/learner.
        parallel (bool): Use thread-hosted workers instead of one inline environment.
        time_limit (bool): Preserve bootstrap values at the fixture's episode endings.
        batch_size_run (Optional[int]): Collection batch size; defaults to two for
            parallel collection and one for the episode runner, which requires one.
        **overrides: Explicit learner, selector and explorer options for this rollout.

    Yields:
        Tuple: Component case and configured production runner. Exiting the context
        closes the runner, joins worker threads, and closes parent pipe endpoints.

    Raises:
        AssertionError: A worker remains alive after the bounded cleanup wait.
    """
    if batch_size_run is None:
        batch_size_run = 2 if parallel else 1
    case = make_case(name, batch_size_run=batch_size_run, render=False, **overrides)
    case.args.env = "contract_env"
    case.args.env_args = dict(seed=0, time_limit=time_limit)
    case.args.test_nepisode = case.args.batch_size_run
    episode_module, parallel_module = load_modules(
        "runners.episode_runner", "runners.parallel_runner"
    )
    context = SimpleNamespace(Process=ThreadWorker, Pipe=bounded_pipe)
    # A previous simulator test may already have imported the real registry.
    # Patch the binding read by this runner and restore it on every exit.
    module = parallel_module if parallel else episode_module
    factory = (
        indexed_worker_factory(ContractEnvironment, batch_size_run)
        if parallel
        else ContractEnvironment
    )
    registry = {"contract_env": factory}
    with mock.patch.object(module, "env_REGISTRY", registry), mock.patch.object(
        parallel_module, "get_context", return_value=context
    ):
        cls = parallel_module.ParallelRunner if parallel else episode_module.EpisodeRunner
        runner = cls(case.args, Logger())
        scheme = {
            key: value
            for key, value in case.batch.scheme.items()
            if key not in ("filled", "actions_onehot")
        }
        runner.setup(
            scheme,
            {"agents": case.args.n_agents},
            {"actions": ("actions_onehot", [OneHot(case.args.n_actions)])},
            case.mac,
            case.explorer,
        )
        try:
            yield case, runner
        finally:
            runner.close_env()
            if parallel:
                for worker in runner.ps:
                    worker.join(timeout=5)
                    if worker.is_alive():
                        raise AssertionError("Environment worker did not shut down")
                for connection in runner.parent_conns:
                    connection.close()


class TestRunners(unittest.TestCase):
    """Check real collection, learner handoff, and cleanup with deterministic workers."""

    def setUp(self) -> None:
        """Reset random state and CPU thread count before constructing each case.

        Returns:
            None: Makes action selection and small model updates reproducible.
        """
        seed_everything()

    def assert_rollout(self, batch: EpisodeBatch, lengths: Sequence[int]) -> None:
        """Verify action masks, one-hot preprocessing, rewards, and final observations.

        Args:
            batch (EpisodeBatch): Collected episodes, with the final observation filled.
            lengths (Sequence[int]): Expected transition count for each batch entry.

        Returns:
            None: Raises assertion failures for incorrect rollout contents.
        """
        self.assertEqual(batch.batch_size, len(lengths))
        for episode, length in enumerate(lengths):
            self.assertEqual(batch["filled"][episode].sum().item(), length + 1)
            self.assertEqual(batch["reward"][episode].sum().item(), length)
            available = batch["avail_actions"][episode, : length + 1]
            actions = batch["actions"][episode, : length + 1]
            self.assertTrue(available.gather(-1, actions).all())
            torch.testing.assert_close(
                batch["actions_onehot"][episode, : length + 1],
                torch.nn.functional.one_hot(actions.squeeze(-1), 3).float(),
            )

    def test_worker_seeds_are_reproducible_and_independent_across_runs(self) -> None:
        """Check the integer seeds received by the actual worker loop, in slot order.

        Returns:
            None: Consecutive and maximum experiment seeds produce distinct, reproducible
            streams accepted by the legacy MPE generator. Growing a batch preserves its
            original slots and the experiment seed in the configuration.
        """
        (module,) = load_modules("runners.parallel_runner")
        context = SimpleNamespace(Process=ThreadWorker, Pipe=bounded_pipe)
        case = make_case("qmix", render=False)
        case.args.env = "seed_probe"

        def collect(root: int, count: int) -> List[int]:
            """Read the seeds assigned to a single parallel collection.

            Args:
                root: Experiment seed passed to the runner.
                count: Number of environments.

            Returns:
                List[int]: Seeds reported by the environments in worker order.
            """
            case.args.env_args = {"seed": root}
            case.args.batch_size_run = count
            runner = module.ParallelRunner(case.args, Logger())
            try:
                self.assertEqual(case.args.env_args, {"seed": root})
                for index in range(count):
                    runner._send(index, "get_stats")
                seeds = [runner._receive(index)["seed"] for index in range(count)]
                for seed in seeds:
                    self.assertIs(type(seed), int)
                    np.random.RandomState(seed)
                return seeds
            finally:
                runner.close_env()

        with mock.patch.object(module, "env_REGISTRY", {"seed_probe": ContractEnvironment}), \
                mock.patch.object(module, "get_context", return_value=context), \
                mock.patch.object(ContractEnvironment, "get_stats", lambda env: {"seed": env.seed}):
            first = collect(0, 10)
            second = collect(1, 10)
            self.assertEqual(len(set(first + second)), 20)
            self.assertEqual(first, collect(0, 10))
            self.assertEqual(first[:3], collect(0, 3))
            maximum = collect(2**32 - 1, 10)
            self.assertEqual(len(set(maximum)), 10)
            self.assertEqual(maximum, collect(2**32 - 1, 10))

    def test_direct_runners_disable_inapplicable_encoder_sharing(self) -> None:
        """Resolve single-worker and raw-image requests before building environments.

        Returns:
            None. Direct constructors warn once, skip the shared encoder and pass
            the effective image settings to every environment.
        """
        episode, parallel = load_modules("runners.episode_runner", "runners.parallel_runner")
        context = SimpleNamespace(Process=ThreadWorker, Pipe=bounded_pipe)
        for count, module, cls, trainable in (
            (1, episode, episode.EpisodeRunner, False),
            (1, parallel, parallel.ParallelRunner, False),
            (2, parallel, parallel.ParallelRunner, True),
        ):
            args = small_args(
                "qmix",
                env="pettingzoo",
                env_args=dict(
                    seed=0,
                    centralized_image_encoding=True,
                    trainable_cnn=trainable,
                    image_encoder="fixture",
                    image_encoder_batch_size=1,
                    image_encoder_use_cuda=False,
                ),
                batch_size_run=count,
                runner="episode" if module is episode else "parallel",
                render=False,
            )
            logger = mock.Mock()
            factory = mock.Mock(side_effect=lambda **kw: ContractEnvironment(seed=kw["seed"]))
            with self.subTest(runner=args.runner, workers=count), mock.patch.object(
                module, "env_REGISTRY", {"pettingzoo": factory}
            ), mock.patch.object(parallel, "get_context", return_value=context), mock.patch.object(
                parallel, "ImageEncoder"
            ) as encoder:
                runner = cls(args, logger)
                try:
                    encoder.assert_not_called()
                    logger.console_logger.warning.assert_called_once()
                    self.assertIs(args.env_args["centralized_image_encoding"], False)
                    self.assertEqual(factory.call_count, count)
                    for call in factory.call_args_list:
                        self.assertIs(call.kwargs["centralized_image_encoding"], False)
                        self.assertIs(call.kwargs["trainable_cnn"], trainable)
                finally:
                    runner.close_env()

    def test_windows_shared_encoder_uses_cpu_without_disabling_learner_cuda(self) -> None:
        """Exercise worker initialization, resets, steps and cleanup with CPU features.

        Returns:
            None. The parent owns the encoder until all worker processes exit.
        """
        (module,) = load_modules("runners.parallel_runner")
        case = make_case("qmix", batch_size_run=2, render=False)
        case.args.env = "pettingzoo"
        case.args.use_cuda = True
        case.args.env_args = dict(
            seed=0,
            centralized_image_encoding=True,
            trainable_cnn=False,
            image_encoder="fixture",
            image_encoder_batch_size=1,
            image_encoder_use_cuda=True,
        )
        context = SimpleNamespace(Process=ThreadWorker, Pipe=bounded_pipe)
        logger = mock.Mock()
        factory = mock.Mock(side_effect=lambda **kw: ContractEnvironment(seed=kw["seed"]))
        encoder = mock.Mock(observation_space=(3,))
        encoder.observation.side_effect = lambda frames: list(frames.values())
        frames = {name: torch.zeros(3).numpy() for name in ("left", "right")}
        with mock.patch.object(module, "sys", SimpleNamespace(platform="win32")), mock.patch.object(
            module, "env_REGISTRY", {"pettingzoo": factory}
        ), mock.patch.object(module, "get_context", return_value=context), mock.patch.object(
            module, "ImageEncoder", return_value=encoder
        ) as create, mock.patch.object(
            ContractEnvironment, "get_obs", return_value=frames
        ), mock.patch.object(ContractEnvironment, "get_state", return_value=torch.zeros(6).numpy()):
            runner = module.ParallelRunner(case.args, logger)
            try:
                self.assertIs(create.call_args.args[-1], False)
                self.assertTrue(case.args.use_cuda)
                self.assertIs(runner.image_encoder, encoder)
                encoder.share_memory.assert_called_once_with()
                for call in factory.call_args_list:
                    self.assertFalse(call.kwargs["image_encoder_use_cuda"])
                scheme = {
                    key: value for key, value in case.batch.scheme.items()
                    if key not in ("filled", "actions_onehot")
                }
                runner.setup(
                    scheme,
                    {"agents": case.args.n_agents},
                    {"actions": ("actions_onehot", [OneHot(case.args.n_actions)])},
                    case.mac,
                    case.explorer,
                )
                batch, _ = runner.run(test_mode=True)
                self.assertGreater(batch["filled"].sum().item(), 2)
                self.assertGreater(encoder.observation.call_count, 2)

                streams = EvaluationStreams(case.args)
                with streams.activate():
                    evaluation = module.ParallelRunner(
                        streams.args, logger, shared_encoder=runner.image_encoder
                    )
                    try:
                        self.assertEqual(create.call_count, 1)
                        self.assertIs(evaluation.image_encoder, encoder)
                        self.assertTrue(
                            set(runner.worker_seeds).isdisjoint(evaluation.worker_seeds)
                        )
                        evaluation.setup(
                            scheme, runner.groups, runner.preprocess, case.mac, case.explorer
                        )
                        evaluation.run(test_mode=True)
                    finally:
                        evaluation.close_env()
                    self.assertIsNone(evaluation.image_encoder)
                    self.assertIs(runner.image_encoder, encoder)
            finally:
                runner.close_env()
            self.assertTrue(all(not worker.is_alive() for worker in runner.ps))
            self.assertIsNone(runner.image_encoder)

    def test_metadata_failure_closes_newly_opened_environment(self) -> None:
        """A constructor failure occurs before the training loop can own the runner."""
        with mock.patch.object(
            ContractEnvironment,
            "get_print_info",
            side_effect=RuntimeError("metadata failed"),
        ), mock.patch.object(ContractEnvironment, "close", autospec=True) as close:
            with self.assertRaisesRegex(RuntimeError, "metadata failed"), runner_case("qmix"):
                self.fail("Construction should have failed")
            close.assert_called_once()

    def test_updet_visual_records_follow_active_workers_and_bootstrap(self) -> None:
        """Keep local records in lockstep with observations through unequal episode lengths."""
        from pymarlzooplus.utils.learning.training_utils import build_episode_scheme

        class VisualTeam(ContractEnvironment):
            """Use timestep and worker index as unique markers in every visual record."""

            def __init__(self, seed: int, collect_entities: bool, **options: Any) -> None:
                """Require the UPDeT opt-in and accept unused PettingZoo options."""
                if not collect_entities:
                    raise AssertionError("Missing visual records")
                super().__init__(seed)

            def get_env_info(self) -> dict:
                """Return frozen features with three object slots per observer."""
                return dict(super().get_env_info(), image_layout="features", updet_boxes=(3, 5))

            def get_updet_boxes(self) -> np.ndarray:
                """Return a frame marker for each paddle and the visible ball."""
                return np.full((2, 3, 5), 1 + self.seed * 10 + self.t, dtype=np.uint8)

        episode, parallel = load_modules("runners.episode_runner", "runners.parallel_runner")
        context = SimpleNamespace(Process=ThreadWorker, Pipe=bounded_pipe)
        for count, module, cls in (
            (1, episode, episode.EpisodeRunner),
            (2, parallel, parallel.ParallelRunner),
        ):
            args = small_args(
                "updet",
                env="pettingzoo",
                env_args=dict(
                    key="cooperative_pong_v5",
                    seed=0,
                    centralized_image_encoding=False,
                    trainable_cnn=False,
                ),
                batch_size_run=count,
                test_nepisode=count,
                render=False,
            )
            factory = indexed_worker_factory(VisualTeam, count) if count == 2 else VisualTeam
            registry = {"pettingzoo": factory}
            with mock.patch.object(module, "env_REGISTRY", registry), mock.patch.object(
                parallel, "get_context", return_value=context
            ):
                runner = cls(args, Logger())
                try:
                    scheme, groups, prep = build_episode_scheme(args, runner.get_env_info())
                    mac, _, _ = make_learner(args, scheme, groups)
                    runner.setup(scheme, groups, prep, mac, None)
                    batch, _ = runner.run(test_mode=True)
                    markers = batch["updet_boxes"][..., 0, 0, 0]
                    self.assertEqual(markers[0].tolist(), [1, 2, 3, 0, 0])
                    if count == 2:
                        self.assertEqual(markers[1].tolist(), [11, 12, 13, 14, 15])
                finally:
                    runner.close_env()

    def test_runner_releases_previous_batch_before_allocating_another(self) -> None:
        """Measure live rollout references at allocation across training and evaluation."""
        for parallel in (False, True):
            with self.subTest(parallel=parallel), runner_case("qmix", parallel=parallel) as pair:
                _, runner = pair
                batch, _ = runner.run()
                previous = weakref.ref(batch["obs"])
                del batch
                allocate = runner.new_batch

                def checked_batch(
                    old: weakref.ReferenceType = previous,
                    factory: Callable[[], EpisodeBatch] = allocate,
                ) -> EpisodeBatch:
                    """Check the prior observation lifetime immediately before allocation.

                    Args:
                        old: Non-owning reference to the training rollout's observations.
                        factory: Original allocation function for this runner.

                    Returns:
                        EpisodeBatch: Newly allocated evaluation rollout.
                    """
                    self.assertIsNone(old())
                    return factory()

                runner.new_batch = checked_batch
                runner.run(test_mode=True)

    def test_eoi_records_forced_decisions_and_excludes_them_from_the_actor(self) -> None:
        """Keep forced actions for value learning and remove their policy gradient.

        Returns:
            None: Checks both runner layouts and a fully masked optimizer step.
        """
        for parallel in (False, True):
            with self.subTest(parallel=parallel), runner_case(
                "eoi",
                parallel=parallel,
                eoi_mode="exploration",
            ) as pair:
                case, runner = pair
                case.explorer.episode_ratio = 1.0
                case.explorer.explore_ratio = 1.0
                batch, _ = runner.run()
                flags = batch["eoi_override"][:, :-1, :, 0]
                valid = batch["filled"][:, 1:, 0].bool()
                self.assertTrue((flags.sum(-1)[valid] == 1).all())
                case.batch = batch
                train_case(case)
                # With no actor draws, even Adam's existing momentum must stay put.
                batch["eoi_override"].fill_(True)
                before = [p.detach().clone() for p in case.mac.parameters()]
                train_case(case, t_env=20)
                for left, right in zip(before, case.mac.parameters()):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
                evaluation, _ = runner.run(test_mode=True)
                self.assertFalse(evaluation["eoi_override"].any())

    def test_eoi_qmix_exploration_stores_overrides_and_evaluates_greedily(self) -> None:
        """Check that the QMIX rollout and replay action match for both runners.

        Returns:
            None: Forcing IVF action 1 replaces exactly one greedy action 0.
            Evaluation never overrides. The mixer learns from the executed actions.
        """
        for parallel in (False, True):
            with self.subTest(parallel=parallel), runner_case(
                "eoi",
                parallel=parallel,
                learner="q_learner",
                agent_output_type="q",
                action_selector="epsilon_greedy",
                eoi_exploration_episode_prob=1.0,
                eoi_action_override_prob=1.0,
                epsilon_start=0.0,
                epsilon_finish=0.0,
                standardise_rewards=False,
            ) as pair:
                case, runner = pair
                self.assertEqual(case.explorer.mode, "exploration")
                with torch.no_grad():
                    for network in (case.mac.agent, case.explorer.ivf):
                        for parameter in network.parameters():
                            parameter.zero_()
                    # Action 2 has the largest score but the environment forbids it.
                    case.explorer.ivf.fc3.bias.copy_(torch.tensor([0.0, 1.0, 2.0]))
                batch, _ = runner.run()
                valid = batch["filled"][:, 1:, 0].bool()
                actual = batch["actions"][:, :-1, :, 0][valid]
                self.assertTrue((actual.sum(-1) == 1).all())
                recorded = batch["actions_onehot"][:, :-1][valid].argmax(dim=-1)
                torch.testing.assert_close(recorded, actual)
                self.assertNotIn("eoi_override", batch.scheme)
                case.batch = batch
                case.explorer.train(batch)
                train_case(case)
                self.assertTrue(torch.isfinite(torch.tensor(case.learner.logger.stats["loss"])))
                # Pin the updated Q network again to isolate the evaluation path.
                with torch.no_grad():
                    for parameter in case.mac.parameters():
                        parameter.zero_()
                evaluation, _ = runner.run(test_mode=True)
                self.assertFalse(evaluation["actions"][:, :-1, :, 0][valid].any())

    def test_eoi_auxiliary_collection_records_continuous_values(self) -> None:
        """Check behavior vectors before selection in both EOI QMIX controllers.

        Returns:
            None. Every valid transition retains the collection-time Q-vector
            including during partial parallel batches. EOI never overrides actions.
        """
        for parallel in (False, True):
            with self.subTest(parallel=parallel), runner_case(
                "eoi",
                parallel=parallel,
                learner="q_learner",
                agent_output_type="q",
                action_selector="epsilon_greedy",
                mac="non_shared_mac" if parallel else "basic_mac",
                agent="rnn_ns" if parallel else "rnn",
                obs_agent_id=not parallel,
                eoi_mode="auxiliary_gradient",
                eoi_exploration_episode_prob=1.0,
                eoi_action_override_prob=1.0,
            ) as pair:
                case, runner = pair
                with mock.patch.object(case.explorer, "select_actions") as override:
                    batch, _ = runner.run()
                    evaluation, _ = runner.run(test_mode=True)
                override.assert_not_called()
                self.assertFalse(evaluation["eoi_q_values"].any())
                self.assertNotIn("eoi_override", batch.scheme)
                stored = batch["eoi_q_values"]
                self.assertFalse(stored.requires_grad)
                valid = batch["filled"][:, 1:, 0].bool()
                case.mac.init_hidden(batch.batch_size)
                with torch.no_grad():
                    outputs = [
                        case.mac.forward(batch, t=t) for t in range(batch.max_seq_length - 1)
                    ]
                torch.testing.assert_close(stored[:, :-1][valid], torch.stack(outputs, 1)[valid])
                self.assertTrue(stored[:, :-1][valid].abs().sum() > 0)
                case.batch = batch
                case.explorer.train(batch)
                train_case(case)
                self.assertTrue(torch.isfinite(torch.tensor(case.learner.logger.stats["loss"])))

    def test_recurrent_collection_does_not_retain_graphs(self) -> None:
        """Both runner types collect train and evaluation data outside autograd."""
        for parallel in (True, False):
            with runner_case("qmix", parallel=parallel) as (case, runner):
                for test_mode in (True, False):
                    runner.run(test_mode=test_mode)
                    self.assertIsNone(case.mac.hidden_states.grad_fn)
                    self.assertFalse(case.mac.hidden_states.requires_grad)
                    self.assertTrue(torch.is_grad_enabled())

    def test_eoi_truncation_uses_exactly_the_collected_transitions(self) -> None:
        """Check the number of real IVF transitions across parallel workers.

        Returns:
            None: A short worker's final observation is only a destination.
        """
        with runner_case(
            "eoi",
            parallel=True,
            time_limit=True,
            eoi_mode="exploration",
        ) as (case, runner):
            batch, returns = runner.run()
            trainer = case.explorer.trainer.eoi_trainer
            with mock.patch.object(trainer, "train", wraps=trainer.train) as update:
                case.explorer.train(batch)
            rows = sum(len(call.args[0]) for call in update.call_args_list)
            self.assertEqual(returns, [2.0, 4.0])
            self.assertEqual(rows, 12)


    def test_maven_draws_one_skill_per_worker_only_at_reset(self) -> None:
        """Check the two evaluation policies against the actual recurrent agent.

        Returns:
            None. Both runners use the learned policy by default, bypass it for
            a uniform pass and keep the selected skill through the final state.
            Training cannot request the evaluation override.
        """
        for parallel in (False, True):
            with self.subTest(parallel=parallel), runner_case(
                "maven",
                parallel=parallel,
                evaluate_uniform_skills=True,
                num_latent_skills=4,
            ) as (case, runner):
                with self.assertRaisesRegex(ValueError, "test_mode"):
                    runner.run(uniform_skills=True)
                # Make the learned distribution put all mass on skill zero.
                policy = case.explorer.policy
                with torch.no_grad():
                    policy.affine2.weight.zero_()
                    policy.affine2.bias.zero_()
                    policy.affine2.bias[0] = 1000
                learned, _ = runner.run(test_mode=True)
                self.assertTrue((learned["noise"][:, 0, 0] == 1).all())

                # Supply distinct draws to the workers and check every recurrent
                # call, including those after the shorter worker has finished.
                indices = torch.arange(1, runner.batch_size + 1).reshape(-1, 1)
                expected = torch.nn.functional.one_hot(indices.flatten(), 4).float()
                agent = case.mac.agent
                with mock.patch.object(torch, "randint", return_value=indices) as draw:
                    with mock.patch.object(policy, "forward", wraps=policy.forward) as bandit:
                        with mock.patch.object(agent, "forward", wraps=agent.forward) as forward:
                            uniform, _ = runner.run(test_mode=True, uniform_skills=True)
                draw.assert_called_once_with(4, (runner.batch_size, 1), device=expected.device)
                bandit.assert_not_called()
                torch.testing.assert_close(uniform["noise"][:, 0], expected)
                self.assertGreater(forward.call_count, 1)
                for call in forward.call_args_list:
                    torch.testing.assert_close(call.args[2], expected)
                self.assertEqual(case.mac.action_selector.epsilon, 0.0)
                self.assertEqual(runner.t_env, 0)
                self.assertFalse(runner.test_returns)
                self.assertFalse(runner.test_stats)
                for prefix in ("test_", "test_uni_"):
                    self.assertEqual(runner.logger.stats[prefix + "normalized_return_mean"], 1.0)
                    self.assertEqual(runner.logger.stats[prefix + "normalized_return_std"], 0.0)
                training, _ = runner.run()
                self.assertTrue((training["noise"][:, 0, 0] == 1).all())

    def test_first_training_report_is_independent_of_interval_size(self) -> None:
        """Check sparse logging around evaluation and the first two training collections.

        Returns:
            None. Both runner types report once after the first training collection,
            even when the interval exceeds the entire run. The next training
            collection stays pending until the final report.
        """
        for parallel, stride in ((False, 2), (True, 6)):
            with self.subTest(parallel=parallel), runner_case(
                "qmix",
                parallel=parallel,
                runner_log_interval=2_000_000,
                t_max=3 * stride,
            ) as (_, runner):
                runner.logger = mock.Mock()
                runner.run(test_mode=True)
                runner.run()
                runner.logger.log_stat.assert_any_call(
                    "return_mean",
                    stride / runner.batch_size,
                    stride,
                )
                self.assertFalse(runner.train_lengths)
                runner.run()
                self.assertEqual(sum(runner.train_lengths), stride)
                runner.run()
                reports = [
                    call.args[2]
                    for call in runner.logger.log_stat.call_args_list
                    if call.args[0] == "return_mean"
                ]
                self.assertEqual(reports, [stride, 3 * stride])
                self.assertFalse(runner.train_lengths)

    def test_return_per_step_weights_each_episode_equally(self) -> None:
        """Check paired episode rates in both runner types and logging windows.

        Returns:
            None. Episodes earn 4 over two steps and 2 over four steps. Their
            rates average to 1.25, whereas pooling all six steps would give 1.
        """
        original_step = ContractEnvironment.step

        def step(
            env: ContractEnvironment,
            actions: Union[np.ndarray, torch.Tensor, Sequence[int]],
        ) -> Tuple[float, bool, Dict[str, bool]]:
            """Set different reward rates while retaining real episode boundaries.

            Args:
                env: Short or long worker environment.
                actions: Actions chosen by the controller for this transition.

            Returns:
                Reward per step, termination flag and original environment info.
            """
            _, done, info = original_step(env, actions)
            return (2.0 if env.length == 2 else 0.5), done, info

        with mock.patch.object(ContractEnvironment, "step", step):
            for parallel in (False, True):
                # Slots 0 and 2 finish before 1 and 3. Pairing worker-ordered
                # returns with lengths in completion order would change both rates.
                with self.subTest(parallel=parallel), runner_case(
                    "qmix",
                    parallel=parallel,
                    batch_size_run=4 if parallel else 1,
                    runner_log_interval=6,
                ) as (case, runner):
                    case.args.test_nepisode = 4 if parallel else 2
                    runner.log_train_stats_t = 0
                    stats = runner.logger.stats
                    if not parallel:
                        # Evaluate between the two episodes in the training window.
                        runner.run()
                        runner.run(test_mode=True)
                        self.assertNotIn("normalized_return_mean", stats)
                        self.assertNotIn("test_normalized_return_mean", stats)
                        runner.env.length = 4
                    runner.run(test_mode=True)
                    runner.run()
                    for prefix in ("", "test_"):
                        self.assertEqual(stats[prefix + "return_mean"], 3.0)
                        self.assertEqual(stats[prefix + "return_std"], 1.0)
                        self.assertEqual(stats[prefix + "ep_length_mean"], 3.0)
                        self.assertEqual(stats[prefix + "normalized_return_mean"], 1.25)
                        self.assertEqual(stats[prefix + "normalized_return_std"], 0.75)

    def test_episode_runner_records_terminal_bootstrap_and_evaluation_counters(self) -> None:
        """Distinguish terminal/time-limit masks and keep evaluation out of training counts.

        Returns:
            None: Checks complete rollout contents, returns, counters, and cleanup
            across value, deterministic-policy, and external-explorer algorithms.
        """
        for name in ("qmix", "maddpg", "maven", "eoi"):
            for time_limit in (False, True):
                with self.subTest(algorithm=name, time_limit=time_limit):
                    with runner_case(name, time_limit=time_limit) as (case, runner):
                        batch, returns = runner.run()
                        self.assert_rollout(batch, [2])
                        self.assertEqual(returns, [2.0])
                        self.assertEqual(batch["terminated"][0, 1].item(), int(not time_limit))
                        self.assertEqual(runner.t_env, 2)
                        evaluation, _ = runner.run(test_mode=True)
                        self.assert_rollout(evaluation, [2])
                        self.assertEqual(runner.t_env, 2)
                        if name == "maven":
                            self.assertEqual(batch["noise"][0, 0].sum().item(), 1)
                    # Check cleanup after the context exits, within the subtest
                    # that actually constructed this runner.
                    self.assertTrue(runner.env.closed)

    def test_parallel_collection_only_requests_active_transitions(self) -> None:
        """Count requests in training and evaluation with unequal episode lengths.

        Returns:
            None. Each worker receives one reset and one request per real transition.
            Terminal info still reaches the logger and explicit stats queries still work.
        """
        with runner_case("qmix", parallel=True, time_limit=True) as (_, runner):
            for evaluation in (False, True):
                with mock.patch.object(runner, "_send", wraps=runner._send) as send:
                    batch, returns = runner.run(test_mode=evaluation)
                self.assert_rollout(batch, [2, 4])
                self.assertEqual(returns, [2.0, 4.0])
                self.assertEqual(runner.t_env, 6)
                prefix = "test_" if evaluation else ""
                self.assertEqual(runner.logger.stats[prefix + "episode_limit_mean"], 1.0)
                self.assertEqual(runner.logger.stats[prefix + "return_mean"], 3.0)
                self.assertCountEqual(
                    [call.args[:2] for call in send.call_args_list],
                    [(0, "reset"), (1, "reset")] + [(0, "step")] * 2 + [(1, "step")] * 4,
                )
            runner._send(1, "get_stats")
            self.assertEqual(runner._receive(1), {})

    def test_parallel_diagnostics_arrive_with_the_operation_that_produced_them(self) -> None:
        """Keep read-once messages from startup, observations and final rendering.

        Returns:
            None. A final step, recorded frame and interactive render may each
            produce a distinct message before the same worker becomes inactive.
        """
        class DiagnosticEnvironment(ContractEnvironment):
            """Model a wrapper with a single pending message per worker."""

            message: Optional[str] = "startup"

            def get_obs(self) -> np.ndarray:
                """Queue encoder messages while building reset and terminal observations.

                Returns:
                    The original two-agent observations, including the final timestep.
                """
                if self.t in (0, self.length):
                    self.message = f"obs {self.seed} {self.t}"
                return super().get_obs()

            def render_frame(self) -> np.ndarray:
                """Queue a message during the last video capture.

                Returns:
                    The original frame with the worker and timestep markers.
                """
                if self.t == self.length:
                    self.message = f"frame {self.seed}"
                return super().render_frame()

            def render(self) -> None:
                """Simulate a warning on the first worker's last interactive render.

                Returns:
                    None. Stores the warning for the next diagnostic read.
                """
                if self.t == self.length:
                    self.message = "render warning"

            def get_print_info(self) -> Optional[str]:
                """Consume the pending message.

                Returns:
                    The latest message or None if it was already read.
                """
                message, self.message = self.message, None
                return message

        logger = Logger()
        logger.console_logger.info = mock.Mock()
        with mock.patch(__name__ + ".ContractEnvironment", DiagnosticEnvironment), mock.patch(
            __name__ + ".Logger", return_value=logger
        ), runner_case("qmix", parallel=True) as (_, runner):
            runner.args.render = True
            video = mock.Mock()
            runner.run(test_mode=True, video=video)
            self.assertEqual(video.call_count, 8)
            messages = [
                call.args[0].split("parallel_runner ")[-1]
                for call in logger.console_logger.info.call_args_list
            ]
            self.assertEqual(
                messages,
                [
                    "startup",
                    "obs 0 0",
                    "obs 1 0",
                    "obs 0 2",
                    "frame 0",
                    "render warning",
                    "obs 1 4",
                    "frame 1",
                ],
            )

    def test_parallel_diagnostic_failure_identifies_the_step(self) -> None:
        """Check that reading a terminal message uses the normal worker error path.

        Returns:
            None. The runner reports the originating worker and command with
            the backend traceback and closes both workers.
        """
        def fail_on_last_step(env: ContractEnvironment) -> None:
            """Fail while the first worker prepares its terminal step reply.

            Args:
                env: Worker-local fixture with the current episode timestep.

            Returns:
                None on all other operations.

            Raises:
                ValueError: The first worker reached the end of its episode.
            """
            if env.seed == 0 and env.t == env.length:
                raise ValueError("terminal diagnostic failed")

        with runner_case("qmix", parallel=True) as (_, runner):
            with mock.patch.object(ContractEnvironment, "get_print_info", fail_on_last_step):
                with self.assertRaisesRegex(RuntimeError, "worker 0 failed during step") as error:
                    runner.run()
            self.assertIn("ValueError: terminal diagnostic failed", str(error.exception))
            self.assertTrue(all(not worker.is_alive() for worker in runner.ps))

    def test_parallel_runner_handles_different_episode_lengths_and_closes_workers(self) -> None:
        """Collect uneven worker episodes without overwriting terminal/padded slots.

        Returns:
            None: Checks batch contents and training/evaluation counters, then
            verifies workers exit when the fixture releases the runner.
        """
        for name in ("qmix", "maven", "eoi"):
            with self.subTest(algorithm=name), runner_case(name, parallel=True) as (case, runner):
                batch, returns = runner.run()
                self.assert_rollout(batch, [2, 4])
                self.assertEqual(returns, [2.0, 4.0])
                self.assertEqual(runner.t_env, 6)
                self.assertEqual(batch["terminated"][0, 1].item(), 1)
                self.assertEqual(batch["terminated"][1, 3].item(), 1)
                evaluation, _ = runner.run(test_mode=True)
                self.assert_rollout(evaluation, [2, 4])
                self.assertEqual(runner.t_env, 6)
                for prefix in ("", "test_"):
                    self.assertEqual(runner.logger.stats[prefix + "normalized_return_mean"], 1.0)
                    self.assertEqual(runner.logger.stats[prefix + "normalized_return_std"], 0.0)

    def test_happo_feed_forward_update_uses_no_history_fields(self) -> None:
        """Run an orthogonal MLP policy on two staggered parallel episodes.

        Returns:
            None. The real PPO update consumes values and log probabilities
            without reading recurrent states or requiring a chunk length.
        """
        with runner_case(
            "happo",
            parallel=True,
            use_rnn=False,
            use_rnn_critic=False,
            extra_in_buffer=["log_probs", "values"],
            data_chunk_length=None,
        ) as (case, runner):
            case.batch, _ = runner.run()
            self.assert_rollout(case.batch, [2, 4])
            self.assertNotIn("hidden_states", case.batch.scheme)
            self.assertNotIn("hidden_states_critic", case.batch.scheme)
            train_case(case)
            for unit in case.learner.learners:
                self.assertTrue(np.isfinite(unit.logger.stats["critic_loss"]))
                self.assertTrue(np.isfinite(unit.logger.stats["pg_loss"]))

    @torch.no_grad()
    def test_happo_parallel_histories_follow_the_workers_that_stepped(self) -> None:
        """Recompute the next actor and critic states in the original worker order.

        Returns:
            None. All four workers retain their first two states. Only slots
            one and three keep advancing after the other two episodes finish.
        """
        with runner_case("happo", parallel=True, batch_size_run=4) as (case, runner):
            batch, _ = runner.run()
            self.assert_rollout(batch, [2, 4, 2, 4])
            for agent, unit in enumerate(case.learner.learners):
                actor = batch["hidden_states"][:, :, agent : agent + 1]
                critic = batch["hidden_states_critic"][:, :, agent : agent + 1]
                for step in range(4):
                    rows = [0, 1, 2, 3] if step < 2 else [1, 3]
                    unit.mac.forward(
                        batch,
                        step,
                        agent_id=agent,
                        hidden_states=actor[:, step],
                    )
                    _, next_critic = unit.critic(batch, t=step, hidden_states=critic[:, step])
                    torch.testing.assert_close(actor[rows, step + 1], unit.mac.hidden_states[rows])
                    torch.testing.assert_close(critic[rows, step + 1], next_critic[rows])
                for states in (actor, critic):
                    self.assertEqual(states[[0, 2], 3:].count_nonzero().item(), 0)

    def test_happo_ratio_excludes_final_observations_and_padding(self) -> None:
        """Re-score two staggered episodes before the first policy update.

        Returns:
            None. All six executed actions have unit likelihood ratios. The
            shorter worker also stores a log probability at its final observation,
            followed by padding in the same recurrent chunk.
        """
        seed_everything(11)
        with runner_case(
            "happo",
            parallel=True,
            ppo_epochs=1,
            ppo_num_minibatches=1,
            data_chunk_length=4,
        ) as (case, runner):
            batch, _ = runner.run()
            self.assert_rollout(batch, [2, 4])
            self.assertLess(batch["log_probs"][0, 2, 0].item(), 0)
            agent = case.learner.learners[0]
            factor = torch.ones_like(batch["reward"][:, :-1])
            agent.train(batch, runner.t_env, factor)
            self.assertAlmostEqual(agent.logger.stats["ratio"], 1.0, places=6)

    def test_parallel_on_policy_statistics_feed_real_updates(self) -> None:
        """Consume runner-recorded policy/value statistics in actual learner updates.

        Returns:
            None: Requires finite extra fields and successful HAPPO/MAT/CommFormer
            updates from the collected, unequal-length episodes.
        """
        for name in ("happo", "mat_dec", "commformer"):
            with self.subTest(algorithm=name), runner_case(name, parallel=True) as (case, runner):
                case.batch, _ = runner.run()
                self.assert_rollout(case.batch, [2, 4])
                for key in case.args.extra_in_buffer:
                    self.assertTrue(torch.isfinite(case.batch[key]).all(), key)
                train_case(case)
                self.assertEqual(runner.t_env, 6)

    def test_parallel_time_limits_leave_bootstrap_enabled(self) -> None:
        """Keep final-state bootstrap enabled for collection-limit episode endings.

        Returns:
            None: Verifies the rollout remains valid with no true-terminal flags.
        """
        with runner_case("qmix", parallel=True, time_limit=True) as (_, runner):
            batch, _ = runner.run()
            self.assert_rollout(batch, [2, 4])
            self.assertEqual(batch["terminated"].sum().item(), 0)

    def test_cleanup_is_idempotent_and_releases_workers_and_pipes(self) -> None:
        """Close both runner implementations repeatedly without duplicate backend cleanup.

        Returns:
            None: Requires stopped workers, closed pipe endpoints, and exactly one
            close call for the inline environment.
        """
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                with runner_case('qmix', parallel=parallel) as (_, runner):
                    if parallel:
                        runner.close_env()
                        runner.close_env()
                        self.assertTrue(all(not worker.is_alive() for worker in runner.ps))
                        for connection in (*runner.parent_conns, *runner.worker_conns):
                            self.assertTrue(connection.connection.closed)
                    else:
                        with mock.patch.object(
                            runner.env,
                            "close",
                            wraps=runner.env.close,
                        ) as close:
                            runner.close_env()
                            runner.close_env()
                            close.assert_called_once_with()

if __name__ == "__main__":
    unittest.main()
