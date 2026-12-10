"""Exercise production collection loops and worker messages with a deterministic environment.

Parallel workers use threads and real pipes here for portable, bounded tests. The existing
simulator workflows continue to exercise OS subprocess startup and optional environments.
"""

from __future__ import annotations

import threading
import unittest
from contextlib import contextmanager
from multiprocessing import Pipe
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterator, Sequence, Tuple, Union
from unittest import mock

import numpy as np
import torch

from tests.import_helpers import isolated_project_imports
from tests.component_helpers import Logger, load_modules, make_case, seed_everything, train_case
from tests.test_prioritized_replay import OneHot

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.runners.parallel_runner import ParallelRunner


class ContractEnvironment:
    """Model two agents and staggered episode endings without simulator dependencies.

    Args:
        seed (int): Even seeds end at two steps; odd seeds end at four.
        time_limit (bool): Mark termination as a collection limit for bootstrap tests.

    Attributes:
        t (int): Current episode step, reset independently of runner training counts.
        closed (bool): Records whether the owning runner released the environment.
    """

    def __init__(self, seed: int = 0, time_limit: bool = False) -> None:
        """Configure deterministic episode lengths and initial resource state.

        Args:
            seed (int): Selects the deterministic episode length and observation ID.
            time_limit (bool): Whether the final transition remains bootstrappable.

        Returns:
            None: Initializes an open environment at timestep zero.
        """
        self.seed = seed
        self.episode_limit = 4
        self.length = 2 if seed % 2 == 0 else 4
        self.time_limit = time_limit
        self.closed = False
        self.t = 0

    def reset(self) -> None:
        """Start a new episode while retaining the configured agent identity.

        Returns:
            None: Resets the episode timestep to zero.
        """
        self.t = 0

    def get_obs(self) -> np.ndarray:
        """Expose timestep, agent index, and seed as deterministic local features.

        Returns:
            ndarray: Float32 observations shaped ``[2 agents, 3 features]``.
        """
        return np.array([[self.t, 0, self.seed], [self.t, 1, self.seed]], dtype=np.float32)

    def get_state(self) -> np.ndarray:
        """Combine both agents' local observations into a centralized state.

        Returns:
            ndarray: Flattened float32 state containing six features.
        """
        return self.get_obs().reshape(-1)

    def get_avail_actions(self) -> np.ndarray:
        """Reserve one invalid action to expose masking errors during collection.

        Returns:
            ndarray: Int64 availability shaped ``[2 agents, 3 actions]``.
        """
        return np.array([[1, 1, 0], [1, 1, 0]], dtype=np.int64)

    def step(
        self, actions: Union[np.ndarray, torch.Tensor, Sequence[int]]
    ) -> Tuple[float, bool, Dict[str, bool]]:
        """Validate chosen actions, advance one transition, and signal the episode end.

        Args:
            actions: Two CPU action indices, one per agent, in any reshapeable layout.

        Returns:
            Tuple[float, bool, Dict[str, bool]]: Unit reward, termination flag, and
            time-limit information consumed by the runner's bootstrap mask.

        Raises:
            AssertionError: A runner selects an unavailable action.
        """
        actions = np.asarray(actions).reshape(2)
        if not self.get_avail_actions()[np.arange(2), actions].all():
            raise AssertionError("Runner selected an unavailable action")
        self.t += 1
        return 1.0, self.t >= self.length, {"episode_limit": self.time_limit}

    def get_env_info(self) -> Dict[str, int]:
        """Declare storage/network dimensions before runner setup.

        Returns:
            Dict[str, int]: Agent/action counts, vector shapes, and episode limit.
        """
        return dict(n_agents=2, n_actions=3, state_shape=6, obs_shape=3, episode_limit=4)

    def get_print_info(self) -> None:
        """Provide no optional startup message for the worker handshake.

        Returns:
            None: Signals that the environment has no information to print.
        """
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Keep the worker statistics protocol available without simulator metrics.

        Returns:
            Dict[str, Any]: An empty mapping of environment statistics.
        """
        return {}

    def close(self) -> None:
        """Record environment ownership cleanup for assertions.

        Returns:
            None: Marks the environment closed.
        """
        self.closed = True

    def render(self) -> None:
        """Accept render requests without opening a display.

        Returns:
            None: This deterministic environment has no rendering resources.
        """
        pass

    def save_replay(self) -> None:
        """Accept the replay protocol without creating simulator artifacts.

        Returns:
            None: No replay file is produced by this fixture.
        """
        pass


class BoundedConnection:
    """Bound worker receives so a broken protocol cannot hang the test suite.

    Args:
        connection (Connection): One endpoint of a real multiprocessing pipe.

    Attributes:
        connection (Connection): Wrapped endpoint; send/close retain pipe semantics.
    """

    def __init__(self, connection: Connection) -> None:
        """Retain the pipe endpoint whose receive wait will be bounded.

        Args:
            connection (Connection): Endpoint owned by this wrapper.

        Returns:
            None: Stores the endpoint without reading or writing it.
        """
        self.connection = connection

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
        self.connection.close()


def bounded_pipe() -> Tuple[BoundedConnection, BoundedConnection]:
    """Create a real bidirectional pipe with timeout-aware receive endpoints.

    Returns:
        Tuple[BoundedConnection, BoundedConnection]: Parent and worker endpoints
        suitable for the production runner's messaging interface.
    """
    return tuple(BoundedConnection(connection) for connection in Pipe())


@contextmanager
def runner_case(
    name: str, parallel: bool = False, time_limit: bool = False
) -> Iterator[Tuple[SimpleNamespace, Union[EpisodeRunner, ParallelRunner]]]:
    """Wire real algorithm components to the deterministic environment and pipe protocol.

    Args:
        name (str): Algorithm configuration used to create the real controller/learner.
        parallel (bool): Use two thread-hosted workers instead of one inline environment.
        time_limit (bool): Preserve bootstrap values at the fixture's episode endings.

    Yields:
        Tuple: Component case and configured production runner. Exiting the context
        closes the runner, joins worker threads, and closes parent pipe endpoints.

    Raises:
        AssertionError: A worker remains alive after the bounded cleanup wait.
    """
    case = make_case(name, batch_size_run=2 if parallel else 1, render=False)
    case.args.env = "contract_env"
    case.args.env_args = dict(seed=0, time_limit=time_limit)
    case.args.test_nepisode = case.args.batch_size_run
    environments = ModuleType("pymarlzooplus.envs")
    environments.REGISTRY = {"contract_env": ContractEnvironment}
    environments.REGISTRY_availability = {"contract_env": True}
    with isolated_project_imports({"pymarlzooplus.envs": environments}):
        episode_module, parallel_module = load_modules(
            "runners.episode_runner", "runners.parallel_runner"
        )
    with mock.patch.object(parallel_module, 'Process', threading.Thread):
        with mock.patch.object(parallel_module, 'Pipe', bounded_pipe):
            with mock.patch.object(parallel_module, 'time', SimpleNamespace(sleep=lambda _: None)):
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
                self.assertTrue(runner.env.closed)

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
                            runner.env, "close", wraps=runner.env.close
                        ) as close:
                            runner.close_env()
                            runner.close_env()
                            close.assert_called_once_with()

    def test_cleanup_tolerates_dead_workers_and_terminates_stuck_workers(self) -> None:
        """Exercise bounded cleanup when a pipe is broken and another worker stays alive.

        Returns:
            None: Checks termination is limited to the stuck worker and all pipe
            endpoints close exactly once despite a repeated cleanup request.
        """
        with runner_case("qmix", parallel=True) as (_, real_runner):
            runner = type(real_runner).__new__(type(real_runner))
            runner.parent_conns = (mock.Mock(), mock.Mock())
            runner.worker_conns = (mock.Mock(), mock.Mock())
            runner.parent_conns[0].send.side_effect = BrokenPipeError("worker exited")
            exited, stuck = mock.Mock(), mock.Mock()
            exited.is_alive.return_value = False
            stuck.is_alive.return_value = True
            runner.ps = [exited, stuck]
            runner.close_env()
            runner.close_env()
            exited.terminate.assert_not_called()
            stuck.terminate.assert_called_once_with()
            for worker in runner.ps:
                self.assertEqual(worker.join.call_count, 2)
                for call in worker.join.call_args_list:
                    self.assertGreaterEqual(call.kwargs["timeout"], 0)
                    self.assertLessEqual(call.kwargs["timeout"], 5)
            for connection in (*runner.parent_conns, *runner.worker_conns):
                connection.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
