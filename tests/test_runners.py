"""Exercise production collection loops and worker messages with a deterministic environment.

Parallel workers use threads and real pipes here for portable, bounded tests. The existing
simulator workflows continue to exercise OS subprocess startup and optional environments.
"""

import sys
import threading
import unittest
from contextlib import contextmanager
from multiprocessing import Pipe
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import torch

from tests.component_helpers import Logger, load_modules, make_case, seed_everything, train_case
from tests.test_prioritized_replay import OneHot


class ContractEnvironment:
    """Two agents, one unavailable action, and staggered episode endings."""

    def __init__(self, seed=0, time_limit=False):
        self.seed = seed
        self.episode_limit = 4
        self.length = 2 if seed % 2 == 0 else 4
        self.time_limit = time_limit
        self.closed = False
        self.t = 0

    def reset(self):
        self.t = 0

    def get_obs(self):
        return np.array([[self.t, 0, self.seed], [self.t, 1, self.seed]], dtype=np.float32)

    def get_state(self):
        return self.get_obs().reshape(-1)

    def get_avail_actions(self):
        return np.array([[1, 1, 0], [1, 1, 0]], dtype=np.int64)

    def step(self, actions):
        actions = np.asarray(actions).reshape(2)
        if not self.get_avail_actions()[np.arange(2), actions].all():
            raise AssertionError("Runner selected an unavailable action")
        self.t += 1
        return 1.0, self.t >= self.length, {"episode_limit": self.time_limit}

    def get_env_info(self):
        return dict(n_agents=2, n_actions=3, state_shape=6, obs_shape=3, episode_limit=4)

    def get_print_info(self):
        return None

    def get_stats(self):
        return {}

    def close(self):
        self.closed = True

    def render(self):
        pass

    def save_replay(self):
        pass


class BoundedConnection:
    """Turn a broken worker protocol into a test failure instead of an indefinite wait."""

    def __init__(self, connection):
        self.connection = connection

    def recv(self):
        if not self.connection.poll(5):
            raise TimeoutError("Environment worker did not answer within five seconds")
        return self.connection.recv()

    def send(self, value):
        self.connection.send(value)

    def close(self):
        self.connection.close()


def bounded_pipe():
    return tuple(BoundedConnection(connection) for connection in Pipe())


@contextmanager
def runner_case(name, parallel=False, time_limit=False):
    """Wire actual runners, controllers, and explorers; replace only the environment/worker host."""
    case = make_case(name, batch_size_run=2 if parallel else 1, render=False)
    case.args.env = "contract_env"
    case.args.env_args = dict(seed=0, time_limit=time_limit)
    case.args.test_nepisode = case.args.batch_size_run
    environments = ModuleType("pymarlzooplus.envs")
    environments.REGISTRY = {"contract_env": ContractEnvironment}
    environments.REGISTRY_availability = {"contract_env": True}
    with mock.patch.dict(sys.modules, {"pymarlzooplus.envs": environments}):
        episode_module, parallel_module = load_modules(
            "runners.episode_runner", "runners.parallel_runner"
        )
    with (
        mock.patch.object(parallel_module, "Process", threading.Thread),
        mock.patch.object(parallel_module, "Pipe", bounded_pipe),
        mock.patch.object(parallel_module, "time", SimpleNamespace(sleep=lambda _: None)),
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
    def setUp(self):
        seed_everything()

    def assert_rollout(self, batch, lengths):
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

    def test_episode_runner_records_terminal_bootstrap_and_evaluation_counters(self):
        for name in ("qmix", "maddpg", "maven", "eoi"):
            for time_limit in (False, True):
                with (
                    self.subTest(algorithm=name, time_limit=time_limit),
                    runner_case(name, time_limit=time_limit) as (case, runner),
                ):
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

    def test_parallel_runner_handles_different_episode_lengths_and_closes_workers(self):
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

    def test_parallel_on_policy_statistics_feed_real_updates(self):
        for name in ("happo", "mat_dec", "commformer"):
            with self.subTest(algorithm=name), runner_case(name, parallel=True) as (case, runner):
                case.batch, _ = runner.run()
                self.assert_rollout(case.batch, [2, 4])
                for key in case.args.extra_in_buffer:
                    self.assertTrue(torch.isfinite(case.batch[key]).all(), key)
                train_case(case)
                self.assertEqual(runner.t_env, 6)

    def test_parallel_time_limits_leave_bootstrap_enabled(self):
        with runner_case("qmix", parallel=True, time_limit=True) as (_, runner):
            batch, _ = runner.run()
            self.assert_rollout(batch, [2, 4])
            self.assertEqual(batch["terminated"].sum().item(), 0)

    def test_cleanup_is_idempotent_and_releases_workers_and_pipes(self):
        for parallel in (False, True):
            with (
                self.subTest(parallel=parallel),
                runner_case("qmix", parallel=parallel) as (_, runner),
            ):
                if parallel:
                    runner.close_env()
                    runner.close_env()
                    self.assertTrue(all(not worker.is_alive() for worker in runner.ps))
                    for connection in (*runner.parent_conns, *runner.worker_conns):
                        self.assertTrue(connection.connection.closed)
                else:
                    with mock.patch.object(runner.env, "close", wraps=runner.env.close) as close:
                        runner.close_env()
                        runner.close_env()
                        close.assert_called_once_with()

    def test_cleanup_tolerates_dead_workers_and_terminates_stuck_workers(self):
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
