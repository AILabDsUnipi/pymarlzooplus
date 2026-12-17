from __future__ import annotations

import json
from typing import Dict, List, Tuple
from unittest import mock

import torch

from pymarlzooplus.components.buffers.regular_buffer import ReplayBuffer
from pymarlzooplus.envs import REGISTRY
from pymarlzooplus.runners.episode_runner import EpisodeRunner
from pymarlzooplus.runners.parallel_runner import ParallelRunner
from tests.helpers.component_helpers import Logger, make_case, seed_everything, train_case
from tests.helpers.contract_environment import indexed_worker_factory
from tests.helpers.episode_ending_fixtures import make_wrapped_ending
from tests.components.test_prioritized_replay import OneHot


def constant_target(
    module: torch.nn.Module,
    inputs: Tuple[torch.Tensor, ...],
    output: torch.Tensor,
) -> torch.Tensor:
    """Set a known target value while retaining the real live network and optimizer.

    Args:
        module: Target mixer that produced the output; no parameters are modified.
        inputs: Target-network values and successor state supplied by the learner.
        output: Target joint values shaped ``(batch, transitions, 1)``.

    Returns:
        Tensor: Constant ten-valued target estimates, used to distinguish a final
        target of reward-only from reward plus discounted future value.
    """
    return torch.full_like(output, 10.0)


def run_scenario(parallel: bool, mode: str) -> Dict[str, object]:
    """Collect, replay, and learn from a controlled ending using production components.

    Args:
        parallel: Use real spawned worker processes instead of the episode runner.
        mode: Native terminal/truncated/both ending, or external-cap-only continuation.

    Returns:
        Dict: Verified runner type, final replay mask, bootstrap target, finite
        parameter update, and worker cleanup evidence. Assertions fail on mismatches.
    """
    seed_everything()
    count = 2 if parallel else 1
    # Keep raw unit rewards and the controlled value in the same units so the
    # numerical oracle isolates terminal masking from reward/return normalization.
    case = make_case(
        "qmix",
        batch_size_run=count,
        batch_size=count,
        episode_limit=2,
        render=False,
        standardise_rewards=False,
        standardise_returns=False,
    )
    case.args.env = "ending_fixture"
    case.args.env_args = dict(kind="gymma", mode=mode, seed=0, limit=2)
    case.args.test_nepisode = count
    scheme = {
        key: value
        for key, value in case.batch.scheme.items()
        if key not in ("filled", "actions_onehot")
    }
    groups = {"agents": case.args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(case.args.n_actions)])}
    runner_class = ParallelRunner if parallel else EpisodeRunner
    factory = (
        indexed_worker_factory(make_wrapped_ending, count) if parallel else make_wrapped_ending
    )
    with mock.patch.dict(REGISTRY, {"ending_fixture": factory}):
        runner = runner_class(case.args, Logger())
        try:
            runner.setup(scheme, groups, preprocess, case.mac, case.explorer)
            batch, returns = runner.run()
            terminal = mode in ("terminal", "both")
            assert returns == [2.0] * count, returns
            assert torch.equal(batch["filled"].sum(dim=1), torch.full((count, 1), 3))
            assert not batch["terminated"][:, 0].any()
            assert (batch["terminated"][:, 1] == int(terminal)).all()
            # The final observation is a successor, not a reset/padded observation.
            for worker in range(count):
                expected = torch.tensor([[2, 0, worker], [2, 1, worker]], dtype=torch.float32)
                torch.testing.assert_close(batch["obs"][worker, 2], expected)
                torch.testing.assert_close(batch["state"][worker, 2], expected.reshape(-1))
            replay = ReplayBuffer(
                scheme,
                groups,
                4,
                3,
                preprocess=preprocess,
                burn_in_period=case.args.replay_burn_in_episodes,
            )
            replay.insert_episode_batch(batch)
            sampled = replay.sample(count)
            assert (sampled["terminated"][:, 1] == int(terminal)).all()
            torch.testing.assert_close(sampled["obs"][:, 2, :, 0], torch.full((count, 2), 2.0))
            # The target mixer is fixed at ten, giving r + gamma*10 on continuing
            # transitions and r alone on true terminal transitions. This validates
            # that the actual learner consumes the replayed mask correctly.
            before = [parameter.detach().clone() for parameter in case.mac.parameters()]
            hook = case.learner.target_mixer.register_forward_hook(constant_target)
            case.batch = sampled
            try:
                train_case(case)
            finally:
                hook.remove()
            full_target = 1.0 + case.args.gamma * 10.0
            expected_mean = (full_target + (1.0 if terminal else full_target)) / 2.0
            reported_mean = float(case.learner.logger.stats["target_mean"])
            assert abs(reported_mean - expected_mean) < 1e-5, (reported_mean, expected_mean)
            parameters = list(case.mac.parameters())
            assert all(torch.isfinite(parameter).all() for parameter in parameters)
            assert any(not torch.equal(old, new) for old, new in zip(before, parameters))
        finally:
            runner.close_env()
    if parallel:
        assert all(not process.is_alive() and process.exitcode == 0 for process in runner.ps)
    else:
        assert runner.env.original_env.closed
    return {
        "runner": "parallel" if parallel else "episode",
        "mode": mode,
        "final_terminal": int(terminal),
        "mean_target": reported_mean,
        "parameters_updated": True,
        "resources_closed": True,
    }


def main() -> None:
    """Run both production runner paths in a subprocess bounded by the parent test.

    Returns:
        None: Prints a machine-readable report after all native worker processes exit.
    """
    report: List[Dict[str, object]] = []
    for parallel in (False, True):
        for mode in ("terminal", "truncated", "both", "continuing"):
            report.append(run_scenario(parallel, mode))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
