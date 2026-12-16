from __future__ import annotations

import gymnasium as gym
import pytest
from gymnasium import spaces

from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import (
    Action,
    Direction,
    ObserationType,
    RewardType,
    Warehouse,
)


@pytest.fixture
def env_single_agent() -> Warehouse:
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.

    Returns:
        Warehouse: Warehouse fixture configured for the following movement, delivery, or
            wrapper assertions.
    """
    env = Warehouse(3, 8, 3, 1, 0, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    return env


@pytest.fixture
def env_0() -> Warehouse:
    """Place one requested shelf immediately before delivery for inactivity-limit checks.

    Requests are distinct and include the carried shelf exactly once. Replacing only
    one randomly selected queue entry can duplicate that shelf, causing another
    delivery on the next NOOP and unexpectedly restarting the inactivity counter.

    Returns:
        Warehouse: One-agent layout with ten-step inactivity budget and unique requests.
    """
    env = Warehouse(3, 8, 3, 1, 0, 1, 5, 10, None, RewardType.GLOBAL)
    env.reset()

    env.agents[0].x = 4  # should place it in the middle (empty space)
    env.agents[0].y = 27
    env.agents[0].dir = Direction.DOWN

    env.shelfs[0].x = 4
    env.shelfs[0].y = 27

    env.agents[0].carrying_shelf = env.shelfs[0]

    env.request_queue = env.shelfs[:len(env.request_queue)]
    env._recalc_grid()
    return env


def test_grid_size() -> None:
    """Check grid size under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=1,
        msg_bits=0,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    assert env.grid_size == (14, 4)
    env = Warehouse(
        shelf_columns=3,
        column_height=3,
        shelf_rows=3,
        n_agents=1,
        msg_bits=0,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    assert env.grid_size == (14, 10)


def test_action_space_0() -> None:
    """Check action space under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=2,
        msg_bits=0,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    env.reset()
    assert env.action_space == spaces.Tuple(2 * (spaces.Discrete(len(Action)),))
    env.step(env.action_space.sample())


def test_action_space_1() -> None:
    """Check action space under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=2,
        msg_bits=1,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    env.reset()
    assert env.action_space == spaces.Tuple(2 * (spaces.MultiDiscrete([len(Action), 2]),))
    env.step(env.action_space.sample())


def test_action_space_2() -> None:
    """Check action space under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=2,
        msg_bits=2,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    env.reset()
    assert env.action_space == spaces.Tuple(2 * (spaces.MultiDiscrete([len(Action), 2, 2]),))
    env.step(env.action_space.sample())


def test_action_space_3() -> None:
    """Check action space under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=10,
        msg_bits=5,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    env.reset()
    assert env.action_space == spaces.Tuple(10 * (spaces.MultiDiscrete([len(Action), *5 * (2,)]),))
    env.step(env.action_space.sample())


def test_obs_space_0() -> None:
    """Check observation space under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=10,
        msg_bits=5,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
        observation_type=ObserationType.DICT,
    )
    obs, _ = env.reset()
    assert env.observation_space[0]["self"].contains(obs[0]["self"])
    assert env.observation_space[0].contains(obs[0])
    assert env.observation_space.contains(obs)
    nobs, _, _, _, _ = env.step(env.action_space.sample())
    assert env.observation_space.contains(nobs)


def test_obs_space_1() -> None:
    """Check observation space under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=10,
        msg_bits=5,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    obs, _ = env.reset()
    for _ in range(200):
        obs, _, _, _, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


def test_obs_space_2() -> None:
    """Check observation space under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=10,
        msg_bits=5,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=None,
        reward_type=RewardType.GLOBAL,
    )
    obs, _ = env.reset()
    for s, o in zip(env.observation_space, obs):
        assert len(gym.spaces.flatten(s, o)) == env._obs_length


def test_inactivity_0(env_0: Warehouse) -> None:
    """Check inactivity truncation without turning the continuing task into a terminal state.

    Args:
        env_0 (Warehouse): Warehouse fixture initialized with the agent count and layout
            required by this test.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = env_0
    for i in range(9):
        _, _, terminated, truncated, _ = env.step([Action.NOOP])
        assert terminated == [False]
        assert truncated == [False]
    _, _, terminated, truncated, _ = env.step([Action.NOOP])
    assert terminated == [False]
    assert truncated == [True]


def test_inactivity_1(env_0: Warehouse) -> None:
    """Check inactivity truncation without turning the continuing task into a terminal state.

    Args:
        env_0 (Warehouse): Warehouse fixture initialized with the agent count and layout
            required by this test.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = env_0
    for i in range(4):
        _, _, terminated, truncated, _ = env.step([Action.NOOP])
        assert terminated == [False]
        assert truncated == [False]

    _, reward, _, _, _ = env.step([Action.FORWARD])
    assert reward[0] == pytest.approx(1.0)
    # Once the sole requested delivery is complete, these steps must be inactive.
    assert env.agents[0].carrying_shelf not in env.request_queue
    for i in range(9):
        _, reward, terminated, truncated, _ = env.step([Action.NOOP])
        assert reward == [0.0]
        assert terminated == [False]
        assert truncated == [False]

    _, _, terminated, truncated, _ = env.step([Action.NOOP])
    assert terminated == [False]
    assert truncated == [True]


@pytest.mark.parametrize("time_limit", [1, 100, 200])
def test_time_limit(time_limit: int) -> None:
    """Check exact step-budget truncation while preserving nonterminal warehouse states.

    Args:
        time_limit (int): Maximum number of environment transitions before the episode is
            truncated.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        shelf_columns=1,
        column_height=3,
        shelf_rows=3,
        n_agents=10,
        msg_bits=5,
        sensor_range=1,
        request_queue_size=5,
        max_inactivity_steps=None,
        max_steps=time_limit,
        reward_type=RewardType.GLOBAL,
    )
    _ = env.reset()

    for _ in range(time_limit - 1):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert terminated == 10 * [False]
        assert truncated == 10 * [False]

    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    assert terminated == 10 * [False]
    assert truncated == 10 * [True]


def test_inactivity_2(env_0: Warehouse) -> None:
    """Check inactivity truncation without turning the continuing task into a terminal state.

    Args:
        env_0 (Warehouse): Warehouse fixture initialized with the agent count and layout
            required by this test.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = env_0
    for i in range(9):
        _, _, terminated, truncated, _ = env.step([Action.NOOP])
        assert terminated == [False]
        assert truncated == [False]
    _, _, terminated, truncated, _ = env.step([Action.NOOP])
    assert terminated == [False]
    assert truncated == [True]
    env.reset()
    for i in range(9):
        _, _, terminated, truncated, _ = env.step([Action.NOOP])
        assert terminated == [False]
        assert truncated == [False]
    _, _, terminated, truncated, _ = env.step([Action.NOOP])
    assert terminated == [False]
    assert truncated == [True]


def test_fast_obs_0() -> None:
    """Check fast observation under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        3, 8, 3, 2, 0, 1, 5, 10, None, RewardType.GLOBAL, observation_type=ObserationType.DICT
    )
    env.reset()

    slow_obs_space = env.observation_space

    for _ in range(10):
        slow_obs = [env._make_obs(agent) for agent in env.agents]
        env.observation_space = env._use_fast_obs()
        fast_obs = [env._make_obs(agent) for agent in env.agents]
        assert len(fast_obs) == 2
        assert len(slow_obs) == 2

        flattened_slow = [spaces.flatten(osp, obs) for osp, obs in zip(slow_obs_space, slow_obs)]

        for i in range(len(fast_obs)):
            assert list(fast_obs[i]) == list(flattened_slow[i])

        env.observation_space = env._use_slow_obs()
        env.step(env.action_space.sample())


def test_fast_obs_1() -> None:
    """Check fast observation under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        3, 8, 3, 3, 0, 1, 5, 10, None, RewardType.GLOBAL, observation_type=ObserationType.DICT
    )
    env.reset()

    slow_obs_space = env.observation_space

    for _ in range(10):
        slow_obs = [env._make_obs(agent) for agent in env.agents]
        env.observation_space = env._use_fast_obs()
        fast_obs = [env._make_obs(agent) for agent in env.agents]
        assert len(fast_obs) == 3
        assert len(slow_obs) == 3

        flattened_slow = [spaces.flatten(osp, obs) for osp, obs in zip(slow_obs_space, slow_obs)]

        for i in range(len(fast_obs)):
            assert list(fast_obs[i]) == list(flattened_slow[i])

        env.observation_space = env._use_slow_obs()
        env.step(env.action_space.sample())


def test_fast_obs_2() -> None:
    """Check fast observation under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = Warehouse(
        3, 8, 3, 3, 2, 1, 5, 10, None, RewardType.GLOBAL, observation_type=ObserationType.DICT
    )
    env.reset()

    slow_obs_space = env.observation_space

    for _ in range(10):
        slow_obs = [env._make_obs(agent) for agent in env.agents]
        env.observation_space = env._use_fast_obs()
        fast_obs = [env._make_obs(agent) for agent in env.agents]
        assert len(fast_obs) == 3
        assert len(slow_obs) == 3

        flattened_slow = [spaces.flatten(osp, obs) for osp, obs in zip(slow_obs_space, slow_obs)]

        for i in range(len(fast_obs)):
            assert list(fast_obs[i]) == list(flattened_slow[i])

        env.observation_space = env._use_slow_obs()
        env.step(env.action_space.sample())
