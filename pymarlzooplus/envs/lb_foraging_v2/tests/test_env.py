"""Regression checks for bundled foraging env behavior."""

import pytest
import numpy as np
from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.environment import Action
import gymnasium as gym


def manhattan_distance(x, y):
    """Return the sum of absolute coordinate differences between two grid positions."""
    return sum(abs(a - b) for a, b in zip(x, y))


@pytest.fixture
def simple2p1f():
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.
    """
    env = gym.make("Foraging-8x8-2p-1f-v2")
    _ = env.reset()
    import time

    env.field[:] = 0

    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()

    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)

    env.players[0].level = 2
    env.players[1].level = 2
    env._gen_valid_moves()
    return env


@pytest.fixture
def simple2p1f_sight1():
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.
    """
    env = gym.make("Foraging-8x8-2p-1f-v2", sight=1)
    _ = env.reset()
    import time

    env.field[:] = 0

    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()

    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)

    env.players[0].level = 2
    env.players[1].level = 2
    env._gen_valid_moves()
    return env


@pytest.fixture
def simple2p1f_sight2():
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.
    """
    env = gym.make("Foraging-8x8-2p-1f-v2", sight=2)
    _ = env.reset()
    import time

    env.field[:] = 0

    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()

    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)

    env.players[0].level = 2
    env.players[1].level = 2
    env._gen_valid_moves()
    return env


def test_make():
    """Check make under the specified environment configuration and action sequence."""
    env = gym.make("Foraging-8x8-2p-1f-v2")
    env = gym.make("Foraging-5x5-2p-1f-v2")
    env = gym.make("Foraging-8x8-3p-1f-v2")
    env = gym.make("Foraging-8x8-3p-1f-coop-v2")


def test_spaces():
    """Check spaces under the specified environment configuration and action sequence."""
    pass


def test_seed():
    """Check seed under the specified environment configuration and action sequence."""
    env = gym.make("Foraging-8x8-2p-2f-v2")
    for seed in range(10):
        obs1 = []
        obs2 = []
        env.seed(seed)
        for r in range(10):
            obs1.append(env.reset())
        env.seed(seed)
        for r in range(10):
            obs2.append(env.reset())

    for o1, o2 in zip(obs1, obs2):
        assert np.array_equal(o1, o2)


def test_food_spawning_0():
    """Check food spawning under the specified environment configuration and action sequence."""
    env = gym.make("Foraging-6x6-2p-2f-v2")

    for i in range(1000):
        _ = env.reset()

        foods = [np.array(f) for f in zip(*env.field.nonzero())]
        # we should have 2 foods
        assert len(foods) == 2

        # foods must not be within 2 steps of each other
        assert manhattan_distance(foods[0], foods[1]) > 2

        # food cannot be placed in the first or last col/row
        assert foods[0][0] not in [0, 7]
        assert foods[0][1] not in [0, 7]
        assert foods[1][0] not in [0, 7]
        assert foods[1][1] not in [0, 7]


def test_food_spawning_1():
    """Check food spawning under the specified environment configuration and action sequence."""
    env = gym.make("Foraging-8x8-2p-3f-v2")

    for i in range(1000):
        _ = env.reset()

        foods = [np.array(f) for f in zip(*env.field.nonzero())]
        # we should have 3 foods
        assert len(foods) == 3

        # foods must not be within 2 steps of each other
        assert manhattan_distance(foods[0], foods[1]) > 2
        assert manhattan_distance(foods[0], foods[2]) > 2
        assert manhattan_distance(foods[1], foods[2]) > 2


def test_reward_0(simple2p1f):
    """Check reward under the specified environment configuration and action sequence."""
    _, rewards, _, _ = simple2p1f.step([5, 5])
    assert rewards[0] == 0.5
    assert rewards[1] == 0.5


def test_reward_1(simple2p1f):
    """Check reward under the specified environment configuration and action sequence."""
    _, rewards, _, _ = simple2p1f.step([0, 5])
    assert rewards[0] == 0
    assert rewards[1] == 1


def test_partial_obs_1(simple2p1f_sight1):
    """Check partial observation under the specified environment configuration and action sequence."""
    env = simple2p1f_sight1
    obs, _, _, _ = env._make_gym_obs()

    assert obs[0][-2] == -1
    assert obs[1][-2] == -1


def test_partial_obs_2(simple2p1f_sight2):
    """Check partial observation under the specified environment configuration and action sequence."""
    env = simple2p1f_sight2
    obs, _, _, _ = env._make_gym_obs()

    assert obs[0][-2] > -1
    assert obs[1][-2] > -1

    obs, _, _, _ = env.step([Action.WEST, Action.NONE])

    assert obs[0][-2] == -1
    assert obs[1][-2] == -1


def test_partial_obs_3(simple2p1f):
    """Check partial observation under the specified environment configuration and action sequence."""
    env = simple2p1f
    obs, _, _, _ = env._make_gym_obs()

    assert obs[0][-2] > -1
    assert obs[1][-2] > -1

    obs, _, _, _ = env.step([Action.WEST, Action.NONE])

    assert obs[0][-2] > -1
    assert obs[1][-2] > -1
