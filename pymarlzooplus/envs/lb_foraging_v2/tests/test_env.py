from __future__ import annotations

from typing import Tuple

import numpy as np
import pytest

from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.environment import (
    Action,
    ForagingEnv,
)


def make_foraging(
    size: int = 8,
    players: int = 2,
    food: int = 1,
    sight: int = 8,
    cooperative: bool = False,
) -> ForagingEnv:
    """Construct the native environment for small layouts outside the registered catalog.

    Args:
        size: Square field width.
        players: Number of participants.
        food: Number of items.
        sight: Observation radius in cells.
        cooperative: Require two or more loaders.

    Returns:
        ForagingEnv: Unwrapped simulator with a 50-step budget.
    """
    return ForagingEnv(
        players=players,
        min_player_level=1,
        max_player_level=3,
        min_food_level=1,
        max_food_level=3,
        field_size=(size, size),
        max_num_food=food,
        sight=sight,
        max_episode_steps=50,
        force_coop=cooperative,
    )


def manhattan_distance(x: Tuple[int, int], y: Tuple[int, int]) -> int:
    """Return the sum of absolute coordinate differences between two grid positions.

    Args:
        x (Tuple[int, int]): Grid coordinate whose distance to the other coordinate is
            measured.
        y (Tuple[int, int]): Grid coordinate whose distance to the other coordinate is
            measured.

    Returns:
        int: Sum of absolute row and column differences between the two grid positions.
    """
    return sum(abs(a - b) for a, b in zip(x, y))


@pytest.fixture
def simple2p1f() -> ForagingEnv:
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.

    Returns:
        ForagingEnv: Foraging fixture with controlled player/food positions and the selected
            observation radius.
    """
    env = make_foraging()
    _ = env.reset()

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
def simple2p1f_sight1() -> ForagingEnv:
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.

    Returns:
        ForagingEnv: Foraging fixture with controlled player/food positions and the selected
            observation radius.
    """
    env = make_foraging(sight=1)
    _ = env.reset()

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
def simple2p1f_sight2() -> ForagingEnv:
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.

    Returns:
        ForagingEnv: Foraging fixture with controlled player/food positions and the selected
            observation radius.
    """
    env = make_foraging(sight=2)
    _ = env.reset()

    env.field[:] = 0

    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()

    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)

    env.players[0].level = 2
    env.players[1].level = 2
    env._gen_valid_moves()
    return env


def test_make() -> None:
    """Check make under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    for env in (
        make_foraging(),
        make_foraging(size=5),
        make_foraging(players=3),
        make_foraging(players=3, cooperative=True),
    ):
        obs, _ = env.reset(seed=27)
        assert len(obs) == len(env.players)


def test_spaces() -> None:
    """Check spaces under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = make_foraging()
    observations, _ = env.reset(seed=9)
    assert env.observation_space.contains(observations)


def test_seed() -> None:
    """Check seed under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = make_foraging(food=2)
    for seed in range(10):
        first = [env.reset(seed=seed)[0]] + [env.reset()[0] for _ in range(9)]
        second = [env.reset(seed=seed)[0]] + [env.reset()[0] for _ in range(9)]
        for actual, expected in zip(first, second):
            np.testing.assert_array_equal(actual, expected)


def test_food_spawning_0() -> None:
    """Check food spawning under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = make_foraging(size=6, food=2)

    for i in range(1000):
        _ = env.reset()

        foods = [np.array(f) for f in zip(*env.field.nonzero())]
        # we should have 2 foods
        assert len(foods) == 2

        # foods must not be within 2 steps of each other
        assert manhattan_distance(foods[0], foods[1]) > 2

        # food cannot be placed in the first or last col/row
        assert foods[0][0] not in [0, env.rows - 1]
        assert foods[0][1] not in [0, env.rows - 1]
        assert foods[1][0] not in [0, env.rows - 1]
        assert foods[1][1] not in [0, env.rows - 1]


def test_food_spawning_1() -> None:
    """Check food spawning under the specified environment configuration and action sequence.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = make_foraging(food=3)

    for i in range(1000):
        _ = env.reset()

        foods = [np.array(f) for f in zip(*env.field.nonzero())]
        # we should have 3 foods
        assert len(foods) == 3

        # foods must not be within 2 steps of each other
        assert manhattan_distance(foods[0], foods[1]) > 2
        assert manhattan_distance(foods[0], foods[2]) > 2
        assert manhattan_distance(foods[1], foods[2]) > 2


def test_reward_0(simple2p1f: ForagingEnv) -> None:
    """Check reward under the specified environment configuration and action sequence.

    Args:
        simple2p1f (ForagingEnv): Foraging fixture with two players and one food item; the
            fixture name selects the visibility radius.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    _, rewards, _, _, _ = simple2p1f.step([5, 5])
    assert rewards[0] == 0.5
    assert rewards[1] == 0.5


def test_reward_1(simple2p1f: ForagingEnv) -> None:
    """Check reward under the specified environment configuration and action sequence.

    Args:
        simple2p1f (ForagingEnv): Foraging fixture with two players and one food item; the
            fixture name selects the visibility radius.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    _, rewards, _, _, _ = simple2p1f.step([0, 5])
    assert rewards[0] == 0
    assert rewards[1] == 1


def test_partial_obs_1(simple2p1f_sight1: ForagingEnv) -> None:
    """Check partial observation under the specified environment configuration and action sequence.

    Args:
        simple2p1f_sight1 (ForagingEnv): Foraging fixture with two players and one food
            item; the fixture name selects the visibility radius.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = simple2p1f_sight1
    obs, _, _, _ = env._make_gym_obs()

    assert obs[0][-2] == -1
    assert obs[1][-2] == -1


def test_partial_obs_2(simple2p1f_sight2: ForagingEnv) -> None:
    """Check partial observation under the specified environment configuration and action sequence.

    Args:
        simple2p1f_sight2 (ForagingEnv): Foraging fixture with two players and one food
            item; the fixture name selects the visibility radius.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = simple2p1f_sight2
    obs, _, _, _ = env._make_gym_obs()

    assert obs[0][-2] > -1
    assert obs[1][-2] > -1

    obs, _, _, _, _ = env.step([Action.WEST, Action.NONE])

    assert obs[0][-2] == -1
    assert obs[1][-2] == -1


def test_partial_obs_3(simple2p1f: ForagingEnv) -> None:
    """Check partial observation under the specified environment configuration and action sequence.

    Args:
        simple2p1f (ForagingEnv): Foraging fixture with two players and one food item; the
            fixture name selects the visibility radius.

    Returns:
        None: Assertions raise if the expected behavior is violated.
    """
    env = simple2p1f
    obs, _, _, _ = env._make_gym_obs()

    assert obs[0][-2] > -1
    assert obs[1][-2] > -1

    obs, _, _, _, _ = env.step([Action.WEST, Action.NONE])

    assert obs[0][-2] > -1
    assert obs[1][-2] > -1


def test_cooperation_requires_multiple_loaders(simple2p1f: ForagingEnv) -> None:
    """Compare a solo and a joint attempt when either player's level is sufficient.

    Args:
        simple2p1f: Two level-two players next to the same level-two food.
    """
    env = simple2p1f
    env.force_coop = True
    assert env.step([0, 5])[1] == [0, 0]
    assert env.field[4, 4] == 2
    assert env.step([5, 5])[1] == [0.5, 0.5]
    assert env.field[4, 4] == 0


def test_blocked_chains_and_uncontested_swaps() -> None:
    """A contested cell stops dependent moves while a free two-player swap succeeds."""
    env = make_foraging(players=4)
    env.reset(seed=197)
    env.field.fill(0)
    env.field[6, 6] = 2
    start = [(3, 1), (3, 2), (3, 3), (3, 5)]
    for player, position in zip(env.players, start):
        player.position = position
    env._gen_valid_moves()
    env.step([Action.EAST, Action.EAST, Action.EAST, Action.WEST])
    assert [player.position for player in env.players] == start
    env.step([Action.EAST, Action.WEST, Action.NONE, Action.NONE])
    assert [player.position for player in env.players] == [start[1], start[0], *start[2:]]


def test_sight_is_centered_on_the_observer_at_edges() -> None:
    """Clipping the neighborhood must not enlarge the observer's vision."""
    env = make_foraging(sight=2)
    env.reset(seed=16)
    for origin, target in (
        ((1, 4), (4, 4)),
        ((4, 1), (4, 4)),
        ((6, 4), (3, 4)),
        ((4, 6), (4, 3)),
    ):
        env.players[0].position = origin
        env.players[1].position = target
        assert len(env._make_obs(env.players[0]).players) == 1
