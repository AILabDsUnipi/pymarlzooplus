from __future__ import annotations

import argparse
import logging
import time
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.environment import (
        ForagingEnv,
    )


logger = logging.getLogger(__name__)


def _game_loop(env: ForagingEnv, render: bool) -> None:
    """Run one foraging episode until task completion or collection-budget truncation.

    Args:
        env (ForagingEnv): Underlying environment whose transition state, spaces, and
            rendering data are used by this wrapper or helper.
        render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior.

    Returns:
        None: No value is returned.
    """
    obs = env.reset()
    done = False

    if render:
        env.render()
        time.sleep(0.5)

    while not done:
        actions = env.action_space.sample()

        nobs, nreward, terminated, truncated, _ = env.step(actions)
        if sum(nreward) > 0:
            print(nreward)

        if render:
            env.render()
            time.sleep(0.5)

        # Stop on either native completion or exhaustion of the collection budget.
        done = bool(np.all(np.logical_or(terminated, truncated)))
    # print(env.players[0].score, env.players[1].score)


def main(game_count: int = 1, render: bool = False) -> None:
    """Construct a demonstration environment and run the requested number of games.

    Args:
        game_count (int): Step or episode counter used by the rollout, state, or stopping
            rule. Defaults to ``1``.
        render (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior. Defaults to ``False``.

    Returns:
        None: No value is returned.
    """
    env = gym.make("Foraging-8x8-2p-2f-v2")
    obs = env.reset()

    for episode in range(game_count):
        _game_loop(env, render)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play the level foraging game.")

    parser.add_argument("--render", action="store_true")
    parser.add_argument("--times", type=int, default=1, help="How many times to run the game")

    args = parser.parse_args()
    main(args.times, args.render)
