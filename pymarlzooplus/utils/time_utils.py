from __future__ import annotations

import time
from typing import Sequence

import numpy as np


def print_time(
    start_time: float, T: int, t_max: int, episode: int, episode_rewards: Sequence[float]
) -> None:
    """Print elapsed and projected remaining training time together with recent episode rewards.

    Args:
        start_time (float): Wall-clock timestamp marking the beginning of the timed
            interval.
        T (int): Step at which to evaluate the schedule or report progress.
        t_max (int): Environment-step budget at which the run ends.
        episode (int): Number of completed episodes, used for episode-based progress or
            target-update schedules.
        episode_rewards (Sequence[float]): Episode returns used in the progress summary.

    Returns:
        None: No value is returned.
    """
    time_elapsed = time.time() - start_time
    T = max(1, T)
    time_left = time_elapsed * (t_max - T) / T
    # Just in case its over 100 days
    time_left = min(time_left, 60 * 60 * 24 * 100)
    last_reward = "N\A"
    if len(episode_rewards) > 5:
        last_reward = "{:.2f}".format(np.mean(episode_rewards[-50:]))
    print(
        "\033[F\033[F\x1b[KEp: {:,}, T: {:,}/{:,}, Reward: {}, \n\x1b[KElapsed: {}, Left: {}\n".format(
            episode, T, t_max, last_reward, time_str(time_elapsed), time_str(time_left)
        ),
        " " * 10,
        end="\r",
    )


def time_left(start_time: float, t_start: int, t_current: int, t_max: int) -> str:
    """Estimate remaining duration from progress since t_start; return a placeholder before
    progress is measurable.

    Args:
        start_time (float): Wall-clock timestamp marking the beginning of the timed
            interval.
        t_start (int): Environment-step count at the beginning of the timed interval.
        t_current (int): Current environment-step count used to estimate throughput.
        t_max (int): Environment-step budget at which the run ends.

    Returns:
        str: Estimate remaining duration from progress since t_start; return a placeholder
            before progress is measurable.
    """
    if t_current >= t_max:
        return "-"
    time_elapsed = time.time() - start_time
    t_current = max(1, t_current)
    time_left = time_elapsed * (t_max - t_current) / (t_current - t_start)
    # Just in case its over 100 days
    time_left = min(time_left, 60 * 60 * 24 * 100)
    return time_str(time_left)


def time_str(s: float) -> str:
    """Convert seconds to a nicer string showing days, hours, minutes and seconds

    Args:
        s (float): Duration in seconds to format as days, hours, minutes, and seconds.

    Returns:
        str: Convert seconds to a nicer string showing days, hours, minutes and seconds
    """
    days, remainder = divmod(s, 60 * 60 * 24)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    string = ""
    if days > 0:
        string += "{:d} days, ".format(int(days))
    if hours > 0:
        string += "{:d} hours, ".format(int(hours))
    if minutes > 0:
        string += "{:d} minutes, ".format(int(minutes))
    string += "{:d} seconds".format(int(seconds))
    return string
