from __future__ import annotations

import time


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
    if t_current >= t_max or t_current <= t_start:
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
