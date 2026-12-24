from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List

import numpy as np

if TYPE_CHECKING:
    from pymarlzooplus.utils.logger_utils import Logger


def log_episode_stats(
    logger: Logger,
    t_env: int,
    prefix: str,
    returns: List[float],
    lengths: List[int],
    stats: Dict[str, float],
) -> None:
    """Log one window of completed episodes and clear its buffers.

    Args:
        logger: Experiment logger shared by the enabled output backends.
        t_env: Training step associated with every metric in the window.
        prefix: Empty for training, ``test_`` for ordinary evaluation or
            ``test_uni_`` for MAVEN's uniform skill evaluation.
        returns: Total environment reward of each completed episode.
        lengths: Executed transitions in the same episode order as ``returns``.
            Final observations and padding contribute no steps.
        stats: Environment info totals accumulated over these episodes.

    Returns:
        None. Clears returns, lengths and environment totals after logging.

    Raises:
        ValueError: The window is empty or lacks a positive length for each return.
    """
    count = len(returns)
    if not count or len(lengths) != count or min(lengths) <= 0:
        raise ValueError("Each episode return requires a matching positive episode length")

    # Give each episode one vote. Dividing the two window means would weight
    # longer episodes more. The spread also depends on which length belongs to
    # each return, so compute the population deviation before losing the pairs.
    normalized = np.divide(returns, lengths)
    for name, values in (("return", returns), ("normalized_return", normalized)):
        logger.log_stat(prefix + name + "_mean", np.mean(values), t_env)
        logger.log_stat(prefix + name + "_std", np.std(values), t_env)
    logger.log_stat(prefix + "ep_length_mean", sum(lengths) / count, t_env)
    for key, total in stats.items():
        if key not in ("n_episodes", "ep_length"):
            logger.log_stat(prefix + key + "_mean", total / count, t_env)

    returns.clear()
    lengths.clear()
    stats.clear()
