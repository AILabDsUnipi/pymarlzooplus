from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


EndFlags = Union[bool, int, np.bool_, Sequence[bool], np.ndarray]
StepResult = Union[
    Tuple[Any, Any, EndFlags, Mapping[str, Any]],
    Tuple[Any, Any, EndFlags, EndFlags, Mapping[str, Any]],
]


def checked_time_limit(value: int, *, minimum: int = 1, maximum: Optional[int] = None) -> int:
    """Validate a resolved episode budget before allocating a simulator or rollout.

    Args:
        value: Requested limit after resolving an optional simulator default.
        minimum: Inclusive minimum, including any mandatory native reset frames.
        maximum: Inclusive cap when the simulator has a fixed upper bound.

    Returns:
        A Python integer for both the simulator and the runner's storage layout.

    Raises:
        ValueError: The budget is a boolean, a non-integer or outside the range.
    """
    # Python treats True as one. Accepting it silently turns a configuration
    # mistake into a one-step experiment, even on Gym versions that check types.
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"time_limit must be an integer, received {value!r}")
    if value < minimum:
        raise ValueError(f"time_limit must be at least {minimum}, received {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"time_limit must be at most {maximum}, received {value}")
    return int(value)


def apply_time_limit(
    result: StepResult,
    limit_reached: bool,
) -> Tuple[Any, Any, Union[bool, List[bool]], Dict[str, Any]]:
    """Normalize a Gym transition without losing its reason for ending.

    Gym-based cooperative adapters stop when all agent flags are true. PettingZoo
    uses a separate any-agent rule and must aggregate its dictionaries itself.
    Native terminal states, including task-defined finite horizons, take precedence
    over an external collection limit. A legacy four-item result must supply
    ``TimeLimit.truncated`` to distinguish a truncation from a terminal state;
    elapsed time alone cannot reconstruct information that a backend discarded.

    Args:
        result: Four-item ``(obs, reward, done, info)`` or five-item
            ``(obs, reward, terminated, truncated, info)`` transition. Observations
            and rewards may be scalars, arrays, or nested environment-specific
            structures and are returned unchanged. Flags are scalars or vectors
            of shape ``(n_agents,)``; scalar flags broadcast across agents.
        limit_reached: Whether this adapter's external step budget was exhausted.

    Returns:
        Tuple: Unchanged final observation and reward, scalar/list stop flags, and
        a copied information dictionary. ``TimeLimit.truncated`` is a team-level
        boolean that is true only when the team stops without a terminal state.
        The input information and flag arrays are never modified.

    Raises:
        ValueError: The transition length or flag dimensions are invalid, or the
            terminated and truncated flags cannot broadcast to the same agents.
    """
    if len(result) == 5:
        observation, reward, terminated, truncated, source_info = result
    elif len(result) == 4:
        observation, reward, done, source_info = result
        # Legacy metadata describes truncation-only endings, so recover native
        # terminal flags before imposing this wrapper's potentially earlier cap.
        truncated = np.logical_and(done, source_info.get("TimeLimit.truncated", False))
        terminated = np.logical_and(done, np.logical_not(truncated))
    else:
        raise ValueError("An environment step must return four or five values")

    terminal_flags, truncation_flags = np.broadcast_arrays(
        np.asarray(terminated, dtype=bool),
        np.asarray(truncated, dtype=bool),
    )
    if terminal_flags.ndim > 1 or terminal_flags.size == 0:
        raise ValueError("Episode flags must be scalars or nonempty agent vectors")
    # Broadcast only along the agent axis; no observation or reward axes change.
    stop_flags = np.logical_or(terminal_flags, truncation_flags)
    if limit_reached:
        stop_flags = np.ones_like(stop_flags, dtype=bool)
    info = dict(source_info)
    info["TimeLimit.truncated"] = bool(stop_flags.all() and not terminal_flags.all())
    done = bool(stop_flags) if stop_flags.ndim == 0 else stop_flags.tolist()
    return observation, reward, done, info


def shared_team_score(rewards: Sequence[float], n_agents: int) -> float:
    """Read one score from backends that explicitly repeat it for every agent.

    Only use this for tasks whose reward contract specifies a shared score.
    Other tasks can have equal individual rewards that still add together.

    Args:
        rewards: Native vector of identical copies in agent order.
        n_agents: Number of participants in the joint transition.

    Returns:
        The original team score in simulator units.

    Raises:
        ValueError: A copy is missing, extra or different from the first.
    """
    if n_agents < 1 or len(rewards) != n_agents:
        raise ValueError(f"Expected one team score per agent, got {len(rewards)} for {n_agents}")
    score = rewards[0]
    if any(value != score for value in rewards[1:]):
        raise ValueError("Expected identical copies of the team score")
    return float(score)


def episode_end_info(terminated: bool, truncated: bool) -> Dict[str, bool]:
    """Translate team-level episode endings to the existing PyMARL runner contract.

    Args:
        terminated: The environment reached a genuine team terminal state after
            applying its established any-agent or all-agent aggregation rule.
        truncated: Collection stopped at an external limit or backend truncation.

    Returns:
        Dict[str, bool]: ``episode_limit`` is true only for truncation without
        termination. Runners stop on either flag but store a zero terminal mask
        for this case, retaining the final observation's bootstrap contribution.
        Simultaneous termination and truncation remain terminal for learning.
    """
    return {"episode_limit": bool(truncated and not terminated)}
