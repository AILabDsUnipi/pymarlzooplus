from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from pymarlzooplus.utils.environments.task_settings import mpe_scenario_options

if TYPE_CHECKING:
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import (
        MultiAgentEnv as ParticleEnv,
    )


def make_env(
    scenario_name: str,
    benchmark: bool = False,
    *,
    world_options: Optional[Dict[str, int]] = None,
    mpe_spread_exclude_self_collisions: bool = False,
    mpe_world_comm_food_proximity: bool = False,
    mpe_multi_speaker_listener_linear_cutoff: bool = False,
    mpe_multi_speaker_listener_avoid_initial_bonus: bool = False,
    mpe_climbing_spread_require_overlap: bool = False,
    mpe_climbing_spread_prefer_shared: bool = False,
    mpe_double_spread_unique_agents: bool = False,
    mpe_predator_prey_avoid_initial_capture: bool = False,
    mpe_double_spread_avoid_positive_start: bool = False,
    mpe_climbing_spread_avoid_positive_start: bool = False,
    mpe_simple_adversary_avoid_positive_start: bool = False,
    mpe_simple_tag_avoid_positive_start: bool = False,
    mpe_world_comm_avoid_positive_start: bool = False,
    mpe_sparse_predator_prey_avoid_initial_capture: bool = False,
    end_on_capture: bool = False,
    **environment_options: Any,
) -> ParticleEnv:
    """Construct a standalone environment from a bundled particle scenario.

    Args:
        scenario_name: Scenario module name without the .py suffix.
        benchmark: Include per-agent metrics in the step info's ``"n"`` list.
            Scenarios without custom metrics report each agent's native reward
            before team aggregation. An explicit ``info_callback`` takes precedence.
        world_options: Scenario constructor arguments. SimpleSpread accepts
            a positive n_agents_landmarks and DoubleSpread requires a positive N.
        mpe_spread_exclude_self_collisions: Count only other agents in SimpleSpread.
        mpe_world_comm_food_proximity: Reward prey for approaching the nearest
            food in SimpleWorldComm.
        mpe_multi_speaker_listener_linear_cutoff: Use the linear goal radius
            in MultiSpeakerListener.
        mpe_multi_speaker_listener_avoid_initial_bonus: Redraw MultiSpeakerListener
            layouts with a listener already in bonus range. Defaults to False.
        mpe_climbing_spread_require_overlap: Require overlapping disks for
            ClimbingSpread occupancy.
        mpe_climbing_spread_prefer_shared: Reward both ClimbingSpread agents
            for their highest-value shared landmark when available.
        mpe_double_spread_unique_agents: Balance DoubleSpread occupancy without
            counting any agent twice. All reward opt-ins default to False.
        mpe_predator_prey_avoid_initial_capture: Redraw CooperativePredatorPrey starts
            that already satisfy the capture rule. Defaults to False.
        mpe_double_spread_avoid_positive_start:
            Redraw positive DoubleSpread occupancy scores.
        mpe_climbing_spread_avoid_positive_start:
            Redraw positive ClimbingSpread team totals.
        mpe_simple_adversary_avoid_positive_start:
            Redraw positive combined SimpleAdversary scores.
        mpe_simple_tag_avoid_positive_start:
            Redraw positive combined SimpleTag scores.
        mpe_world_comm_avoid_positive_start:
            Redraw positive combined SimpleWorldComm scores.
        mpe_sparse_predator_prey_avoid_initial_capture:
            Redraw already-captured SparsePredatorPrey starts.
        end_on_capture: Use the sparse predator-prey scenario's termination
            rule. The SparsePredatorPrey registration enables it. Direct calls
            to that scenario keep the original continuing task. The separate
            cooperative scenario ends on capture regardless of registration.
        **environment_options: Native MultiAgentEnv options forwarded by Gymnasium,
            including viewer settings or explicit callback overrides. An
            explicit ``done_callback`` takes precedence even when set to None.

    Returns:
        An environment with its own world and scenario. The caller owns cleanup.

    Raises:
        ValueError: A reward setting, spread team size or reset rule is invalid.
        RuntimeError: No valid starting layout was found within the draw limit.
    """
    from pymarlzooplus.envs.multiagent_particle_envs.mpe import scenarios
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import MultiAgentEnv

    # Each instance owns its task rules. Keep cached modules and Gymnasium
    # registrations unchanged when both modes run in the same process.
    name = Path(scenario_name).name
    if type(end_on_capture) is not bool:
        raise ValueError("end_on_capture must be a boolean")
    scenario_options = mpe_scenario_options(
        name,
        mpe_spread_exclude_self_collisions,
        mpe_world_comm_food_proximity,
        mpe_multi_speaker_listener_linear_cutoff,
        mpe_climbing_spread_require_overlap,
        mpe_double_spread_unique_agents,
        mpe_predator_prey_avoid_initial_capture,
        prefer_shared=mpe_climbing_spread_prefer_shared,
        avoid_initial_bonus=mpe_multi_speaker_listener_avoid_initial_bonus,
        double_start=mpe_double_spread_avoid_positive_start,
        climbing_start=mpe_climbing_spread_avoid_positive_start,
        adversary_start=mpe_simple_adversary_avoid_positive_start,
        tag_start=mpe_simple_tag_avoid_positive_start,
        world_comm_start=mpe_world_comm_avoid_positive_start,
        sparse_capture=mpe_sparse_predator_prey_avoid_initial_capture,
    )
    options = {} if world_options is None else world_options
    if name == "simple_doublespread" or (
        name == "simple_spread" and "n_agents_landmarks" in options
    ):
        field = "N" if name == "simple_doublespread" else "n_agents_landmarks"
        count = options.get(field)
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError(f"{name} requires a positive integer world_options.{field}")
    scenario = scenarios.load(name + ".py").Scenario(**scenario_options)
    # Preserve native constructor overrides accepted by the registered Gym IDs.
    post_step = scenario.post_step if name == "multi_speaker_listener" else None
    defaults = {
        "world": scenario.make_world(**options),
        "reset_callback": scenario.reset_world,
        "reward_callback": scenario.reward,
        "observation_callback": scenario.observation,
        "info_callback": scenario.benchmark_data if benchmark else None,
        "post_step_callback": post_step,
    }
    if name == "cooperative_predator_prey" or (name == "sparse_predator_prey" and end_on_capture):
        defaults["done_callback"] = scenario.done
    defaults.update(environment_options)
    return MultiAgentEnv(**defaults)
