from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import (
        MultiAgentEnv as ParticleEnv,
    )


def make_env(
    scenario_name: str,
    benchmark: bool = False,
    *,
    world_options: Optional[Dict[str, int]] = None,
    **environment_options: Any,
) -> ParticleEnv:
    """Construct a standalone environment from a bundled particle scenario.

    Args:
        scenario_name: Scenario module name without the .py suffix.
        benchmark: Include per-agent metrics in the step info's ``"n"`` list.
            Scenarios without custom metrics report each agent's native reward
            before team aggregation. An explicit ``info_callback`` takes precedence.
        world_options: Scenario constructor arguments supplied by the registered
            task, such as the number of agents for each DoubleSpread variant.
        **environment_options: Native MultiAgentEnv options forwarded by Gymnasium,
            including viewer settings or explicit callback overrides.

    Returns:
        An environment with its own world, using the same scenario callbacks as
        the registered Gymnasium environment. The caller owns cleanup.
    """
    from pymarlzooplus.envs.multiagent_particle_envs.mpe import scenarios
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import MultiAgentEnv

    scenario = scenarios.load(scenario_name + ".py").Scenario()
    # Preserve native constructor overrides accepted by the registered Gym IDs.
    post_step = scenario.post_step if scenario_name == "multi_speaker_listener" else None
    defaults = {
        "world": scenario.make_world(**(world_options or {})),
        "reset_callback": scenario.reset_world,
        "reward_callback": scenario.reward,
        "observation_callback": scenario.observation,
        "info_callback": scenario.benchmark_data if benchmark else None,
        "post_step_callback": post_step,
    }
    defaults.update(environment_options)
    return MultiAgentEnv(**defaults)
