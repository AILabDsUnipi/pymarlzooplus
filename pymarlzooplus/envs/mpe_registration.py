from gymnasium import register

from pymarlzooplus.envs.multiagent_particle_envs.mpe import MPE_ENTRY_POINT

simple_spread_scenarios = {
    "simple_spread_3": "SimpleSpread-3-v0",
    "simple_spread_4": "SimpleSpread-4-v0",
    "simple_spread_5": "SimpleSpread-5-v0",
    "simple_spread_8": "SimpleSpread-8-v0",
}

# Gymma imports this module for every particle task. Storing a world here
# would initialize 20 agents and 20 landmarks per process even for unrelated
# tasks. Gymnasium also copies the registered kwargs when creating each env.
# Let the shared scenario factory construct only the requested team.
for variant, gymkey in simple_spread_scenarios.items():
    scenario_name, count = variant.rsplit("_", 1)
    register(
        gymkey,
        entry_point=MPE_ENTRY_POINT,
        kwargs={
            "scenario_name": scenario_name,
            "world_options": {"n_agents_landmarks": int(count)},
        },
    )
