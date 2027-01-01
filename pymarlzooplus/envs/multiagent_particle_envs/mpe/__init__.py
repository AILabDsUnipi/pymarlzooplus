from gymnasium import register

from pymarlzooplus.utils.environments.task_settings import MPE_SCENARIOS

# Multi-agent envs
# ----------------------------------------

MPE_ENTRY_POINT = "pymarlzooplus.envs.multiagent_particle_envs.make_env:make_env"

_particles = MPE_SCENARIOS

# Register factories, not live worlds. Importing one scenario must not initialize
# every other scenario or advance the process-wide replay generator.
for scenario_name, gymkey in _particles.items():
    # Opt the four-agent registration into capture termination while keeping
    # direct calls to the original sparse scenario backward compatible.
    options = {"end_on_capture": True} if scenario_name == "sparse_predator_prey" else {}
    register(
        gymkey,
        entry_point=MPE_ENTRY_POINT,
        kwargs={"scenario_name": scenario_name, **options},
    )

# Keep only the team size in each registration. Storing bound callbacks and
# live worlds here used to create 30 agents even when importing another task.
for N in range(2, 11, 2):
    register(
        f"DoubleSpread-{N}ag-v0",
        entry_point=MPE_ENTRY_POINT,
        kwargs={"scenario_name": "simple_doublespread", "world_options": {"N": N}},
    )
