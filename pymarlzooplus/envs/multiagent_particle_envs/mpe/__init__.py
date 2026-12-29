from gymnasium import register

# Multi-agent envs
# ----------------------------------------

_particles = {
    "multi_speaker_listener": "MultiSpeakerListener-v0",
    "simple_adversary": "SimpleAdversary-v0",
    "simple_crypto": "SimpleCrypto-v0",
    "simple_push": "SimplePush-v0",
    "simple_reference": "SimpleReference-v0",
    "simple_speaker_listener": "SimpleSpeakerListener-v0",
    "simple_spread": "SimpleSpread-v0",
    "simple_tag": "SimpleTag-v0",
    "simple_world_comm": "SimpleWorldComm-v0",
    "climbing_spread": "ClimbingSpread-v0",
}

# Register factories, not live worlds. Importing one scenario must not initialize
# every other scenario or advance the process-wide replay generator.
for scenario_name, gymkey in _particles.items():
    register(
        gymkey,
        entry_point="pymarlzooplus.envs.multiagent_particle_envs.make_env:make_env",
        kwargs={"scenario_name": scenario_name},
    )

# Keep only the team size in each registration. Storing bound callbacks and
# live worlds here used to create 30 agents even when importing another task.
for N in range(2, 11, 2):
    register(
        f"DoubleSpread-{N}ag-v0",
        entry_point="pymarlzooplus.envs.multiagent_particle_envs.make_env:make_env",
        kwargs={"scenario_name": "simple_doublespread", "world_options": {"N": N}},
    )
