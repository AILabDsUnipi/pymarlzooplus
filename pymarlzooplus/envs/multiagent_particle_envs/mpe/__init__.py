from gymnasium import register

import pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios as scenarios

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
# every other scenario or require their optional dependencies (such as Seaborn).
for scenario_name, gymkey in _particles.items():
    register(
        gymkey,
        entry_point="pymarlzooplus.envs.multiagent_particle_envs.make_env:make_env",
        kwargs={"scenario_name": scenario_name},
    )

# Registers the custom double spread environment:
for N in range(2, 11, 2):
    scenario_name = "simple_doublespread"
    gymkey = f"DoubleSpread-{N}ag-v0"
    scenario = scenarios.load(scenario_name + ".py").Scenario()
    world = scenario.make_world(N)

    register(
        gymkey,
        entry_point="pymarlzooplus.envs.multiagent_particle_envs.mpe.environment:MultiAgentEnv",
        kwargs={
            "world": world,
            "reset_callback": scenario.reset_world,
            "reward_callback": scenario.reward,
            "observation_callback": scenario.observation,
        },
    )
