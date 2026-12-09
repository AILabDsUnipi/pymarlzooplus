#!/usr/bin/env python
"""Interactive particle-world demonstration driven by keyboard policies."""

import argparse

import pymarlzooplus.envs.multiagent_particle_envs.mpe.scenarios as scenarios
from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import MultiAgentEnv
from pymarlzooplus.envs.multiagent_particle_envs.mpe.policy import InteractivePolicy

if __name__ == "__main__":
    # parse arguments
    parser = argparse.ArgumentParser(description=None)
    parser.add_argument(
        "-s", "--scenario", default="simple.py", help="Path of the scenario Python script."
    )
    args = parser.parse_args()

    # load scenario from script
    scenario = scenarios.load(args.scenario).Scenario()
    # create world
    world = scenario.make_world()
    # create multiagent environment
    env = MultiAgentEnv(
        world,
        scenario.reset_world,
        scenario.reward,
        scenario.observation,
        info_callback=None,
        shared_viewer=False,
    )
    # render call to create the viewer window (necessary only for interactive policies)
    env.render()
    # create interactive policies for each agent
    policies = [InteractivePolicy(env, i) for i in range(env.n)]
    # execution loop
    obs_n = env.reset()
    while True:
        # query for action from each agent's policy
        act_n = []
        for i, policy in enumerate(policies):
            act_n.append(policy.action(obs_n[i]))
        # step environment
        obs_n, reward_n, done_n, _, _ = env.step(act_n)
        # render all agent views
        env.render()
        # display rewards
        # for agent in env.world.agents:
        #     print(agent.name + " reward: %0.3f" % env._get_reward(agent))
