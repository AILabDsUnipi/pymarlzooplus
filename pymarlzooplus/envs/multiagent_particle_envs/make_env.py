from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import (
        MultiAgentEnv as ParticleEnv,
    )


def make_env(scenario_name: str, benchmark: bool = False) -> ParticleEnv:
    """Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents

    Args:
        scenario_name (str): Bundled environment scenario or benchmark identifier.
        benchmark (bool): Whether to attach the scenario benchmark-data callback to the
            particle environment. Defaults to ``False``.

    Returns:
        ParticleEnv: Particle environment initialized from the selected scenario and
            optional benchmark callback.
    """
    import mpe.scenarios as scenarios
    from mpe.environment import MultiAgentEnv

    # load scenario from script
    scenario = scenarios.load(scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world()
    # create multiagent environment
    if benchmark:
        env = MultiAgentEnv(
            world,
            scenario.reset_world,
            scenario.reward,
            scenario.observation,
            scenario.benchmark_data,
        )
    else:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation)
    return env
