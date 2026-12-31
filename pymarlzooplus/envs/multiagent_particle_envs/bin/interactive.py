#!/usr/bin/env python

from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

from pymarlzooplus.envs.multiagent_particle_envs.make_env import make_env
from pymarlzooplus.envs.multiagent_particle_envs.mpe.policy import InteractivePolicy


def main() -> None:
    """Run a bundled particle scenario with one keyboard window per policy agent.

    The scenario argument accepts a module name or filename. DoubleSpread
    requires a team size, while SimpleSpread defaults to three agents.

    Returns:
        None. Closing any window ends the session and releases every viewer.
        Interruptions and simulator failures also close the environment.
    """
    parser = argparse.ArgumentParser(description="Control particle agents with the arrow keys.")
    parser.add_argument("-s", "--scenario", default="simple.py", help="Bundled scenario name.")
    parser.add_argument("--agents", type=int, help="Team size for SimpleSpread or DoubleSpread.")
    args = parser.parse_args()
    name = Path(args.scenario).stem
    options = {}
    if args.agents is not None:
        sizes = {"simple_spread": "n_agents_landmarks", "simple_doublespread": "N"}
        if name not in sizes or args.agents < 1:
            parser.error("--agents requires a positive size and a spread scenario")
        options["world_options"] = {sizes[name]: args.agents}
    elif name == "simple_doublespread":
        parser.error("simple_doublespread requires --agents")

    # Use the same callbacks as Gymnasium, including per-step reward cache updates.
    with closing(make_env(name, shared_viewer=False, **options)) as env:
        observations, _ = env.reset()
        env.render()
        policies = [InteractivePolicy(env, i) for i in range(env.n)]
        while all(viewer is not None and viewer.isopen for viewer in env.viewers):
            actions = [policy.action(observations[i]) for i, policy in enumerate(policies)]
            observations, _, terminated, truncated, _ = env.step(actions)
            env.render()
            if all(terminated) or all(truncated):
                break


if __name__ == "__main__":
    main()
