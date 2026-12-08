"""Bundled Overcooked overcooked ai py package.

Package initialization exposes the environment's public objects or registers its supported
variants.
"""

from gymnasium import register

register(
    id="Overcooked-v0",
    entry_point="pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env:Overcooked",
)
