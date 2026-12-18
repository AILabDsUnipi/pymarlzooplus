from __future__ import annotations

import json
import os
import unittest
from importlib.metadata import version
from pathlib import Path
from typing import Dict

import numpy as np
import pygame
from numpy import ndarray
from pettingzoo import ParallelEnv
from PIL import Image

from pymarlzooplus.utils.environments.env_utils import pettingzoo_make


class TestWaterworldCompatibility(unittest.TestCase):
    """Check real Waterworld initialization, physics, and rendering across dependency stacks.

    Environments use the production factory and unchanged PettingZoo implementation.
    Every test owns and closes its environment, including on an assertion failure.
    RGB evidence and installed versions are saved for independent CI inspection.
    Human rendering requires a display, supplied by Xvfb in the compatibility workflow.
    """

    @staticmethod
    def make_environment(render_mode: str) -> ParallelEnv:
        """Create a small Waterworld scene containing both affected moving-object types.

        Args:
            render_mode: PettingZoo's ``rgb_array`` or ``human`` rendering mode.

        Returns:
            ParallelEnv: Owned environment with two pursuers, evaders, and poison objects.

        Raises:
            AssertionError: The production factory cannot construct Waterworld.
        """
        env = pettingzoo_make(
            "waterworld_v4",
            {
                "render_mode": render_mode,
                "max_cycles": 32,
                "n_pursuers": 2,
                "n_evaders": 2,
                "n_poisons": 2,
                "n_coop": 2,
                "n_sensors": 8,
            },
        )
        if env is None:
            raise AssertionError("Waterworld factory returned no environment")
        return env

    @staticmethod
    def artifact_directory() -> Path:
        """Create the destination for unchanged rendered frames and measured physics values.

        Returns:
            Path: CI-configured directory, or the local compatibility-artifacts directory.
        """
        directory = Path(os.environ.get("PYMARL_COMPAT_ARTIFACTS", "compatibility-artifacts"))
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def assert_observations(self, env: ParallelEnv, observations: Dict[str, ndarray]) -> None:
        """Check that every pursuer receives a finite vector with its declared sensor shape.

        Args:
            env: Active Waterworld instance supplying the per-agent observation spaces.
            observations: Agent-keyed vectors returned by a real reset or physics step.

        Returns:
            None: Missing agents, changed sensor dimensions, or nonfinite values fail.
        """
        self.assertEqual(set(observations), set(env.possible_agents))
        for agent, observation in observations.items():
            self.assertEqual(observation.shape, env.observation_space(agent).shape)
            self.assertTrue(np.isfinite(observation).all())

    def test_reset_step_and_rgb_render(self) -> None:
        """Verify finite velocities, moving objects, sensor outputs, and actual RGB rendering.

        Returns:
            None: Two independent seeds must complete sixteen parallel physics steps.
                NumPy 2.4's one-element-array conversion failure surfaces during reset,
                before any assertions can inspect Pymunk's scalar velocity components.
                Writes RGB frames and a JSON report, and always closes the environment.
        """
        directory = self.artifact_directory()
        report = {
            "numpy": np.__version__,
            "pettingzoo": version("pettingzoo"),
            "pymunk": version("pymunk"),
            "seeds": [],
        }
        env = self.make_environment("rgb_array")
        try:
            for seed in (7, 2024):
                observations, _ = env.reset(seed=seed)
                self.assert_observations(env, observations)
                world = env.unwrapped.env
                objects = world.evaders + world.poisons
                # Each row represents one evader or poison object; columns are vx, vy.
                # Pymunk must accept the initialization values without a test-side cast
                # or patch to the environment's velocity generation.
                velocities = np.asarray([obj.body.velocity for obj in objects])
                self.assertEqual(velocities.shape, (4, 2))
                self.assertTrue(np.isfinite(velocities).all())
                self.assertTrue(np.all(np.linalg.norm(velocities, axis=1) > 0))
                speed_limits = np.asarray([obj.shape.max_speed for obj in objects])
                self.assertTrue(np.all(np.abs(velocities) <= speed_limits[:, None]))
                initial_positions = np.asarray([obj.body.position for obj in objects])
                for _ in range(16):
                    actions = {
                        agent: np.full(
                            env.action_space(agent).shape,
                            0.25,
                            dtype=env.action_space(agent).dtype,
                        )
                        for agent in env.agents
                    }
                    observations, rewards, terminated, truncated, _ = env.step(actions)
                    self.assert_observations(env, observations)
                    self.assertEqual(set(rewards), set(env.possible_agents))
                    self.assertTrue(np.isfinite(list(rewards.values())).all())
                    self.assertFalse(any(terminated.values()) or any(truncated.values()))
                final_positions = np.asarray([obj.body.position for obj in objects])
                self.assertFalse(np.array_equal(initial_positions, final_positions))
                frame = env.render()
                self.assertIsInstance(frame, np.ndarray)
                self.assertEqual(frame.dtype, np.uint8)
                self.assertEqual(frame.ndim, 3)
                self.assertEqual(frame.shape[-1], 3)
                self.assertGreater(int(frame.max()), int(frame.min()))
                Image.fromarray(frame).save(directory / f"waterworld-seed{seed}.png")
                report["seeds"].append(
                    {
                        "seed": seed,
                        "steps": 16,
                        "rgb_shape": list(frame.shape),
                        "initial_velocities": velocities.tolist(),
                        "initial_positions": initial_positions.tolist(),
                        "final_positions": final_positions.tolist(),
                    }
                )
        finally:
            env.close()
            (directory / "waterworld.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )

    def test_human_render_and_close(self) -> None:
        """Open a real display, advance the environment, and verify display cleanup.

        Returns:
            None: Human mode must create a pygame display surface and release it on
                close. Repeated close must remain safe. CI runs this under Xvfb.
        """
        env = self.make_environment("human")
        try:
            env.reset(seed=7)
            for _ in range(2):
                env.step(
                    {
                        agent: np.zeros(
                            env.action_space(agent).shape,
                            dtype=env.action_space(agent).dtype,
                        )
                        for agent in env.agents
                    }
                )
            env.render()
            surface = pygame.display.get_surface()
            self.assertIsNotNone(surface)
            pygame.image.save(surface, str(self.artifact_directory() / "waterworld-human.png"))
        finally:
            env.close()
        self.assertFalse(pygame.display.get_init())
        env.close()


if __name__ == "__main__":
    unittest.main()
