from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence, Tuple, Union
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv


class EndingBackend(gym.Env):
    """Supply controlled endings underneath production Gym adapters.

    Args:
        mode: ``terminal``, ``truncated``, ``both``, or ``continuing`` at step two.
        seed: Stable observation identifier, independent of global random state.
        legacy: Return the four-item Gym API instead of explicit five-item flags.
        overcooked: Supply the native Overcooked observation/reward structure.

    Attributes:
        t: Number of transitions taken since reset.
        closed: Whether the owner released this backend.
    """

    def __init__(
        self,
        mode: str,
        seed: int = 0,
        legacy: bool = False,
        overcooked: bool = False,
    ) -> None:
        """Initialize two agents with three features and three actions each.

        Args:
            mode: Ending scenario reached at the second backend transition.
            seed: Identifier retained in the third observation feature.
            legacy: Select the four-item step signature.
            overcooked: Select native Overcooked observation/reward containers.

        Returns:
            None: Allocates spaces and episode bookkeeping without native resources.
        """
        self.mode = mode
        self.identifier = seed
        self.legacy = legacy
        self.overcooked = overcooked
        self.t: int = 0
        self.closed: bool = False
        self.ended: bool = False
        self.n_agents: int = 2
        self.observation_space = gym.spaces.Tuple(tuple(
            gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32) for _ in range(2)
        ))
        if overcooked:
            self.observation_space = gym.spaces.Dict(
                {
                    "both_agent_obs": self.observation_space,
                    "other_agent_env_idx": gym.spaces.Discrete(2),
                },
            )
        self.action_space = gym.spaces.Tuple(tuple(gym.spaces.Discrete(3) for _ in range(2)))

    def observations(self) -> Any:
        """Return timestep, agent ID, and seed without changing state.

        Returns:
            Any: Two float32 vectors of shape ``(3,)``, optionally inside the native
            Overcooked dictionary used by its real observation adapter.
        """
        observations = tuple(
            np.asarray([self.t, agent, self.identifier], dtype=np.float32) for agent in range(2)
        )
        if self.overcooked:
            return {"both_agent_obs": observations, "other_agent_env_idx": 1}
        return observations

    def seed(self, seed: Optional[int] = None) -> None:
        """Set the deterministic worker identifier during Gymma construction.

        Args:
            seed: Identifier for the last observation feature. None keeps
                the identifier supplied when the backend was created.

        Returns:
            None. No random state is needed by the scripted transitions.
        """
        if seed is not None:
            self.identifier = seed

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Start at timestep zero while retaining the fixture's worker identifier.

        Args:
            seed: Accepted Gym reset argument. The separate seed method
                controls the observation identifier.
            options: Accepted Gym reset options; no additional behavior is configured.

        Returns:
            Tuple: Initial observation and an empty native information dictionary.
        """
        self.t = 0
        self.ended = False
        return self.observations(), {}

    def step(self, actions: Sequence[int]) -> Tuple[Any, ...]:
        """Emit one transition and fail if a runner steps after native completion.

        Args:
            actions: Two legal action indices; action choice does not affect the ending.

        Returns:
            Tuple: A four/five-item Gym transition with final observations and
            two 0.5 rewards or a scalar 1.0 for Overcooked. Each adapter applies
            its own scoring rule. Diagnostics include a marker to test ownership.
        """
        assert not self.ended, "A completed backend was stepped again"
        assert len(actions) == 2 and all(0 <= int(action) < 3 for action in actions)
        self.t += 1
        terminal = self.t >= 2 and self.mode in ("terminal", "both")
        truncated = self.t >= 2 and self.mode in ("truncated", "both")
        self.ended = terminal or truncated
        info = {"marker": self.t, "shaped_r_by_agent": [0.25, 0.75]}
        reward = 1.0 if self.overcooked else [0.5, 0.5]
        if self.legacy:
            info["TimeLimit.truncated"] = truncated and not terminal
            return self.observations(), reward, [self.ended] * 2, info
        return self.observations(), reward, [terminal] * 2, [truncated] * 2, info

    def close(self) -> None:
        """Record explicit ownership cleanup.

        Returns:
            None: Marks this backend closed without destroying observation evidence.
        """
        self.closed = True


def make_wrapped_ending(
    kind: str = "gymma",
    mode: str = "truncated",
    seed: int = 0,
    legacy: bool = False,
    limit: int = 2,
) -> MultiAgentEnv:
    """Run production reset and step methods over a deterministic backend.

    Gymma initializes its own action masks, reset rules, padding and time
    limit. Replacing only registration and backend creation keeps these
    defaults in sync with an ordinary particle task.

    Args:
        kind: One of the five Gym-based public wrapper registry keys.
        mode: Native ending scenario at step two.
        seed: Identifier used to distinguish worker observations.
        legacy: Select a legacy backend signature.
        limit: External collection cap applied by the real time-limit wrapper.

    Returns:
        A production wrapper with real time-limit and observation adapters.
        The caller owns the returned environment and must close it.
    """
    backend = EndingBackend(mode, seed, legacy, overcooked=kind == "overcooked")
    if kind == "gymma":
        from pymarlzooplus.envs import gym_wrapper

        with patch.object(gym_wrapper, "ensure_gym_registration"):
            with patch.object(gym, "make", return_value=backend):
                return gym_wrapper._GymmaWrapper(
                    "mpe:ending-fixture-v0",
                    time_limit=limit,
                    seed=seed,
                )

    classes = {
        "boxpushing": ("boxpushing_wrapper", "_BoxPushingWrapper", "TimeLimitBP"),
        "capturetarget": ("capturetarget_wrapper", "_CaptureTargetWrapper", "TimeLimitCT"),
        "pressureplate": (
            "pressureplate_wrapper",
            "_PressurePlateWrapper",
            "TimeLimitPressurePlate",
        ),
        "overcooked": ("overcooked_wrapper", "_OvercookedWrapper", "TimeLimitOvercooked"),
    }
    module_name, wrapper_name, limit_name = classes[kind]
    module = importlib.import_module("pymarlzooplus.envs." + module_name)
    wrapper_class = getattr(module, wrapper_name)
    environment = wrapper_class.__new__(wrapper_class)
    time_limit = getattr(module, limit_name)(backend, max_episode_steps=limit)
    environment.original_env = backend
    environment.timelimit_env = time_limit
    environment._env = time_limit
    environment._seed = seed
    environment.episode_limit = limit
    environment.n_agents = 2
    environment.action_space = int(backend.action_space[0].n)
    environment.render_bool = False
    environment.render_capable = False
    environment.internal_print_info = None
    environment._obs = None
    environment._info = None
    if kind == "overcooked":
        environment._frame_viewer = None
        environment._env = module.ObservationOvercooked(time_limit)
        environment.reward_type = "sparse"
    return environment


class ParallelEndingBackend:
    """Expose PettingZoo-style dictionaries and deterministic Atari-sized frames.

    Args:
        terminal_at: Backend transition containing a genuine terminal event, if any.
        truncated_at: Backend transition containing native truncation, if any.
        image: Return HWC uint8 frames instead of three-feature agent vectors.
        first_only: End only the first agent to exercise the any-agent team rule.

    Attributes:
        t: Number of actual backend steps, including Atari substeps.
        possible_agents: Stable two-player ordering used by public wrappers.
    """

    possible_agents = ("first_0", "second_0")

    def __init__(
        self,
        terminal_at: Optional[int] = None,
        truncated_at: Optional[int] = None,
        image: bool = False,
        first_only: bool = False,
    ) -> None:
        """Configure independent native stopping events and a quiet Atari HUD.

        Args:
            terminal_at: Optional terminal event transition.
            truncated_at: Optional native truncation transition.
            image: Select Atari-shaped uint8 observation frames.
            first_only: Apply native ending flags only to the first agent.

        Returns:
            None: Starts an open backend at timestep zero.
        """
        self.agents = list(self.possible_agents)
        self.terminal_at = terminal_at
        self.truncated_at = truncated_at
        self.image = image
        self.first_only = first_only
        self.t: int = 0
        self.ended: bool = False
        self.closed: bool = False
        self.unwrapped = self
        self.ale = SimpleNamespace(getRAM=lambda: np.zeros(128, dtype=np.uint8))

    def observations(self) -> Dict[str, np.ndarray]:
        """Encode the current transition and representative player/HUD colors.

        Returns:
            Dict: Independent ``(210,160,3)`` RGB images or ``(3,)`` feature vectors.
        """
        if self.image:
            frame = np.zeros((210, 160, 3), dtype=np.uint8)
            # A gray increment of twenty survives OpenCV grayscale quantization;
            # a one-level red-only increment can round down to a zero difference.
            frame[100, 100] = [20 * self.t] * 3
            for row, color in (
                (30, [232, 232, 74]),
                (40, [197, 124, 238]),
                (50, [162, 134, 56]),
                (60, [50, 132, 50]),
            ):
                frame[row, 30] = color
                frame[5, row] = color
            return {agent: frame.copy() for agent in self.possible_agents}
        return {
            agent: np.asarray([self.t, i, 0], dtype=np.float32)
            for i, agent in enumerate(self.possible_agents)
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the controlled backend without replacing its stopping configuration.

        Args:
            seed: Accepted PettingZoo seed argument; the fixture is deterministic.
            options: Accepted PettingZoo reset options.

        Returns:
            Tuple: Current agent-keyed observations and empty diagnostics.
        """
        self.t = 0
        self.ended = False
        return self.observations(), {}

    def action_space(self, agent: str) -> gym.spaces.Discrete:
        """Describe a discrete backend unless a test supplies a continuous space.

        Args:
            agent: One of the two stable PettingZoo player names.

        Returns:
            Three valid choices for the requested player.
        """
        assert agent in self.possible_agents
        return gym.spaces.Discrete(3)

    def step(self, actions: Dict[str, Union[int, np.ndarray]]) -> Tuple[Dict[str, Any], ...]:
        """Return a native PettingZoo transition and reject post-ending stepping.

        Args:
            actions: Discrete indices or Box vectors for the two players in this transition.

        Returns:
            Tuple: Final observations, per-agent unit rewards, terminal/truncation
            dictionaries, and native diagnostics.
        """
        assert not self.ended, "A completed PettingZoo backend was stepped again"
        assert set(actions) == set(self.possible_agents)
        self.t += 1
        terminal = self.terminal_at is not None and self.t >= self.terminal_at
        truncated = self.truncated_at is not None and self.t >= self.truncated_at
        self.ended = terminal or truncated
        terminals = {
            a: terminal and (not self.first_only or i == 0)
            for i, a in enumerate(self.possible_agents)
        }
        truncations = {
            a: truncated and (not self.first_only or i == 0)
            for i, a in enumerate(self.possible_agents)
        }
        rewards = {agent: 1.0 for agent in self.possible_agents}
        return self.observations(), rewards, terminals, truncations, {}

    def close(self) -> None:
        """Record backend cleanup.

        Returns:
            None: Marks this fixture closed.
        """
        self.closed = True
