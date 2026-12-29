from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from pettingzoo.utils.env import ParallelEnv

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import AgentPair
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.actions import Action

if TYPE_CHECKING:
    from gymnasium.spaces import Space
    from numpy import ndarray

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
        OvercookedEnv,
    )
    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
        OvercookedState,
    )


class OvercookedEnvPettingZoo(ParallelEnv):
    """Expose the two physical players as named agents with stable spaces.

    Args:
        base_env: The simulator advanced by joint actions from the caller.
        agents: Policies for players zero and one. A custom policy can supply
            its own featurizer. Standard agents use the simulator's features.
    """

    def __init__(self, base_env: OvercookedEnv, agents: AgentPair) -> None:
        """Bind player names to policies and infer each feature layout once.

        Args:
            base_env: Simulator with a fixed two-player layout.
            agents: Pair in physical player order.

        Returns:
            None. Action and observation spaces remain stable across resets.

        Raises:
            TypeError: The supplied policies are not an AgentPair.
        """
        if not isinstance(agents, AgentPair):
            raise TypeError("agents must be an AgentPair object")
        self.base_env = base_env
        self.possible_agents = ["agent_0", "agent_1"]
        self.agent_map = {"agent_0": agents.a0, "agent_1": agents.a1}
        self.action_spaces = {
            name: gym.spaces.Discrete(len(Action.ALL_ACTIONS)) for name in self.possible_agents
        }
        observations, _ = self.reset()
        # Relative positions can be negative. Use the same dtype as the
        # features returned to policies, for both standard and custom rows.
        self.observation_spaces = {
            name: gym.spaces.Box(-np.inf, np.inf, shape=row.shape, dtype=row.dtype)
            for name, row in observations.items()
        }

    def _observations(self, state: OvercookedState) -> Dict[str, ndarray]:
        """Select one feature row per player from the actual simulator state.

        Args:
            state: Initial state or successor after a joint action.

        Returns:
            A float32 array per player. Custom extractors may return either
            a single private row or a pair indexed by physical player.
        """
        observations = {}
        shared = None
        for index, name in enumerate(self.possible_agents):
            # The stock Agent interface only selects actions. Some external
            # policies also expose their own sequence of observation rows.
            featurize = getattr(self.agent_map[name], "featurize", None)
            if featurize is None:
                if shared is None:
                    shared = self.base_env.featurize_state_mdp(state)
                row = shared[index]
            else:
                rows = featurize(state)
                row = rows[0] if len(rows) == 1 else rows[index]
            observations[name] = np.asarray(row, dtype=np.float32)
        return observations

    def observation_space(self, agent: str) -> Space:
        """Look up one player's fixed feature space.

        Args:
            agent: Player name from possible_agents.

        Returns:
            The same Box instance throughout the environment lifetime.
        """
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> Space:
        """Look up the discrete actions available to a named player.

        Args:
            agent: Player name from possible_agents.

        Returns:
            The player's own persistent Discrete space and sampling stream.
        """
        return self.action_spaces[agent]

    def step(
        self,
        joint_action: Dict[str, int],
    ) -> Tuple[
        Dict[str, ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        """Apply one joint action in player order regardless of dictionary order.

        Args:
            joint_action: One discrete action index for each active player.

        Returns:
            Observations, rewards, termination and truncation flags, and info
            for both players, including their last transition. The parallel
            adapter reports its collection horizon as a truncation.

        Raises:
            ValueError: The active players or their action indices do not match.
        """
        if not self.agents and not joint_action:
            return {}, {}, {}, {}, {}
        if set(joint_action) != set(self.agents) or any(
            not self.action_spaces[name].contains(joint_action[name]) for name in self.agents
        ):
            raise ValueError(f"Invalid Overcooked joint action {joint_action!r}")
        actions = tuple(Action.ALL_ACTIONS[joint_action[name]] for name in self.agents)
        state, reward, done, truncated, info = self.base_env.step(actions)
        terminal = bool(done and self.base_env.mdp.is_terminal(state))
        timeout = bool((truncated or done) and not terminal)
        # Keep the names for the final reply even as the live roster empties.
        players = self.agents
        if terminal or timeout:
            self.agents = []
        return (
            self._observations(state),
            {name: reward for name in players},
            {name: terminal for name in players},
            {name: timeout for name in players},
            {name: dict(info) for name in players},
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, ndarray], Dict[str, Dict[str, Any]]]:
        """Restore both players and observe the actual starting state.

        Args:
            seed: Optional seed for independent per-player action samples.
            options: Reserved for the parallel API. No custom options are supported.

        Returns:
            Initial feature rows and empty per-player diagnostics.

        Raises:
            ValueError: Nonempty options were supplied.
        """
        if options:
            raise ValueError("Overcooked reset accepts no options")
        if seed is not None:
            streams = np.random.SeedSequence(seed).spawn(len(self.possible_agents))
            for name, stream in zip(self.possible_agents, streams):
                self.action_spaces[name].seed(int(stream.generate_state(1)[0]))
        self.base_env.reset()
        self.agents = self.possible_agents[:]
        return self._observations(self.base_env.state), {name: {} for name in self.agents}

    def render(self, mode: str = "human", close: bool = False) -> None:
        """Provide the PettingZoo rendering hook; this adapter currently performs no rendering.

        Args:
            mode (str): Operation or rendering mode selected by the caller. Defaults to
                ``'human'``. Accepted for interface compatibility; this implementation does not
                read it directly.
            close (bool): Whether geometry is filled or its final vertex connects back to the
                first vertex. Defaults to ``False``. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        pass
