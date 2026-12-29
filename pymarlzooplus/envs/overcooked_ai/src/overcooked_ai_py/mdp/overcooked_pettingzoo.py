from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from pettingzoo.utils.env import ParallelEnv

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import AgentPair
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.actions import Action

if TYPE_CHECKING:
    from gymnasium.spaces import Space
    from numpy import ndarray

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import Agent
    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
        OvercookedEnv,
    )


class OvercookedEnvPettingZoo(ParallelEnv):
    """PettingZoo adapter mapping named agents to Overcooked actions and featurized observations.

    Args:
        base_env (OvercookedEnv): Cooking environment wrapped to adapt observations,
            rewards, and episode control.
        agents (Sequence[Agent]): Policy objects in player order, combined or sampled by the
            group.
    """

    def __init__(self, base_env: OvercookedEnv, agents: Sequence[Agent]) -> None:
        """base_env: OvercookedEnv
        agents: AgentPair

        Example creating a PettingZoo env from a base_env:

        mdp = OvercookedGridworld.from_layout_name("asymmetric_advantages")
        base_env = OvercookedEnv.from_mdp(mdp, horizon=500)
        agent_pair = load_agent_pair("path/to/checkpoint", "ppo", "ppo")
        env = OvercookedEnvPettingZoo(base_env, agent_pair)

        Args:
            base_env (OvercookedEnv): Cooking environment wrapped to adapt observations,
                rewards, and episode control.
            agents (Sequence[Agent]): Policy objects in player order, combined or sampled by the
                group.

        Returns:
            None: Initializes the instance in place.
        """
        # Each member of the pair determines its own observation space.
        assert isinstance(agents, AgentPair), "agents must be an AgentPair object"

        self.agents = ["agent_0", "agent_1"]
        self.possible_agents = ["agent_0", "agent_1"]
        self.agent_map = {"agent_0": agents.a0, "agent_1": agents.a1}
        self.base_env = base_env
        self.observation_spaces = {agent: self.observation_space(agent) for agent in self.agents}
        self.action_spaces = {
            agent: gym.spaces.Discrete(len(Action.ALL_ACTIONS)) for agent in self.agents
        }
        # this is the AgentPair object
        self.reset()

    import functools

    # we want to return the same space object every time
    @functools.lru_cache(maxsize=2)
    def observation_space(self, agent: Agent) -> Space:
        """Construct the selected agent's feature space from a standard starting state.

        Args:
            agent (Agent): Policy object that maps a cooking state to an action and optional
                policy metadata.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        # the observation can be different for each agent
        agent = self.agent_map[agent]
        dummy_mdp = self.base_env.mdp
        dummy_state = dummy_mdp.get_standard_start_state()
        obs_shape = agent.featurize(dummy_state)[0].shape
        high = np.ones(obs_shape) * float("inf")
        low = np.zeros(obs_shape)
        return gym.spaces.Box(low, high, dtype=np.float32)

    # we want to return the same space object every time
    @functools.lru_cache(maxsize=1)
    def action_space(self, agent: Agent) -> Space:
        """Return the common discrete action space for an Overcooked player.

        Args:
            agent (Agent): Policy object that maps a cooking state to an action and optional
                policy metadata. Accepted for interface compatibility; this implementation does
                not read it directly.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        # the action space is the same for each agent
        return gym.spaces.Discrete(len(Action.ALL_ACTIONS))

    def step(
        self,
        joint_action: Dict[str, int],
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        """Translate named-agent action indices, step the base environment, and return per-agent
        result dictionaries.

        There is no early task termination; the base horizon supplies truncation. Clear the
        active-agent list when the episode is done.

        Args:
            joint_action: One discrete action index for each active player.

        Returns:
            Per-player observations, rewards, termination and truncation flags,
            and diagnostics for the players active at the start of this step.
        """
        actions = tuple(Action.ALL_ACTIONS[joint_action[agent]] for agent in self.agents)
        obs, reward, done, truncated, info = self.base_env.step(actions)
        # The parallel API treats the base horizon as its collection limit.
        # Preserve any true task termination and report a scalar flag per
        # player before dropping the active agent list on the final step.
        terminated = bool(done and self.base_env.mdp.is_terminal(obs))
        truncated = bool((truncated or done) and not terminated)

        def create_dict(value: Any) -> Dict[str, Any]:
            """Each agent should have the same reward, terminated, truncated, info

            Args:
                value (Any): Value copied to each player dictionary entry, or scalar fill value for
                    the encoded feature layer.

            Returns:
                Dict[str, Any]: Each agent should have the same reward, terminated, truncated, info
            """
            return {agent: value for agent in self.agents}

        def create_obs_dict(_obs: Sequence[ndarray]) -> Dict[str, Any]:
            """Observation is potentially different for each agent

            Args:
                _obs (Sequence[ndarray]): One observation array per player, converted to a
                    player-keyed dictionary.

            Returns:
                Dict[str, Any]: Observation is potentially different for each agent
            """
            return {agent: self.agent_map[agent].featurize(_obs) for agent in self.agents}

        obs = create_obs_dict(obs)
        reward = create_dict(reward)
        terminated = create_dict(terminated)
        truncated = create_dict(truncated)
        info = create_dict(info)
        if done or any(truncated.values()):
            self.agents = []
        return obs, reward, terminated, truncated, info

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset the embedded OvercookedEnv environment to the starting state

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``None``.
                Accepted for interface compatibility; this implementation does not read it
                directly.
            options (Optional[Dict[str, Any]]): Named configuration values passed to the
                selected component; supported keys depend on that component. Defaults to
                ``None``.

        Returns:
            Tuple[Dict[str, Any], Dict[str, Any]]: Tuple containing ``obs_dict``, ``{}`` in that
                order.
        """

        # Options are used just for compatibility with gymnasium
        assert options is None, "Options must be None"

        # Randomness does not affect Overcooked, so we don't pass it to the environment
        self.base_env.reset()
        dummy_mdp = self.base_env.mdp
        dummy_state = dummy_mdp.get_standard_start_state()
        # PettingZoo removes all agents at episode end. Restore them on reset.
        self.agents = self.possible_agents[:]
        # return the observations as dict
        obs_dict = {agent: self.agent_map[agent].featurize(dummy_state)[0] for agent in self.agents}
        return obs_dict, {}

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
