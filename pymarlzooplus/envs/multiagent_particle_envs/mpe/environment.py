from __future__ import annotations

import copy
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

if TYPE_CHECKING:
    from gymnasium.spaces import Space
    from numpy import ndarray

    from pymarlzooplus.envs.multiagent_particle_envs.mpe.core import Agent, World
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.rendering import Viewer
    from pymarlzooplus.envs.multiagent_particle_envs.mpe.scenario import ParticleInfo


# environment for all agents in the multiagent world
# currently code assumes that no agents will be created/destroyed at runtime!
class MultiAgentEnv(gym.Env):
    """Gymnasium environment delegating rewards, observations, resets, and optional termination to
    a scenario.

    The world owns physical state. This adapter maps discrete policy actions into
    physical/communication controls and collects per-agent results after one shared world step.

    Attributes:
        reward_is_global: Gymma sets this for a callback that already returns
            a single team score independently of its agent argument.
        return_team_total: Gymma requests the sum of individual payoffs once
            for collaborative scenarios with agent-specific rewards. Standalone
            particle environments keep their per-agent reward vectors.

    Args:
        world (World): Particle-world state containing agents, landmarks, dynamics
            constants, and communication channels.
        reset_callback (Optional[Callable[[World], None]]): Scenario callback that resets
            the particle world in place. Without it, resets restore the initial layout.
        reward_callback (Optional[Callable[[Agent, World], float]]): Scenario callback
            computing one agent reward from the current world. Defaults to ``None``.
        observation_callback (Optional[Callable[[Agent, World], ndarray]]): Scenario
            callback encoding one agent observation. Omit for empty float32 vectors.
        info_callback: Optional callback returning per-agent benchmark data.
        done_callback (Optional[Callable[[Agent, World], bool]]): Scenario callback testing
            termination for the selected agent. Defaults to ``None``.
        shared_viewer (bool): Whether every agent shares one rendering camera. Defaults to
            ``True``.
        post_step_callback: Optional scenario update after physics and before rewards.
    """

    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(
        self,
        world: World,
        reset_callback: Optional[Callable[[World], None]] = None,
        reward_callback: Optional[Callable[[Agent, World], float]] = None,
        observation_callback: Optional[Callable[[Agent, World], ndarray]] = None,
        info_callback: Optional[Callable[[Agent, World], ParticleInfo]] = None,
        done_callback: Optional[Callable[[Agent, World], bool]] = None,
        shared_viewer: bool = True,
        post_step_callback: Optional[Callable[[World], None]] = None,
    ) -> None:
        """Copy the particle world and build one action space per policy agent.

        Silent agents need only movement commands, even when the world has
        no communication channels. Viewer creation is deferred until render.

        Args:
            world (World): Particle-world state containing agents, landmarks, dynamics
                constants, and communication channels.
            reset_callback (Optional[Callable[[World], None]]): Scenario callback that resets
                the particle world in place. Without it, retain a snapshot for resets.
            reward_callback (Optional[Callable[[Agent, World], float]]): Scenario callback
                computing one agent reward from the current world. Defaults to ``None``.
            observation_callback (Optional[Callable[[Agent, World], ndarray]]): Scenario
                callback encoding one agent observation. Omit for empty float32 vectors.
            info_callback: Optional callback returning per-agent benchmark data.
            done_callback (Optional[Callable[[Agent, World], bool]]): Scenario callback testing
                termination for the selected agent. Defaults to ``None``.
            shared_viewer (bool): Whether every agent shares one rendering camera. Defaults to
                ``True``.
            post_step_callback: Invalidate scenario caches once after each physics update.

        Returns:
            None: Initializes the instance in place.
        """

        world = copy.deepcopy(world)
        self.world = world
        self.agents = self.world.policy_agents
        # set required vectorized gym env property
        self.n = len(world.policy_agents)
        # scenario callbacks
        self.reset_callback = reset_callback
        self.reward_callback = reward_callback
        self.observation_callback = observation_callback
        self.info_callback = info_callback
        self.done_callback = done_callback
        self.post_step_callback = post_step_callback
        # environment parameters
        self.discrete_action_space = True
        # if true, action is a number 0...N, otherwise action is a one-hot N-dimensional vector
        self.discrete_action_input = False
        # if true, even the action is continuous, action will be performed discretely
        self.force_discrete_action = world.discrete_action
        # if true, every agent has the same reward
        self.shared_reward = world.collaborative
        self.reward_is_global: bool = False
        self.return_team_total: bool = False
        self.time = 0

        # configure spaces
        self.action_space = []  # type: ignore[override]
        self.observation_space = []  # type: ignore[override]
        for agent in self.agents:
            total_action_space = []
            # physical action space
            if self.discrete_action_space:
                u_action_space = spaces.Discrete(world.dim_p * 2 + 1)
            else:
                u_action_space = spaces.Box(
                    low=-agent.u_range,
                    high=+agent.u_range,
                    shape=(world.dim_p,),
                    dtype=np.float32,
                )
            if agent.movable:
                total_action_space.append(u_action_space)
            # Silent worlds can have dim_c=0, which is not a categorical space.
            if not agent.silent:
                if self.discrete_action_space:
                    c_action_space = spaces.Discrete(world.dim_c)
                else:
                    c_action_space = spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(world.dim_c,),
                        dtype=np.float32,
                    )
                total_action_space.append(c_action_space)
            # total action space
            if len(total_action_space) > 1:
                # A controller samples one categorical index over the Cartesian product.
                act_space = spaces.Discrete(int(np.prod([s.n for s in total_action_space])))
                self.action_space.append(act_space)  # type: ignore[override]
            else:
                self.action_space.append(total_action_space[0])  # type: ignore[override]
            # observation space
            obs_dim = len(self._get_obs(agent))
            self.observation_space.append(  # type: ignore[override]
                spaces.Box(low=-np.inf, high=+np.inf, shape=(obs_dim,), dtype=np.float32)
            )
            agent.action.c = np.zeros(self.world.dim_c)

        self.action_space = spaces.Tuple(tuple(self.action_space))  # type: ignore[override]
        self.observation_space = spaces.Tuple(tuple(self.observation_space))  # type: ignore[override]
        self.n_agents = self.n
        self._initial_world: Optional[World] = (
            copy.deepcopy(world) if reset_callback is None else None
        )

        # rendering
        self.render_geoms = None
        self.render_geoms_xform = None
        self.shared_viewer = shared_viewer
        self.viewers: List[Optional[Viewer]] = [None] * (1 if shared_viewer else self.n)
        self._reset_render()

    def seed(self, seed: Optional[int]) -> None:
        """Forward the seed to the particle world and initialize adapter randomness.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator.

        Returns:
            None: No value is returned.
        """
        if seed is not None:
            self._np_random, seed = seeding.np_random(seed)
            self.world.seed(seed)

    def step(
        self,
        action_n: Union[Sequence[Union[int, ndarray]], ndarray],
    ) -> Tuple[List[ndarray], Union[float, List[float]], List[bool], List[bool], Dict[str, Any]]:
        """Validate one joint action and advance the particle world by one step.

        Args:
            action_n: One index per policy agent in world order. An agent that
                can both move and speak uses one joint movement/message index.

        Returns:
            Per-agent observations, rewards, terminal flags, false truncation
            flags and scenario diagnostics. Gymma can request a scalar global
            score or a single sum of individual payoffs. By default collaborative
            worlds repeat the team total for each agent.

        Raises:
            ValueError: The number of actions or a per-agent index is invalid.
                Rejected commands leave all controls and the world unchanged.
        """
        # Agents can have different action counts. Check the last agent's
        # command before overwriting even the first agent's movement or speech.
        if not isinstance(action_n, Sequence) and not (
            isinstance(action_n, np.ndarray) and action_n.ndim > 0
        ):
            raise ValueError(f"Expected a sequence of {self.n} particle actions")
        if len(action_n) != self.n:
            raise ValueError(f"Expected {self.n} particle actions, got {len(action_n)}")
        for i, space in enumerate(self.action_space.spaces):
            if isinstance(action_n[i], (bool, np.bool_)) or not space.contains(action_n[i]):
                raise ValueError(f"Invalid particle action {action_n[i]} for agent {i} ({space})")

        obs_n = []
        reward_n = []
        done_n = []
        info_n = {"n": []}
        self.agents = self.world.policy_agents
        # set action for each agent
        for i, agent in enumerate(self.agents):
            self._set_action(action_n[i], agent, self.action_space[i])
        # advance world state
        # The scenario sees the state after all agents' controls have been applied
        # in one shared physics step.
        self.world.step()
        if self.post_step_callback is not None:
            self.post_step_callback(self.world)

        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            if not self.reward_is_global:
                reward_n.append(self._get_reward(agent))
            done_n.append(self._get_done(agent))

            info_n["n"].append(self._get_info(agent))

        reward: Union[float, List[float]]
        if self.reward_is_global:
            # The callback accepts an agent for the shared MPE interface but
            # computes one score from all positions in the post-step world.
            reward = self._get_reward(self.agents[0])
        elif self.shared_reward:
            # The payoffs may differ. Sum them before deciding whether each
            # policy agent needs its own copy of the collaborative reward.
            total = np.sum(reward_n)
            reward = float(total) if self.return_team_total else [total] * self.n
        else:
            reward = reward_n

        # Just for support with gymnasium
        truncated = [False] * len(done_n)

        return obs_n, reward, done_n, truncated, info_n

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Tuple[ndarray, ...], Dict[str, Any]]:
        """Reset the scenario or restore the original world and clear rendering caches.

        Args:
            seed: Optional seed for the adapter and world. If omitted, random
                draws continue from the preceding episode.
            options: Only ``None`` and an empty dictionary are supported.

        Returns:
            One float32 vector per policy agent and an empty info dictionary.

        Raises:
            ValueError: Unsupported reset options, before reseeding or changing the world.
        """
        if options is not None and (not isinstance(options, dict) or options):
            raise ValueError("Particle environments do not support reset options")
        if seed is not None:
            super().reset(seed=seed, options=options)
            self.world.seed(seed)

        if self.reset_callback is not None:
            self.reset_callback(self.world)
        elif self._initial_world is not None:
            # Restore physical state without replaying the same noise every episode.
            rng = self.world.np_random
            self.world = copy.deepcopy(self._initial_world)
            self.world.np_random = rng
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n = []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))

        # Dictionary returned just for compatibility with gymnasium
        return tuple(obs_n), {}

    # get info used for benchmarking
    def _get_info(self, agent: Agent) -> ParticleInfo:
        """Collect diagnostics without changing the scenario's metric format.

        Args:
            agent: Policy agent whose step information is requested.

        Returns:
            A score, observation array, tuple of metrics or custom diagnostic
            mapping. Without a callback each agent gets an empty dictionary.
        """
        if self.info_callback is None:
            return {}
        return self.info_callback(agent, self.world)

    # get observation for a particular agent
    def _get_obs(self, agent: Agent) -> ndarray:
        """Return the agent's float32 scenario observation, or an empty vector when no callback is
        configured.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.

        Returns:
            ndarray: the agent's float32 scenario observation, or an empty vector when no
                callback is configured.
        """
        if self.observation_callback is None:
            return np.empty(0, dtype=np.float32)
        return self.observation_callback(agent, self.world).astype(np.float32)

    # get dones for a particular agent
    # unused right now -- agents are allowed to go beyond the viewing screen
    def _get_done(self, agent: Agent) -> bool:
        """Return the scenario termination flag, defaulting to false without a callback.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.

        Returns:
            bool: the scenario termination flag, defaulting to false without a callback.
        """
        if self.done_callback is None:
            return False
        return self.done_callback(agent, self.world)

    # get reward for a particular agent
    def _get_reward(self, agent: Agent) -> float:
        """Return the scenario reward for an agent, defaulting to zero without a callback.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.

        Returns:
            float: the scenario reward for an agent, defaulting to zero without a callback.
        """
        if self.reward_callback is None:
            return 0.0
        return self.reward_callback(agent, self.world)

    # set env action for a particular agent
    def _set_action(
        self,
        action: Union[int, ndarray, Sequence[float]],
        agent: Agent,
        action_space: Space,
        time: Optional[int] = None,
    ) -> None:
        """Store one agent's controls after step has validated the full joint action.

        Discrete directions become signed force components scaled by acceleration; communication
        signals use the remaining action components.

        Args:
            action: Validated discrete index or continuous control vector.
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.
            action_space (Space): Gymnasium space defining the accepted observation or action
                representation.
            time (Optional[int]): Step or episode counter used by the rollout, state, or
                stopping rule. Defaults to ``None``. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        agent.action.u = np.zeros(self.world.dim_p)
        agent.action.c = np.zeros(self.world.dim_c)
        # process action
        # Decode a joint index into one movement and one message. Single-component
        # policies keep their original ordering (including the no-movement action).
        if isinstance(action_space, spaces.Discrete):
            if agent.movable and not agent.silent:
                movement, message = divmod(int(action), self.world.dim_c)
                components = [(movement, 2 * self.world.dim_p + 1), (message, self.world.dim_c)]
            else:
                components = [(int(action), action_space.n)]
            action = []
            for index, width in components:
                vector = np.zeros(width)
                vector[index] = 1.0
                action.append(index if self.discrete_action_input else vector)
        else:
            action = [action]

        if agent.movable:
            # physical action
            if self.discrete_action_input:
                agent.action.u = np.zeros(self.world.dim_p)
                # process discrete action
                if action[0] == 1:
                    agent.action.u[0] = -1.0
                if action[0] == 2:
                    agent.action.u[0] = +1.0
                if action[0] == 3:
                    agent.action.u[1] = -1.0
                if action[0] == 4:
                    agent.action.u[1] = +1.0
            else:
                if self.force_discrete_action:
                    d = np.argmax(action[0])
                    action[0][:] = 0.0
                    action[0][d] = 1.0
                if self.discrete_action_space:
                    agent.action.u[0] += action[0][1] - action[0][2]
                    agent.action.u[1] += action[0][3] - action[0][4]
                else:
                    agent.action.u = action[0]
            sensitivity = 5.0
            if agent.accel is not None:
                sensitivity = agent.accel
            agent.action.u *= sensitivity
            action = action[1:]
        if not agent.silent:
            # communication action
            if self.discrete_action_input:
                agent.action.c = np.zeros(self.world.dim_c)
                agent.action.c[action[0]] = 1.0
            else:
                agent.action.c = action[0]
            action = action[1:]
        # make sure we used all elements of action
        assert len(action) == 0

    # reset rendering assets
    def _reset_render(self) -> None:
        """Invalidate cached geometry after a reset so rendering reflects the new world.

        Returns:
            None: No value is returned.
        """
        self.render_geoms = None
        self.render_geoms_xform = None

    # render environment
    def render(self, mode: str = "human") -> Union[ndarray, List[Optional[ndarray]], None]:
        """Render agents and landmarks in shared or per-agent views, optionally returning RGB
        frames. Only the first three entity-color channels are display RGB; some
        communication scenarios retain additional channels as task state. Rendering
        leaves that state untouched and chooses agent transparency separately.

        Args:
            mode (str): Operation or rendering mode selected by the caller. Defaults to
                ``'human'``.

        Returns:
            Union[ndarray, List[Optional[ndarray]], None]: A uint8 RGB array with shape
                ``(height, width, 3)`` in rgb_array mode, or None in human mode. With
                separate agent cameras, return one such result per viewer in agent order.
        """
        if mode == "human":
            alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            message = ""
            for agent in self.world.agents:
                comm = []
                for other in self.world.agents:
                    if other is agent:
                        continue
                    if np.all(other.state.c == 0):
                        word = "_"
                    else:
                        word = alphabet[np.argmax(other.state.c)]
                    message += other.name + " to " + agent.name + ": " + word + "   "
            print(message)

        for i in range(len(self.viewers)):
            # create viewers (if necessary)
            if self.viewers[i] is None:
                from pymarlzooplus.envs.multiagent_particle_envs.mpe import rendering

                self.viewers[i] = rendering.Viewer(700, 700)

        # create rendering geometry
        if self.render_geoms is None:
            # import rendering only if we need it (and don't import for headless machines)
            from pymarlzooplus.envs.multiagent_particle_envs.mpe import rendering

            self.render_geoms = []
            self.render_geoms_xform = []
            for entity in self.world.entities:
                geom = rendering.make_circle(entity.size)
                xform = rendering.Transform()
                # SimpleCrypto stores four message channels in color. The fourth
                # channel is task data, not alpha; use an RGB view without mutating it.
                rgb = entity.color[:3]
                if "agent" in entity.name:
                    geom.set_color(*rgb, alpha=0.5)
                else:
                    geom.set_color(*rgb)
                geom.add_attr(xform)
                self.render_geoms.append(geom)
                self.render_geoms_xform.append(xform)

            # add geoms to viewer
            for viewer in self.viewers:
                viewer.geoms = []
                for geom in self.render_geoms:
                    viewer.add_geom(geom)

        results = []
        for i in range(len(self.viewers)):
            from pymarlzooplus.envs.multiagent_particle_envs.mpe import rendering

            # update bounds to center around agent
            cam_range = 1
            if self.shared_viewer:
                pos = np.zeros(self.world.dim_p)
            else:
                pos = self.agents[i].state.p_pos
            self.viewers[i].set_bounds(
                pos[0] - cam_range, pos[0] + cam_range, pos[1] - cam_range, pos[1] + cam_range
            )
            # update geometry positions
            for e, entity in enumerate(self.world.entities):
                self.render_geoms_xform[e].set_translation(*entity.state.p_pos)
            # render to display or array
            results.append(self.viewers[i].render(return_rgb_array=mode == "rgb_array"))

        if self.shared_viewer:
            assert len(results) == 1
            return results[0]

        return results

    def close(self) -> None:
        """Close agent windows and detach the geometry owned by those viewers.

        Returns:
            None. Closing twice is safe and a subsequent render can reopen
            windows for the current state without resetting the world.
        """
        for i, viewer in enumerate(self.viewers):
            if viewer is not None:
                viewer.close()
                self.viewers[i] = None
        self._reset_render()
