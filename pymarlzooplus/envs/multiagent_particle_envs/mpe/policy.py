from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Union

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import (
        MultiAgentEnv as ParticleEnv,
    )


class Policy:
    """Interface for policies selecting actions from particle-world observations."""

    def action(self, obs: Union[ndarray, Sequence[ndarray], Dict[str, Any]]) -> Union[int, ndarray]:
        """Select one action for a particle agent.

        Args:
            obs: The agent's observation in its scenario-specific representation.

        Returns:
            An index or control vector accepted by the agent's action space.

        Raises:
            NotImplementedError: A subclass must implement action selection.
        """
        raise NotImplementedError()


class InteractivePolicy(Policy):
    """Drive one agent using arrow keys in its dedicated particle viewer.

    Args:
        env: A particle environment rendered with one window per agent.
        agent_index: Policy agent controlled by this window.

    Attributes:
        move: Held keys in left, right, up, down order.
        comm: Reserved communication controls. The keyboard only selects movement.
    """

    def __init__(self, env: ParticleEnv, agent_index: int) -> None:
        """Register press and release handlers on an existing agent window.

        Args:
            env: Particle environment that owns the viewer and agent.
            agent_index: Index of the controlled agent in policy order.

        Returns:
            None. The environment retains ownership of the window.

        Raises:
            RuntimeError: The agent's viewer has not been created yet.
        """
        super().__init__()
        self.env = env
        self.agent_index = agent_index
        self.move: List[bool] = [False] * 4
        self.comm: List[bool] = [False] * env.world.dim_c
        viewer = env.viewers[agent_index]
        if viewer is None:
            raise RuntimeError("Render the particle environment before binding keyboard controls")
        viewer.window.on_key_press = self.key_press
        viewer.window.on_key_release = self.key_release

    def action(self, obs: Union[ndarray, Sequence[ndarray], Dict[str, Any]]) -> int:
        """Encode one legal movement and, for speaking agents, message zero.

        Args:
            obs: Current observation. Only keyboard input controls movement.

        Returns:
            One discrete index. Opposite keys cancel on each axis. Horizontal
            movement takes priority when both axes are active.
        """
        agent = self.env.agents[self.agent_index]
        if not agent.movable:
            return 0

        # The two native decoders use opposite signs for each pair of indices.
        # Adapt the keyboard here so trained policies keep their original mapping.
        left, right, up, down = (1, 2, 4, 3) if self.env.discrete_action_input else (2, 1, 3, 4)
        movement = 0
        if self.move[0] != self.move[1]:
            movement = left if self.move[0] else right
        elif self.move[2] != self.move[3]:
            movement = up if self.move[2] else down

        # The message varies fastest in a joint movement/message space.
        return movement if agent.silent else movement * self.env.world.dim_c

    def _set_key(self, symbol: int, pressed: bool) -> None:
        """Update a single arrow key without requiring a display at import time.

        Args:
            symbol: Pyglet key code delivered by the window.
            pressed: Whether the key is currently held down.

        Returns:
            None. Unrelated keys leave all controls unchanged.
        """
        from pyglet.window import key

        arrows = (key.LEFT, key.RIGHT, key.UP, key.DOWN)
        if symbol in arrows:
            self.move[arrows.index(symbol)] = pressed

    def key_press(self, k: int, mod: int) -> None:
        """Record a key press from the agent's window.

        Args:
            k: Pyglet key symbol.
            mod: Modifier mask, ignored for arrow keys.

        Returns:
            None. Movement persists until the corresponding release.
        """
        self._set_key(k, True)

    def key_release(self, k: int, mod: int) -> None:
        """Clear a released key in the agent's window.

        Args:
            k: Pyglet key symbol.
            mod: Modifier mask, ignored for arrow keys.

        Returns:
            None. Other held keys keep their previous state.
        """
        self._set_key(k, False)
