from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Sequence, Union

import numpy as np
from pyglet.window import key

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.multiagent_particle_envs.mpe.environment import (
        MultiAgentEnv as ParticleEnv,
    )


# individual agent policy
class Policy(object):
    """Interface for policies selecting actions from particle-world observations."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Interface for policies selecting actions from particle-world observations.

        Returns:
            None: Initializes the instance in place.
        """
        pass

    def action(self, obs: Union[ndarray, Sequence[ndarray], Dict[str, Any]]) -> ndarray:
        """Define an observation-to-action decision in a concrete policy.

        Args:
            obs (Union[ndarray, Sequence[ndarray], Dict[str, Any]]): Observation/state
                representation supplied by the underlying environment or wrapper. Accepted for
                interface compatibility; this implementation does not read it directly.

        Returns:
            ndarray: Policy action vector in the particle environment action-space
                representation.
        """
        raise NotImplementedError()


# interactive policy based on keyboard input
# hard-coded to deal only with movement, not communication
class InteractivePolicy(Policy):
    """Keyboard-driven movement policy bound to one agent's viewer window.

    Args:
        env (ParticleEnv): Underlying environment whose transition state, spaces, and
            rendering data are used by this wrapper or helper.
        agent_index (int): Index of the player whose action or observation is selected.
    """

    def __init__(self, env: ParticleEnv, agent_index: int) -> None:
        """Initialize the state and configuration for this object.

        Keyboard-driven movement policy bound to one agent's viewer window.

        Args:
            env (ParticleEnv): Underlying environment whose transition state, spaces, and
                rendering data are used by this wrapper or helper.
            agent_index (int): Index of the player whose action or observation is selected.

        Returns:
            None: Initializes the instance in place.
        """
        super(InteractivePolicy, self).__init__()
        self.env = env
        # hard-coded keyboard events
        self.move = [False for i in range(4)]
        self.comm = [False for i in range(env.world.dim_c)]
        # register keyboard events with this environment's window
        env.viewers[agent_index].window.on_key_press = self.key_press
        env.viewers[agent_index].window.on_key_release = self.key_release

    def action(self, obs: Union[ndarray, Sequence[ndarray], Dict[str, Any]]) -> ndarray:
        """Convert currently pressed movement keys into physical controls with zero communication.

        Args:
            obs (Union[ndarray, Sequence[ndarray], Dict[str, Any]]): Observation/state
                representation supplied by the underlying environment or wrapper. Accepted for
                interface compatibility; this implementation does not read it directly.

        Returns:
            ndarray: Policy action vector in the particle environment action-space
                representation.
        """
        # ignore observation and just act based on keyboard events
        if self.env.discrete_action_input:
            u = 0
            if self.move[0]:
                u = 1
            if self.move[1]:
                u = 2
            if self.move[2]:
                u = 4
            if self.move[3]:
                u = 3
        else:
            u = np.zeros(5)  # 5-d because of no-move action
            if self.move[0]:
                u[1] += 1.0
            if self.move[1]:
                u[2] += 1.0
            if self.move[3]:
                u[3] += 1.0
            if self.move[2]:
                u[4] += 1.0
            if True not in self.move:
                u[0] += 1.0
        return np.concatenate([u, np.zeros(self.env.world.dim_c)])

    # keyboard event callbacks
    def key_press(self, k: int, mod: int) -> None:
        """Record pressed movement keys and handle restart input.

        Args:
            k (int): Pyglet key symbol identifying the pressed or released movement key.
            mod (int): Keyboard modifier bitmask supplied by the window event handler. Accepted
                for interface compatibility; this implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        if k == key.LEFT:
            self.move[0] = True
        if k == key.RIGHT:
            self.move[1] = True
        if k == key.UP:
            self.move[2] = True
        if k == key.DOWN:
            self.move[3] = True

    def key_release(self, k: int, mod: int) -> None:
        """Clear a movement key when it is released.

        Args:
            k (int): Pyglet key symbol identifying the pressed or released movement key.
            mod (int): Keyboard modifier bitmask supplied by the window event handler. Accepted
                for interface compatibility; this implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        if k == key.LEFT:
            self.move[0] = False
        if k == key.RIGHT:
            self.move[1] = False
        if k == key.UP:
            self.move[2] = False
        if k == key.DOWN:
            self.move[3] = False
