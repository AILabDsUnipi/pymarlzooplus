"""Policy hooks and keyboard controls for interactive particle-world demonstrations."""

import numpy as np
from pyglet.window import key


# individual agent policy
class Policy(object):
    """Interface for policies selecting actions from particle-world observations."""

    def __init__(self):
        """Initialize the state and configuration for this object.

        Interface for policies selecting actions from particle-world observations.
        """
        pass

    def action(self, obs):
        """Define an observation-to-action decision in a concrete policy."""
        raise NotImplementedError()


# interactive policy based on keyboard input
# hard-coded to deal only with movement, not communication
class InteractivePolicy(Policy):
    """Keyboard-driven movement policy bound to one agent's viewer window."""

    def __init__(self, env, agent_index):
        """Initialize the state and configuration for this object.

        Keyboard-driven movement policy bound to one agent's viewer window.
        """
        super(InteractivePolicy, self).__init__()
        self.env = env
        # hard-coded keyboard events
        self.move = [False for i in range(4)]
        self.comm = [False for i in range(env.world.dim_c)]
        # register keyboard events with this environment's window
        env.viewers[agent_index].window.on_key_press = self.key_press
        env.viewers[agent_index].window.on_key_release = self.key_release

    def action(self, obs):
        """Convert currently pressed movement keys into physical controls with zero communication."""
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
    def key_press(self, k, mod):
        """Record pressed movement keys and handle restart input."""
        if k == key.LEFT:
            self.move[0] = True
        if k == key.RIGHT:
            self.move[1] = True
        if k == key.UP:
            self.move[2] = True
        if k == key.DOWN:
            self.move[3] = True

    def key_release(self, k, mod):
        """Clear a movement key when it is released."""
        if k == key.LEFT:
            self.move[0] = False
        if k == key.RIGHT:
            self.move[1] = False
        if k == key.UP:
            self.move[2] = False
        if k == key.DOWN:
            self.move[3] = False
