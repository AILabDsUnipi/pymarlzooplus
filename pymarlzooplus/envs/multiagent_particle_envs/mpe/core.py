from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray


# physical/external base state of all entitles
class EntityState(object):
    """Physical position and velocity of an entity in the particle world."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Physical position and velocity of an entity in the particle world.

        Returns:
            None: Initializes the instance in place.
        """
        # physical position
        self.p_pos = None
        # physical velocity
        self.p_vel = None


# state of agents (including communication and internal/mental state)
class AgentState(EntityState):
    """Physical entity state extended with the agent's communication vector."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Physical entity state extended with the agent's communication vector.

        Returns:
            None: Initializes the instance in place.
        """
        super(AgentState, self).__init__()
        # communication utterance
        self.c = None


# action of the agent
class Action(object):
    """Physical-control and communication signals selected for one agent."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Physical-control and communication signals selected for one agent.

        Returns:
            None: Initializes the instance in place.
        """
        # physical action
        self.u = None
        # communication action
        self.c = None


# properties and state of physical world entity
class Entity(object):
    """Physical world object with collision geometry, mass, motion limits, and state."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Physical world object with collision geometry, mass, motion limits, and state.

        Returns:
            None: Initializes the instance in place.
        """
        # name
        self.name = ""
        # properties:
        self.size = 0.050
        # entity can move / be pushed
        self.movable = False
        # entity collides with others
        self.collide = True
        # material density (affects mass)
        self.density = 25.0
        # color
        self.color = None
        # max speed and accel
        self.max_speed = None
        self.accel = None
        # state
        self.state = EntityState()
        # mass
        self.initial_mass = 1.0

    @property
    def mass(self) -> float:
        """Return the entity's configured initial mass.

        Returns:
            float: the entity's configured initial mass.
        """
        return self.initial_mass


# properties of landmark entities
class Landmark(Entity):
    """World entity used as a target, obstacle, or other scenario-defined location."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        World entity used as a target, obstacle, or other scenario-defined location.

        Returns:
            None: Initializes the instance in place.
        """
        super(Landmark, self).__init__()


# properties of agent entities
class Agent(Entity):
    """Controllable particle with physical/communication actions and an optional scripted policy."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Controllable particle with physical/communication actions and an optional scripted
        policy.

        Returns:
            None: Initializes the instance in place.
        """
        super(Agent, self).__init__()
        # agents are movable by default
        self.movable = True
        # cannot send communication signals
        self.silent = False
        # cannot observe the world
        self.blind = False
        # physical motor noise amount
        self.u_noise = None
        # communication noise amount
        self.c_noise = None
        # control range
        self.u_range = 1.0
        # state
        self.state = AgentState()
        # action
        self.action = Action()
        # script behavior to execute
        self.action_callback = None


# multi-agent world
class World(object):
    """Shared particle simulator integrating forces and communication for all entities."""

    def __init__(self) -> None:
        """Initialize the state and configuration for this object.

        Shared particle simulator integrating forces and communication for all entities.

        Returns:
            None: Initializes the instance in place.
        """
        # list of agents and entities (can change at execution-time!)
        self.agents = []
        self.landmarks = []
        # communication channel dimensionality
        self.dim_c = 0
        # position dimensionality
        self.dim_p = 2
        # color dimensionality
        self.dim_color = 3
        # simulation timestep
        self.dt = 0.1
        # physical damping
        self.damping = 0.25
        # contact response parameters
        self.contact_force = 1e2
        self.contact_margin = 1e-3
        # Scenarios may override these explicit environment-behavior defaults.
        self.discrete_action = False
        self.collaborative = False

        self.np_random = np.random.RandomState()

    def seed(self, seed: Optional[int]) -> None:
        """Set the world's random-seed state using the supplied seed.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization and action noise;
                None leaves seed selection to the generator. Explicit reseeding restarts both.

        Returns:
            None: No value is returned.
        """
        self.np_random = np.random.RandomState(seed)

    # return all entities in the world
    @property
    def entities(self) -> List[Any]:
        """Return agents followed by landmarks in the ordering used by force arrays.

        Returns:
            List[Any]: agents followed by landmarks in the ordering used by force arrays.
        """
        return self.agents + self.landmarks

    # return all agents controllable by external policies
    @property
    def policy_agents(self) -> List[Any]:
        """Return agents whose actions are supplied externally rather than by a scripted callback.

        Returns:
            List[Any]: agents whose actions are supplied externally rather than by a scripted
                callback.
        """
        return [agent for agent in self.agents if agent.action_callback is None]

    # return all agents controlled by world scripts
    @property
    def scripted_agents(self) -> List[Any]:
        """Return agents whose actions are generated by their action_callback.

        Returns:
            List[Any]: agents whose actions are generated by their action_callback.
        """
        return [agent for agent in self.agents if agent.action_callback is not None]

    # update state of the world
    def step(self) -> None:
        """Advance one physics timestep after resolving scripted actions.

        Accumulate control and contact forces before integration, then update each agent's
        communication state.

        Returns:
            None: No value is returned.
        """
        # set actions for scripted agents
        for agent in self.scripted_agents:
            agent.action = agent.action_callback(agent, self)
        # gather forces applied to entities
        p_force = [None] * len(self.entities)
        # apply agent physical controls
        p_force = self.apply_action_force(p_force)
        # apply environment forces
        p_force = self.apply_environment_force(p_force)
        # integrate physical state
        # All interaction forces are gathered from the same pre-step state before
        # any position changes, preserving simultaneous physical interaction.
        self.integrate_state(p_force)
        # update agent state
        for agent in self.agents:
            self.update_agent_state(agent)

    # gather agent action forces
    def apply_action_force(self, p_force: List[Optional[ndarray]]) -> List[Optional[ndarray]]:
        """Write movable agents' controls and owned Gaussian noise into the entity-force list.

        Noise matches the control shape and has standard deviation ``agent.u_noise``.
        Draw from the world stream so other environments and global NumPy calls cannot
        change the trajectory. Immovable agents and disabled noise consume no draws.

        Args:
            p_force (List[Optional[ndarray]]): Per-entity force vectors accumulated before
                numerical integration; None means no applied force.

        Returns:
            List[Optional[ndarray]]: The supplied list, updated with force vectors for movable
                agents. Selected control arrays are not modified.
        """
        # set applied forces
        for i, agent in enumerate(self.agents):
            if agent.movable:
                noise = (
                    self.np_random.randn(*agent.action.u.shape) * agent.u_noise
                    if agent.u_noise
                    else 0.0
                )
                p_force[i] = agent.action.u + noise
        return p_force

    # gather physical forces acting on entities
    def apply_environment_force(
        self, p_force: List[Optional[ndarray]]
    ) -> List[Optional[ndarray]]:
        """Accumulate pairwise collision forces for all eligible entity pairs.

        Args:
            p_force (List[Optional[ndarray]]): Per-entity force vectors accumulated before
                numerical integration; None means no applied force.

        Returns:
            List[Optional[ndarray]]: Accumulate pairwise collision forces for all eligible
                entity pairs.
        """
        # simple (but inefficient) collision response
        for a, entity_a in enumerate(self.entities):
            for b, entity_b in enumerate(self.entities):
                if b <= a:
                    continue
                [f_a, f_b] = self.get_collision_force(entity_a, entity_b)
                if f_a is not None:
                    if p_force[a] is None:
                        p_force[a] = 0.0
                    p_force[a] = f_a + p_force[a]
                if f_b is not None:
                    if p_force[b] is None:
                        p_force[b] = 0.0
                    p_force[b] = f_b + p_force[b]
        return p_force

    # integrate physical state
    def integrate_state(self, p_force: List[Optional[ndarray]]) -> None:
        r"""Apply damping, force/mass acceleration, optional speed clipping, and position
        integration.

        .. math::

            v_{new}=(1-d)v+\Delta t F/m,\qquad x_{new}=x+\Delta t v_{new}

        d is damping, m is entity mass, and dt is the integration interval. The velocity is
        clipped to max_speed before advancing position when a speed limit is configured.

        Args:
            p_force (List[Optional[ndarray]]): Per-entity force vectors accumulated before
                numerical integration; None means no applied force.

        Returns:
            None: No value is returned.
        """
        for i, entity in enumerate(self.entities):
            if not entity.movable:
                continue
            entity.state.p_vel = entity.state.p_vel * (1 - self.damping)
            if p_force[i] is not None:
                entity.state.p_vel += (p_force[i] / entity.mass) * self.dt
            if entity.max_speed is not None:
                speed = np.sqrt(
                    np.square(entity.state.p_vel[0]) + np.square(entity.state.p_vel[1])
                )
                if speed > entity.max_speed:
                    entity.state.p_vel = (
                        entity.state.p_vel
                        / np.sqrt(
                            np.square(entity.state.p_vel[0]) + np.square(entity.state.p_vel[1])
                        )
                        * entity.max_speed
                    )
            entity.state.p_pos += entity.state.p_vel * self.dt

    def update_agent_state(self, agent: Agent) -> None:
        """Set silent agents' communications to zero or apply the signal with owned noise.

        Non-silent agents draw Gaussian noise from the world stream with the selected signal's
        shape and standard deviation ``agent.c_noise``. Silent agents and disabled noise
        consume no draws. The selected communication action is not modified.

        Args:
            agent (Agent): Particle agent whose position, velocity, action, and communication
                state are inspected or updated.

        Returns:
            None: No value is returned.
        """
        # set communication state (directly for now)
        if agent.silent:
            agent.state.c = np.zeros(self.dim_c)
        else:
            noise = (
                self.np_random.randn(*agent.action.c.shape) * agent.c_noise
                if agent.c_noise
                else 0.0
            )
            agent.state.c = agent.action.c + noise

    # get collision forces for any contact between two entities
    def get_collision_force(self, entity_a: Entity, entity_b: Entity) -> List[Optional[ndarray]]:
        r"""Return equal/opposite soft-contact forces for movable colliding entities.

        For distinct centers, the force acts along the line between them. At
        coincidence there is no preferred direction, so the contact force is zero.
        Actions and existing velocities can separate the two objects on this step.

        .. math::

            p=k\log(1+\exp((r_a+r_b-\|x_a-x_b\|)/k)),\quad F=c\,p\,\frac{x_a-x_b}{\|x_a-x_b\|}

        k is contact_margin and c is contact_force. Movable entities receive opposite
        forces. Fixed objects and contacts disabled by the collision flags receive None.

        Args:
            entity_a (Entity): Physical world entity participating in motion or collision
                calculations.
            entity_b (Entity): Physical world entity participating in motion or collision
                calculations.

        Returns:
            List[Optional[ndarray]]: Force vectors for entity_a and entity_b; None denotes an
                immovable or non-colliding entity.
        """
        if (not entity_a.collide) or (not entity_b.collide):
            return [None, None]  # not a collider
        if entity_a is entity_b:
            return [None, None]  # don't collide against itself
        # compute actual distance between entities
        delta_pos = entity_a.state.p_pos - entity_b.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        # minimum allowable distance
        dist_min = entity_a.size + entity_b.size
        # softmax penetration
        k = self.contact_margin
        # Soft contact makes the force grow smoothly as distance falls below the
        # sum of radii, rather than abruptly switching at the collision boundary.
        penetration = np.logaddexp(0, -(dist - dist_min) / k) * k
        # A random normal would consume a simulation draw and an arbitrary
        # axis would bias the motion. Preserve the full force at any positive distance.
        if dist == 0:
            force = np.zeros_like(delta_pos)
        else:
            force = self.contact_force * delta_pos / dist * penetration
        force_a = +force if entity_a.movable else None
        force_b = -force if entity_b.movable else None
        return [force_a, force_b]
