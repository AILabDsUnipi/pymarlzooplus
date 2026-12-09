from __future__ import annotations

import itertools
import math
import os
from collections import defaultdict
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

import dill
import numpy as np

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.actions import Action
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
    Recipe,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import (
    OvercookedException,
)

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
        OvercookedGridworld,
        OvercookedState,
    )
    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.planning.planners import (
        MediumLevelActionManager,
    )


class Agent(object):
    """Base agent interface for choosing an Overcooked action and associated policy metadata."""

    agent_file_name = "agent.pickle"

    def __init__(self) -> None:
        """Initialize the agent through its reset hook.

        Returns:
            None: Initializes the instance in place.
        """
        self.reset()

    def action(self, state: OvercookedState) -> Tuple[Union[Tuple[int, int], str], Dict[str, Any]]:
        """Should return an action, and an action info dictionary.
        If collecting trajectories of the agent with OvercookedEnv, the action
        info data will be included in the trajectory data under `ep_infos`.

        This allows agents to optionally store useful information about them
        in the trajectory for further analysis.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            Tuple[Union[Tuple[int, int], str], Dict[str, Any]]: Selected movement/interaction
                action and policy metadata dictionary.
        """
        return NotImplementedError()

    def actions(
        self, states: Sequence[OvercookedState], agent_indices: Sequence[int]
    ) -> Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]:
        """A multi-state version of the action method. This enables for parallized
        implementations that can potentially give speedups in action prediction.

        Args:
            states (Sequence[OvercookedState]): list of OvercookedStates for which we want
                actions for Accepted for interface compatibility; this implementation does not
                read it directly.
            agent_indices (Sequence[int]): list to inform which agent we are requesting the
                action for in each state Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]: One action/metadata
                pair per input state, aligned with agent_indices.
        """
        return NotImplementedError()

    @staticmethod
    def a_probs_from_action(action: Union[Tuple[int, int], str]) -> ndarray:
        """Return the one-hot probability vector corresponding to a discrete action object.

        Args:
            action (Union[Tuple[int, int], str]): Movement vector or the interaction action in
                the Overcooked action vocabulary.

        Returns:
            ndarray: the one-hot probability vector corresponding to a discrete action object.
        """
        action_idx = Action.ACTION_TO_INDEX[action]
        return np.eye(Action.NUM_ACTIONS)[action_idx]

    @staticmethod
    def check_action_probs(action_probs: ndarray, tolerance: float = 1e-4) -> None:
        """Check that action probabilities sum to ≈ 1.0

        Args:
            action_probs (ndarray): Categorical probabilities in the environment action
                ordering; entries must sum to one.
            tolerance (float): Absolute numerical tolerance used when checking categorical
                probability sums. Defaults to ``0.0001``.

        Returns:
            None: No value is returned.
        """
        probs_sum = sum(action_probs)
        assert math.isclose(probs_sum, 1.0, rel_tol=tolerance), (
            "Action probabilities {} should sum up to approximately 1 but sum up to {}".format(
                list(action_probs), probs_sum
            )
        )

    def set_agent_index(self, agent_index: int) -> None:
        """Assign the player index used when interpreting joint states.

        Args:
            agent_index (int): Index of the player whose action or observation is selected.

        Returns:
            None: No value is returned.
        """
        self.agent_index = agent_index

    def set_mdp(self, mdp: OvercookedGridworld) -> None:
        """Attach the gridworld whose transitions and layout this agent uses.

        Args:
            mdp (OvercookedGridworld): Gridworld transition model defining terrain,
                interactions, and rewards.

        Returns:
            None: No value is returned.
        """
        self.mdp = mdp

    def reset(self) -> None:
        """One should always reset agents in between trajectory rollouts, as resetting
        usually clears history or other trajectory-specific attributes.

        Returns:
            None: No value is returned.
        """
        self.agent_index = None
        self.mdp = None

    def save(self, path: str) -> str:
        """Serialize the agent with dill inside the requested directory and return that directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            str: Filesystem location read from or written to by this operation; parent
                directories must satisfy the method's creation requirements.
        """
        if os.path.isfile(path):
            raise IOError("Must specify a path to directory! Got: {}".format(path))
        if not os.path.exists(path):
            os.makedirs(path)
        pickle_path = os.path.join(path, self.agent_file_name)
        with open(pickle_path, "wb") as f:
            dill.dump(self, f)
        return path

    @classmethod
    def load(cls, path: str) -> Agent:
        """Restore a serialized agent, initializing default recipe settings if reconstruction
        requires them.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            Agent: Deserialized policy instance with its saved configuration and state.
        """
        if os.path.isdir(path):
            path = os.path.join(path, cls.agent_file_name)
        try:
            with open(path, "rb") as f:
                obj = dill.load(f)
            return obj
        except OvercookedException:
            Recipe.configure({})
            with open(path, "rb") as f:
                obj = dill.load(f)
            return obj


class AgentGroup(object):
    """AgentGroup is a group of N agents used to sample
    joint actions in the context of an OvercookedEnv instance.

    Args:
        allow_duplicate_agents (bool): Whether the same policy object may control more than
            one player in the group. Defaults to ``False``.
        agents (Any): Additional positional arguments forwarded to the wrapped
            implementation.
    """

    def __init__(self, *agents: Any, allow_duplicate_agents: bool = False) -> None:
        """Store the agents, initialize their rollout state, and reject shared instances unless
        explicitly allowed.

        Args:
            allow_duplicate_agents (bool): Whether the same policy object may control more than
                one player in the group. Defaults to ``False``.
            agents (Any): Additional positional arguments forwarded to the wrapped
                implementation.

        Returns:
            None: Initializes the instance in place.
        """
        self.agents = agents
        self.n = len(self.agents)
        self.reset()

        if not all(a0 is not a1 for a0, a1 in itertools.combinations(agents, 2)):
            assert allow_duplicate_agents, (
                "All agents should be separate instances, unless allow_duplicate_agents is set to true"
            )

    def joint_action(self, state: OvercookedState) -> Tuple[Any, ...]:
        """Collect each agent's (action, info) result in player order.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            Tuple[Any, ...]: Collect each agent's (action, info) result in player order.
        """
        actions_and_probs_n = tuple(a.action(state) for a in self.agents)
        return actions_and_probs_n

    def set_mdp(self, mdp: OvercookedGridworld) -> None:
        """Attach the same gridworld to every agent in the group.

        Args:
            mdp (OvercookedGridworld): Gridworld transition model defining terrain,
                interactions, and rewards.

        Returns:
            None: No value is returned.
        """
        for a in self.agents:
            a.set_mdp(mdp)

    def reset(self) -> None:
        """When resetting an agent group, we know that the agent indices will remain the same,
        but we have no guarantee about the mdp, that must be set again separately.

        Returns:
            None: No value is returned.
        """
        for i, agent in enumerate(self.agents):
            agent.reset()
            agent.set_agent_index(i)


class AgentPair(AgentGroup):
    """AgentPair is the N=2 case of AgentGroup. Unlike AgentGroup,
    it supports having both agents being the same instance of Agent.

    NOTE: Allowing duplicate agents (using the same instance of an agent
    for both fields can lead to problems if the agents have state / history)

    Args:
        allow_duplicate_agents (bool): Whether the same policy object may control more than
            one player in the group. Defaults to ``False``.
        agents (Any): Additional positional arguments forwarded to the wrapped
            implementation.
    """

    def __init__(self, *agents: Any, allow_duplicate_agents: bool = False) -> None:
        """Construct a group containing exactly two agents.

        Args:
            allow_duplicate_agents (bool): Whether the same policy object may control more than
                one player in the group. Defaults to ``False``.
            agents (Any): Additional positional arguments forwarded to the wrapped
                implementation.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__(*agents, allow_duplicate_agents=allow_duplicate_agents)
        assert self.n == 2
        self.a0, self.a1 = self.agents

    def joint_action(self, state: OvercookedState) -> Tuple[Any, Any]:
        """Collect a two-player action, resetting player identity between calls when both players
        share an agent instance.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            Tuple[Any, Any]: Collect a two-player action, resetting player identity between
                calls when both players share an agent instance.
        """
        if self.a0 is self.a1:
            # When using the same instance of an agent for self-play,
            # reset agent index at each turn to prevent overwriting it
            # A shared self-play object has only one current player index. Restore it
            # before each decision so both actions use the correct player perspective.
            self.a0.set_agent_index(0)
            action_and_infos_0 = self.a0.action(state)
            self.a1.set_agent_index(1)
            action_and_infos_1 = self.a1.action(state)
            joint_action_and_infos = (action_and_infos_0, action_and_infos_1)
            return joint_action_and_infos
        else:
            return super().joint_action(state)


class NNPolicy(object):
    """This is a common format for NN-based policies. Once one has wrangled the intended trained neural net
    to this format, one can then easily create an Agent with the AgentFromPolicy class.
    """

    def __init__(self) -> None:
        """Provide the stateless initialization hook for concrete neural-policy implementations.

        Returns:
            None: Initializes the instance in place.
        """
        pass

    def multi_state_policy(
        self, states: Sequence[OvercookedState], agent_indices: Sequence[int]
    ) -> ndarray:
        """A function that takes in multiple OvercookedState instances and their respective agent indices and returns action probabilities.

        Args:
            states (Sequence[OvercookedState]): Batch of encoded observations or cooking states
                in the same order as the requested player indices. Accepted for interface
                compatibility; this implementation does not read it directly.
            agent_indices (Sequence[int]): Player indices paired with the input states in the
                same order. Accepted for interface compatibility; this implementation does not
                read it directly.

        Returns:
            ndarray: Categorical action probabilities for each input state or observation;
                abstract implementations raise NotImplementedError.
        """
        raise NotImplementedError()

    def multi_obs_policy(self, states: Sequence[ndarray]) -> ndarray:
        """A function that takes in multiple preprocessed OvercookedState instatences and returns action probabilities.

        Args:
            states (Sequence[ndarray]): Batch of encoded observations or cooking states in the
                same order as the requested player indices. Accepted for interface
                compatibility; this implementation does not read it directly.

        Returns:
            ndarray: Categorical action probabilities for each input state or observation;
                abstract implementations raise NotImplementedError.
        """
        raise NotImplementedError()


class AgentFromPolicy(Agent):
    """This is a useful Agent class backbone from which to subclass from NN-based agents.

    Args:
        policy (Callable[..., Any]): Policy callback mapping encoded observations to actions
            and associated policy metadata.
    """

    def __init__(self, policy: Callable[..., Any]) -> None:
        """Takes as input an NN Policy instance

        Args:
            policy (Callable[..., Any]): Policy callback mapping encoded observations to actions
                and associated policy metadata.

        Returns:
            None: Initializes the instance in place.
        """
        self.policy = policy
        self.reset()

    def action(self, state: OvercookedState) -> Tuple[Union[Tuple[int, int], str], Dict[str, Any]]:
        """Evaluate one state through the batched policy adapter and return its sampled action and
        metadata.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            Tuple[Union[Tuple[int, int], str], Dict[str, Any]]: Selected movement/interaction
                action and policy metadata dictionary.
        """
        return self.actions([state], [self.agent_index])[0]

    def actions(
        self, states: Sequence[OvercookedState], agent_indices: Sequence[int]
    ) -> Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]:
        """Sample actions from the policy's per-state distributions and retain those distributions
        in action metadata.

        Args:
            states (Sequence[OvercookedState]): Batch of encoded observations or cooking states
                in the same order as the requested player indices.
            agent_indices (Sequence[int]): Player indices paired with the input states in the
                same order.

        Returns:
            Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]: One action/metadata
                pair per input state, aligned with agent_indices.
        """
        action_probs_n = self.policy.multi_state_policy(states, agent_indices)
        actions_and_infos_n = []
        for action_probs in action_probs_n:
            action = Action.sample(action_probs)
            actions_and_infos_n.append((action, {"action_probs": action_probs}))
        return actions_and_infos_n

    def set_mdp(self, mdp: OvercookedGridworld) -> None:
        """Attach the gridworld to both the agent adapter and its underlying policy.

        Args:
            mdp (OvercookedGridworld): Gridworld transition model defining terrain,
                interactions, and rewards.

        Returns:
            None: No value is returned.
        """
        super().set_mdp(mdp)
        self.policy.mdp = mdp

    def reset(self) -> None:
        """Reset adapter bookkeeping and clear the policy's attached MDP.

        Returns:
            None: No value is returned.
        """
        super(AgentFromPolicy, self).reset()
        self.policy.mdp = None


class RandomAgent(Agent):
    """An agent that randomly picks motion actions.
    NOTE: Does not perform interact actions, unless specified

    Args:
        sim_threads (Optional[int]): Number of parallel simulation observations handled by
            direct action selection. Defaults to ``None``.
        all_actions (bool): Whether random policies sample the full action vocabulary,
            including interaction. Defaults to ``False``.
        custom_wait_prob (Optional[float]): Probability assigned to the STAY action when
            sampling a random policy. Defaults to ``None``.
    """

    def __init__(
        self,
        sim_threads: Optional[int] = None,
        all_actions: bool = False,
        custom_wait_prob: Optional[float] = None,
    ) -> None:
        """Configure available action types, vectorized rollout count, and an optional explicit
        wait probability.

        Args:
            sim_threads (Optional[int]): Number of parallel simulation observations handled by
                direct action selection. Defaults to ``None``.
            all_actions (bool): Whether random policies sample the full action vocabulary,
                including interaction. Defaults to ``False``.
            custom_wait_prob (Optional[float]): Probability assigned to the STAY action when
                sampling a random policy. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.
        """
        self.sim_threads = sim_threads
        self.all_actions = all_actions
        self.custom_wait_prob = custom_wait_prob

    def action(self, state: OvercookedState) -> Tuple[Union[Tuple[int, int], str], Dict[str, Any]]:
        """Sample a random permitted action and return its probability vector.

        An explicit wait probability first gates STAY; otherwise STAY is removed before sampling
        the remaining actions.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            Tuple[Union[Tuple[int, int], str], Dict[str, Any]]: Selected movement/interaction
                action and policy metadata dictionary.
        """
        action_probs = np.zeros(Action.NUM_ACTIONS)
        legal_actions = list(Action.MOTION_ACTIONS)
        if self.all_actions:
            legal_actions = Action.ALL_ACTIONS
        legal_actions_indices = np.array(
            [Action.ACTION_TO_INDEX[motion_a] for motion_a in legal_actions]
        )
        action_probs[legal_actions_indices] = 1 / len(legal_actions_indices)

        if self.custom_wait_prob is not None:
            stay = Action.STAY
            if np.random.random() < self.custom_wait_prob:
                return stay, {"action_probs": Agent.a_probs_from_action(stay)}
            else:
                action_probs = Action.remove_indices_and_renormalize(
                    action_probs, [Action.ACTION_TO_INDEX[stay]]
                )

        return Action.sample(action_probs), {"action_probs": action_probs}

    def actions(
        self, states: Sequence[OvercookedState], agent_indices: Sequence[int]
    ) -> Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]:
        """Apply the random policy independently to each supplied state.

        Args:
            states (Sequence[OvercookedState]): Batch of encoded observations or cooking states
                in the same order as the requested player indices.
            agent_indices (Sequence[int]): Player indices paired with the input states in the
                same order. Accepted for interface compatibility; this implementation does not
                read it directly.

        Returns:
            Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]: One action/metadata
                pair per input state, aligned with agent_indices.
        """
        return [self.action(state) for state in states]

    def direct_action(self, obs: ndarray) -> List[ndarray]:
        """Sample one integer action in the existing four-action range for each simulation thread.

        Args:
            obs (ndarray): Encoded observations from the parallel simulation threads. Accepted
                for interface compatibility; this implementation does not read it directly.

        Returns:
            List[ndarray]: Sample one integer action in the existing four-action range for each
                simulation thread.
        """
        return [np.random.randint(4) for _ in range(self.sim_threads)]


class StayAgent(Agent):
    """Baseline agent that always selects the no-op STAY action.

    Args:
        sim_threads (Optional[int]): Number of parallel simulation observations handled by
            direct action selection. Defaults to ``None``.
    """

    def __init__(self, sim_threads: Optional[int] = None) -> None:
        """Store the number of threads used by the direct-action interface.

        Args:
            sim_threads (Optional[int]): Number of parallel simulation observations handled by
                direct action selection. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.
        """
        self.sim_threads = sim_threads

    def action(self, state: OvercookedState) -> Tuple[Union[Tuple[int, int], str], Dict[str, Any]]:
        """Return STAY with an empty information dictionary.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            Tuple[Union[Tuple[int, int], str], Dict[str, Any]]: Selected movement/interaction
                action and policy metadata dictionary.
        """
        a = Action.STAY
        return a, {}

    def direct_action(self, obs: ndarray) -> Optional[Union[List[Any], int]]:
        """Return the STAY action index once per simulation thread.

        Args:
            obs (ndarray): Encoded observations from the parallel simulation threads. Accepted
                for interface compatibility; this implementation does not read it directly.

        Returns:
            Optional[Union[List[Any], int]]: the STAY action index once per simulation thread.
        """
        return [Action.ACTION_TO_INDEX[Action.STAY]] * self.sim_threads


class FixedPlanAgent(Agent):
    """An Agent with a fixed plan. Returns Stay actions once pre-defined plan has terminated.
    # NOTE: Assumes that calls to action are sequential (agent has history)

    Args:
        plan (Sequence[Union[Tuple[int, int], str]]): Allowed actions or fixed action
            sequence in the Overcooked action vocabulary.
    """

    def __init__(self, plan: Sequence[Union[Tuple[int, int], str]]) -> None:
        """Store the prescribed action sequence and initialize its current index.

        Args:
            plan (Sequence[Union[Tuple[int, int], str]]): Allowed actions or fixed action
                sequence in the Overcooked action vocabulary.

        Returns:
            None: Initializes the instance in place.
        """
        self.plan = plan
        self.i = 0

    def action(self, state: OvercookedState) -> Tuple[Union[Tuple[int, int], str], Dict[str, Any]]:
        """Return the next planned action, falling back to STAY after the sequence ends.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            Tuple[Union[Tuple[int, int], str], Dict[str, Any]]: Selected movement/interaction
                action and policy metadata dictionary.
        """
        if self.i >= len(self.plan):
            return Action.STAY, {}
        curr_action = self.plan[self.i]
        self.i += 1
        return curr_action, {}

    def reset(self) -> None:
        """Reset inherited agent state and restart the plan at its first action.

        Returns:
            None: No value is returned.
        """
        super().reset()
        self.i = 0


class GreedyHumanModel(Agent):
    """Agent that at each step selects a medium level action corresponding
    to the most intuitively high-priority thing to do

    NOTE: MIGHT NOT WORK IN ALL ENVIRONMENTS, for example forced_coordination.layout,
    in which an individual agent cannot complete the task on their own.
    Will work only in environments where the only order is 3 onion soup.

    Args:
        mlam (MediumLevelActionManager): Precomputed manager mapping cooking tasks to
            feasible motion goals.
        hl_boltzmann_rational (bool): Whether to sample high-level goals or low-level moves
            from Boltzmann cost probabilities. Defaults to ``False``.
        ll_boltzmann_rational (bool): Whether to sample high-level goals or low-level moves
            from Boltzmann cost probabilities. Defaults to ``False``.
        hl_temp (float): Temperature controlling randomness in the corresponding Boltzmann
            cost distribution. Defaults to ``1``.
        ll_temp (float): Temperature controlling randomness in the corresponding Boltzmann
            cost distribution. Defaults to ``1``.
        auto_unstuck (bool): Whether the human-model policy attempts an alternative move
            after repeated blocking. Defaults to ``True``.
    """

    def __init__(
        self,
        mlam: MediumLevelActionManager,
        hl_boltzmann_rational: bool = False,
        ll_boltzmann_rational: bool = False,
        hl_temp: float = 1,
        ll_temp: float = 1,
        auto_unstuck: bool = True,
    ) -> None:
        """Attach the medium-level planner and configure goal/motion sampling temperatures and
        unsticking behavior.

        Args:
            mlam (MediumLevelActionManager): Precomputed manager mapping cooking tasks to
                feasible motion goals.
            hl_boltzmann_rational (bool): Whether to sample high-level goals or low-level moves
                from Boltzmann cost probabilities. Defaults to ``False``.
            ll_boltzmann_rational (bool): Whether to sample high-level goals or low-level moves
                from Boltzmann cost probabilities. Defaults to ``False``.
            hl_temp (float): Temperature controlling randomness in the corresponding Boltzmann
                cost distribution. Defaults to ``1``.
            ll_temp (float): Temperature controlling randomness in the corresponding Boltzmann
                cost distribution. Defaults to ``1``.
            auto_unstuck (bool): Whether the human-model policy attempts an alternative move
                after repeated blocking. Defaults to ``True``.

        Returns:
            None: Initializes the instance in place.
        """
        self.mlam = mlam
        self.mdp = self.mlam.mdp

        # Bool for perfect rationality vs Boltzmann rationality for high level and low level action selection
        self.hl_boltzmann_rational = (
            hl_boltzmann_rational  # For choices among high level goals of same type
        )
        self.ll_boltzmann_rational = ll_boltzmann_rational  # For choices about low level motion

        # Coefficient for Boltzmann rationality for high level action selection
        self.hl_temperature = hl_temp
        self.ll_temperature = ll_temp

        # Whether to automatically take an action to get the agent unstuck if it's in the same
        # state as the previous turn. If false, the agent is history-less, while if true it has history.
        self.auto_unstuck = auto_unstuck
        self.reset()

    def reset(self) -> None:
        """Reset agent bookkeeping and forget the previous state used to detect being stuck.

        Returns:
            None: No value is returned.
        """
        super().reset()
        self.prev_state = None

    def actions(
        self, states: Sequence[OvercookedState], agent_indices: Sequence[int]
    ) -> Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]:
        """Evaluate independent states, resetting history and player identity for each requested
        decision.

        Args:
            states (Sequence[OvercookedState]): Batch of encoded observations or cooking states
                in the same order as the requested player indices.
            agent_indices (Sequence[int]): Player indices paired with the input states in the
                same order.

        Returns:
            Sequence[Tuple[Union[Tuple[int, int], str], Dict[str, Any]]]: One action/metadata
                pair per input state, aligned with agent_indices.
        """
        actions_and_infos_n = []
        for state, agent_idx in zip(states, agent_indices):
            self.set_agent_index(agent_idx)
            self.reset()
            actions_and_infos_n.append(self.action(state))
        return actions_and_infos_n

    def action(self, state: OvercookedState) -> Tuple[Union[Tuple[int, int], str], Dict[str, Any]]:
        """Choose a medium-level task goal and its next motion action, then optionally resolve
        repeated-state deadlocks.

        Return the action and its probability vector; previous-state history is retained for
        sequential rollout calls.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            Tuple[Union[Tuple[int, int], str], Dict[str, Any]]: Selected movement/interaction
                action and policy metadata dictionary.
        """
        possible_motion_goals = self.ml_action(state)

        # Once we have identified the motion goals for the medium
        # level action we want to perform, select the one with lowest cost
        start_pos_and_or = state.players_pos_and_or[self.agent_index]

        chosen_goal, chosen_action, action_probs = self.choose_motion_goal(
            start_pos_and_or, possible_motion_goals
        )

        if self.ll_boltzmann_rational and chosen_goal[0] == start_pos_and_or[0]:
            chosen_action, action_probs = self.boltzmann_rational_ll_action(
                start_pos_and_or, chosen_goal
            )

        if self.auto_unstuck:
            # HACK: if two agents get stuck, select an action at random that would
            # change the player positions if the other player were not to move
            if (
                self.prev_state is not None
                and state.players_pos_and_or == self.prev_state.players_pos_and_or
            ):
                if self.agent_index == 0:
                    joint_actions = list(itertools.product(Action.ALL_ACTIONS, [Action.STAY]))
                elif self.agent_index == 1:
                    joint_actions = list(itertools.product([Action.STAY], Action.ALL_ACTIONS))
                else:
                    raise ValueError("Player index not recognized")

                unblocking_joint_actions = []
                for j_a in joint_actions:
                    new_state, _ = self.mlam.mdp.get_state_transition(state, j_a)
                    if new_state.player_positions != self.prev_state.player_positions:
                        unblocking_joint_actions.append(j_a)
                # Getting stuck became a possiblity simply because the nature of a layout (having a dip in the middle)
                if len(unblocking_joint_actions) == 0:
                    unblocking_joint_actions.append([Action.STAY, Action.STAY])
                chosen_action = unblocking_joint_actions[
                    np.random.choice(len(unblocking_joint_actions))
                ][self.agent_index]
                action_probs = self.a_probs_from_action(chosen_action)

            # NOTE: Assumes that calls to the action method are sequential
            self.prev_state = state
        return chosen_action, {"action_probs": action_probs}

    def choose_motion_goal(
        self,
        start_pos_and_or: Tuple[Tuple[int, int], Tuple[int, int]],
        motion_goals: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
    ) -> Tuple[Tuple[Tuple[int, int], Tuple[int, int]], None, ndarray]:
        """For each motion goal, consider the optimal motion plan that reaches the desired location.
        Based on the plan's cost, the method chooses a motion goal (either boltzmann rationally
        or rationally), and returns the plan and the corresponding first action on that plan.

        Args:
            start_pos_and_or (Tuple[Tuple[int, int], Tuple[int, int]]): Motion state consisting
                of a grid position and a cardinal orientation vector.
            motion_goals (Sequence[Tuple[Tuple[int, int], Tuple[int, int]]]): Candidate
                interaction goals, each represented by a floor position and facing direction.

        Returns:
            Tuple[Tuple[Tuple[int, int], Tuple[int, int]], None, ndarray]: Tuple containing
                ``chosen_goal``, ``chosen_goal_action``, ``action_probs`` in that order.
        """
        if self.hl_boltzmann_rational:
            possible_plans = [
                self.mlam.motion_planner.get_plan(start_pos_and_or, goal) for goal in motion_goals
            ]
            plan_costs = [plan[2] for plan in possible_plans]
            goal_idx, action_probs = self.get_boltzmann_rational_action_idx(
                plan_costs, self.hl_temperature
            )
            chosen_goal = motion_goals[goal_idx]
            chosen_goal_action = possible_plans[goal_idx][0][0]
        else:
            (
                chosen_goal,
                chosen_goal_action,
            ) = self.get_lowest_cost_action_and_goal(start_pos_and_or, motion_goals)
            action_probs = self.a_probs_from_action(chosen_goal_action)
        return chosen_goal, chosen_goal_action, action_probs

    @staticmethod
    def get_boltzmann_rational_action_idx(
        costs: ndarray, temperature: float
    ) -> Tuple[ndarray, ndarray]:
        """Chooses index based on softmax probabilities obtained from cost array

        Args:
            costs (ndarray): Candidate plan costs or negated costs used to rank and sample
                motion goals.
            temperature (float): Positive softmax temperature; lower values produce sharper
                categorical samples.

        Returns:
            Tuple[ndarray, ndarray]: Tuple containing ``action_idx``, ``softmax_probs`` in that
                order.
        """
        costs = np.array(costs)
        softmax_probs = np.exp(-costs * temperature) / np.sum(np.exp(-costs * temperature))
        action_idx = np.random.choice(len(costs), p=softmax_probs)
        return action_idx, softmax_probs

    def get_lowest_cost_action_and_goal(
        self,
        start_pos_and_or: Tuple[Tuple[int, int], Tuple[int, int]],
        motion_goals: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
    ) -> Tuple[Tuple[Tuple[int, int], Tuple[int, int]], None]:
        """Chooses motion goal that has the lowest cost action plan.
        Returns the motion goal itself and the first action on the plan.

        Args:
            start_pos_and_or (Tuple[Tuple[int, int], Tuple[int, int]]): Motion state consisting
                of a grid position and a cardinal orientation vector.
            motion_goals (Sequence[Tuple[Tuple[int, int], Tuple[int, int]]]): Candidate
                interaction goals, each represented by a floor position and facing direction.

        Returns:
            Tuple[Tuple[Tuple[int, int], Tuple[int, int]], None]: Tuple containing
                ``best_goal``, ``best_action`` in that order.
        """
        min_cost = np.inf
        best_action, best_goal = None, None
        for goal in motion_goals:
            action_plan, _, plan_cost = self.mlam.motion_planner.get_plan(start_pos_and_or, goal)
            if plan_cost < min_cost:
                best_action = action_plan[0]
                min_cost = plan_cost
                best_goal = goal
        return best_goal, best_action

    def boltzmann_rational_ll_action(
        self,
        start_pos_and_or: Tuple[Tuple[int, int], Tuple[int, int]],
        goal: Tuple[Tuple[int, int], Tuple[int, int]],
        inverted_costs: bool = False,
    ) -> Tuple[Any, ndarray]:
        """Computes the plan cost to reach the goal after taking each possible low level action.
        Selects a low level action boltzmann rationally based on the one-step-ahead plan costs.

        If `inverted_costs` is True, it will make a boltzmann "irrational" choice, exponentially
        favouring high cost plans rather than low-cost ones.

        Args:
            start_pos_and_or (Tuple[Tuple[int, int], Tuple[int, int]]): Motion state consisting
                of a grid position and a cardinal orientation vector.
            goal (Tuple[Tuple[int, int], Tuple[int, int]]): Target floor position and
                orientation required before the interaction action.
            inverted_costs (bool): Whether to negate motion costs before forming the Boltzmann
                action probabilities. Defaults to ``False``.

        Returns:
            Tuple[Any, ndarray]: Tuple containing ``Action.ALL_ACTIONS[action_idx]``,
                ``action_probs`` in that order.
        """
        future_costs = []
        for action in Action.ALL_ACTIONS:
            pos, orient = start_pos_and_or
            new_pos_and_or = self.mdp._move_if_direction(pos, orient, action)
            _, _, plan_cost = self.mlam.motion_planner.get_plan(new_pos_and_or, goal)
            sign = (-1) ** int(inverted_costs)
            future_costs.append(sign * plan_cost)

        action_idx, action_probs = self.get_boltzmann_rational_action_idx(
            future_costs, self.ll_temperature
        )
        return Action.ALL_ACTIONS[action_idx], action_probs

    def ml_action(self, state: OvercookedState) -> List[Any]:
        """Selects a medium level action for the current state.
        Motion goals can be thought of instructions of the form:
            [do X] at location [Y]

        In this method, X (e.g. deliver the soup, pick up an onion, etc) is chosen based on
        a simple set of greedy heuristics based on the current state.

        Effectively, will return a list of all possible locations Y in which the selected
        medium level action X can be performed.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            List[Any]: Candidate interaction goals, each represented by a floor position and
                facing direction.
        """
        player = state.players[self.agent_index]
        other_player = state.players[1 - self.agent_index]
        am = self.mlam

        counter_objects = self.mlam.mdp.get_counter_objects_dict(
            state, list(self.mlam.mdp.terrain_pos_dict["X"])
        )
        pot_states_dict = self.mlam.mdp.get_pot_states(state)

        if not player.has_object():
            ready_soups = pot_states_dict["ready"]
            cooking_soups = pot_states_dict["cooking"]

            soup_nearly_ready = len(ready_soups) > 0 or len(cooking_soups) > 0
            other_has_dish = other_player.has_object() and other_player.get_object().name == "dish"

            if soup_nearly_ready and not other_has_dish:
                motion_goals = am.pickup_dish_actions(counter_objects)
            else:
                assert len(state.all_orders) == 1 and list(state.all_orders[0].ingredients) == [
                    "onion",
                    "onion",
                    "onion",
                ], (
                    "The current mid level action manager only support 3-onion-soup order, but got orders"
                    + str(state.all_orders)
                )
                next_order = list(state.all_orders)[0]
                soups_ready_to_cook_key = "{}_items".format(len(next_order.ingredients))
                soups_ready_to_cook = pot_states_dict[soups_ready_to_cook_key]
                if soups_ready_to_cook:
                    only_pot_states_ready_to_cook = defaultdict(list)
                    only_pot_states_ready_to_cook[soups_ready_to_cook_key] = soups_ready_to_cook
                    # we want to cook only the soups that have the same len as order
                    motion_goals = am.start_cooking_actions(only_pot_states_ready_to_cook)
                else:
                    motion_goals = am.pickup_onion_actions(counter_objects)

        else:
            player_obj = player.get_object()

            if player_obj.name == "onion":
                motion_goals = am.put_onion_in_pot_actions(pot_states_dict)

            elif player_obj.name == "tomato":
                motion_goals = am.put_tomato_in_pot_actions(pot_states_dict)

            elif player_obj.name == "dish":
                motion_goals = am.pickup_soup_with_dish_actions(
                    pot_states_dict, only_nearly_ready=True
                )

            elif player_obj.name == "soup":
                motion_goals = am.deliver_soup_actions()

            else:
                raise ValueError()

        motion_goals = [
            mg
            for mg in motion_goals
            if self.mlam.motion_planner.is_valid_motion_start_goal_pair(player.pos_and_or, mg)
        ]

        if len(motion_goals) == 0:
            motion_goals = am.go_to_closest_feature_actions(player)
            motion_goals = [
                mg
                for mg in motion_goals
                if self.mlam.motion_planner.is_valid_motion_start_goal_pair(player.pos_and_or, mg)
            ]
            assert len(motion_goals) != 0

        return motion_goals


class SampleAgent(Agent):
    """Agent that samples action using the average action_probs across multiple agents

    Args:
        agents (Sequence[Agent]): Policy objects in player order, combined or sampled by the
            group.
    """

    def __init__(self, agents: Sequence[Agent]) -> None:
        """Store the component agents whose action probabilities form the mixture.

        Args:
            agents (Sequence[Agent]): Policy objects in player order, combined or sampled by the
                group.

        Returns:
            None: Initializes the instance in place.
        """
        self.agents = agents

    def action(self, state: OvercookedState) -> Tuple[Union[Tuple[int, int], str], Dict[str, Any]]:
        """Average component-agent probability vectors and sample an action from the resulting
        mixture.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            Tuple[Union[Tuple[int, int], str], Dict[str, Any]]: Selected movement/interaction
                action and policy metadata dictionary.
        """
        action_probs = np.zeros(Action.NUM_ACTIONS)
        for agent in self.agents:
            action_probs += agent.action(state)[1]["action_probs"]
        action_probs = action_probs / len(self.agents)
        return Action.sample(action_probs), {"action_probs": action_probs}
