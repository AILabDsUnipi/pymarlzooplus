from __future__ import annotations

import copy
import time
from functools import cached_property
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
import tqdm

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.actions import Action
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
    EVENT_TYPES,
    OvercookedGridworld,
    OvercookedState,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_trajectory import (
    DEFAULT_TRAJ_KEYS,
    EPISODE_TRAJ_KEYS as EPISODE_TRAJ_KEYS,
    TIMESTEP_TRAJ_KEYS as TIMESTEP_TRAJ_KEYS,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.planning.planners import (
    NO_COUNTERS_PARAMS,
    MediumLevelActionManager,
    MotionPlanner,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import (
    append_dictionaries,
    mean_and_std_err,
)

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import AgentPair
    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_pettingzoo import (
        OvercookedEnvPettingZoo as OvercookedEnvPettingZoo,
    )
    from ..visualization.state_visualizer import StateVisualizer


DEFAULT_ENV_PARAMS = {"horizon": 400}

MAX_HORIZON = 1e10


class OvercookedEnv(object):
    """An environment wrapper for the OvercookedGridworld Markov Decision Process.

    The environment keeps track of the current state of the agent, updates
    it as the agent takes actions, and provides rewards to the agent.

    E.g., of how to instantiate OvercookedEnv:
    > mdp = OvercookedGridworld(...)
    > env = OvercookedEnv.from_mdp(mdp, horizon=400)

    Args:
        mdp_generator_fn (Callable[..., Any]): Callback implementing the named
            state-generation, search, metadata, or feature operation.
        start_state_fn (Optional[Callable[..., Any]]): Callback implementing the named
            state-generation, search, metadata, or feature operation. Defaults to ``None``.
        horizon (int): Maximum number of environment transitions before the episode is
            truncated. Defaults to ``MAX_HORIZON``.
        mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
            valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
        info_level (int): Verbosity level controlling rollout diagnostics and metadata
            collection. Defaults to ``0``.
        num_mdp (int): Number of gridworld instances to generate for the evaluation set.
            Defaults to ``1``.
        initial_info (Dict[str, Any]): Named environment diagnostics or action metadata
            carried alongside the transition. Defaults to ``{}``.
    """

    #########################
    # INSTANTIATION METHODS #
    #########################

    def __init__(
        self,
        mdp_generator_fn: Callable[..., Any],
        start_state_fn: Optional[Callable[..., Any]] = None,
        horizon: int = MAX_HORIZON,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        info_level: int = 0,
        num_mdp: int = 1,
        initial_info: Dict[str, Any] = {},
    ) -> None:
        """mdp_generator_fn (callable):    A no-argument function that returns a OvercookedGridworld instance
        start_state_fn (callable):      Function that returns start state for the MDP, called at each environment reset
        horizon (int):                  Number of steps before the environment returns done=True
        mlam_params (dict):             params for MediumLevelActionManager
        info_level (int):               Change amount of logging
        num_mdp (int):                  the number of mdp if we are using a list of mdps
        initial_info (dict):            the initial outside information feed into the generator function

        TODO: Potentially make changes based on this discussion
        https://github.com/HumanCompatibleAI/overcooked_ai/pull/22#discussion_r416786847

        Args:
            mdp_generator_fn (Callable[..., Any]): Callback implementing the named
                state-generation, search, metadata, or feature operation.
            start_state_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            horizon (int): Maximum number of environment transitions before the episode is
                truncated. Defaults to ``MAX_HORIZON``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            info_level (int): Verbosity level controlling rollout diagnostics and metadata
                collection. Defaults to ``0``.
            num_mdp (int): Number of gridworld instances to generate for the evaluation set.
                Defaults to ``1``.
            initial_info (Dict[str, Any]): Named environment diagnostics or action metadata
                carried alongside the transition. Defaults to ``{}``.

        Returns:
            None: Initializes the instance in place.
        """
        assert callable(mdp_generator_fn), (
            "OvercookedEnv takes in a OvercookedGridworld generator function. "
            "If trying to instantiate directly from a OvercookedGridworld "
            "instance, use the OvercookedEnv.from_mdp method"
        )
        self.num_mdp = num_mdp
        self.variable_mdp = num_mdp > 1
        self.mdp_generator_fn = mdp_generator_fn
        self.horizon = horizon
        self._mlam: Optional[MediumLevelActionManager] = None
        self._mp: Optional[MotionPlanner] = None
        self.mlam_params = mlam_params
        self.start_state_fn = start_state_fn
        self.info_level = info_level
        self.reset(outside_info=initial_info)
        if self.horizon >= MAX_HORIZON and self.info_level > 0:
            print(
                "Environment has (near-)infinite horizon and no terminal states. \
                Reduce info level of OvercookedEnv to not see this message."
            )

    @property
    def mlam(self) -> MediumLevelActionManager:
        """Lazily load or compute the medium-level action manager for this MDP.

        Returns:
            MediumLevelActionManager: Lazily loaded or constructed medium-level action manager
                for this gridworld.
        """
        if self._mlam is None:
            self._mlam = MediumLevelActionManager.from_pickle_or_compute(
                self.mdp, self.mlam_params, force_compute=False
            )
        return self._mlam

    @property
    def mp(self) -> MotionPlanner:
        """Resolve single-player distances for the active grid on first use.

        Returns:
            The action manager's existing planner, or the same single-player
            planner built in memory without a joint graph or package writes.
        """
        if self._mp is None:
            if self._mlam is not None:
                self._mp = self._mlam.motion_planner
            else:
                # This is the same constructor used inside JointMotionPlanner.
                # Each worker owns a small distance table. No workers compete
                # to write a shared pickle for a previously unseen layout.
                self._mp = MotionPlanner(self.mdp, self.mlam_params["counter_goals"])
        return self._mp

    @staticmethod
    def from_mdp(
        mdp: OvercookedGridworld,
        start_state_fn: Optional[Callable[..., Any]] = None,
        horizon: int = MAX_HORIZON,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        info_level: int = 1,
        num_mdp: Optional[int] = None,
    ) -> OvercookedEnv:
        """Create an OvercookedEnv directly from an OvercookedGridworld mdp
        rather than a mdp generating function.

        Args:
            mdp (OvercookedGridworld): Gridworld transition model defining terrain,
                interactions, and rewards.
            start_state_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            horizon (int): Maximum number of environment transitions before the episode is
                truncated. Defaults to ``MAX_HORIZON``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            info_level (int): Verbosity level controlling rollout diagnostics and metadata
                collection. Defaults to ``1``.
            num_mdp (Optional[int]): Number of gridworld instances to generate for the
                evaluation set. Defaults to ``None``.

        Returns:
            OvercookedEnv: Create an OvercookedEnv directly from an OvercookedGridworld mdp
                rather than a mdp generating function.
        """
        assert isinstance(mdp, OvercookedGridworld)
        if num_mdp is not None:
            assert num_mdp == 1
        mdp_generator_fn = lambda _ignored: mdp
        return OvercookedEnv(
            mdp_generator_fn=mdp_generator_fn,
            start_state_fn=start_state_fn,
            horizon=horizon,
            mlam_params=mlam_params,
            info_level=info_level,
            num_mdp=1,
        )

    #####################
    # BASIC CLASS UTILS #
    #####################

    @property
    def env_params(self) -> Dict[str, Any]:
        """Env params should be thought of as all the params of an env WITHOUT the mdp.
        Alone, env_params is not sufficient to recreate a copy of the Env instance, but it is
        together with mdp_params (which is sufficient to build a copy of the Mdp instance).

        Returns:
            Dict[str, Any]: Env params should be thought of as all the params of an env WITHOUT
                the mdp. Alone, env_params is not sufficient to recreate a copy of the Env
                instance, but it is together with mdp_params (which is sufficient to build a
                copy of the Mdp instance).
        """
        return {
            "start_state_fn": self.start_state_fn,
            "horizon": self.horizon,
            "info_level": self.info_level,
            "num_mdp": self.num_mdp,
        }

    def copy(self) -> OvercookedEnv:
        """Construct a fresh environment with the same MDP factory, start-state factory, and
        rollout settings.

        Returns:
            OvercookedEnv: Reconstructed, loaded, or copied OvercookedEnv instance with the
                fields described above.
        """
        # TODO: Add testing for checking that these util methods are up to date?
        return OvercookedEnv(
            mdp_generator_fn=self.mdp_generator_fn,
            start_state_fn=self.start_state_fn,
            horizon=self.horizon,
            info_level=self.info_level,
            num_mdp=self.num_mdp,
        )

    #############################
    # ENV VISUALIZATION METHODS #
    #############################

    def __repr__(self) -> str:
        """The standard way to view the state of an environment programatically
        is just to print the Env object

        Returns:
            str: The standard way to view the state of an environment programatically is just to
                print the Env object
        """
        return self.mdp.state_string(self.state)

    def display_states(self, *states: Any) -> None:
        """Temporarily display supplied states, then restore the environment's original state.

        Args:
            states (Any): Additional positional arguments forwarded to the wrapped
                implementation.

        Returns:
            None: No value is returned.
        """
        old_state = self.state
        for s in states:
            self.state = s
            print(self)
        self.state = old_state

    def print_state_transition(
        self,
        a_t: Tuple[Union[Tuple[int, int], str], ...],
        r_t: float,
        env_info: Dict[str, Any],
        fname: Optional[str] = None,
        display_phi: bool = False,
    ) -> None:
        """Terminal graphics visualization of a state transition.

        Args:
            a_t (Tuple[Union[Tuple[int, int], str], ...]): Joint action executed at the recorded
                timestep, in player order.
            r_t (float): Reward accumulated at the current rollout step or intermediate plan
                segment.
            env_info (Dict[str, Any]): Named environment diagnostics or action metadata carried
                alongside the transition.
            fname (Optional[str]): Filesystem path used to load or save the requested
                configuration, model, image, or result data. Defaults to ``None``.
            display_phi (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.

        Returns:
            None: No value is returned.
        """
        # TODO: turn this into a "formatting action probs" function and add action symbols too
        action_probs = [
            None if "action_probs" not in agent_info.keys() else list(agent_info["action_probs"])
            for agent_info in env_info["agent_infos"]
        ]

        action_probs = [
            None if player_action_probs is None else [round(p, 2) for p in player_action_probs[0]]
            for player_action_probs in action_probs
        ]

        if display_phi:
            state_potential_str = "\nState potential = " + str(env_info["phi_s_prime"]) + "\t"
            potential_diff_str = (
                "Δ potential = " + str(0.99 * env_info["phi_s_prime"] - env_info["phi_s"]) + "\n"
            )  # Assuming gamma 0.99
        else:
            state_potential_str = ""
            potential_diff_str = ""

        output_string = "Timestep: {}\nJoint action taken: {} \t Reward: {} + shaping_factor * {}\nAction probs by index: {} {} {}\n{}\n".format(
            self.state.timestep,
            tuple(Action.ACTION_TO_CHAR[a] for a in a_t),
            r_t,
            env_info["shaped_r_by_agent"],
            action_probs,
            state_potential_str,
            potential_diff_str,
            self,
        )

        if fname is None:
            print(output_string)
        else:
            with open(fname, "a", encoding="utf-8") as f:
                print(output_string, file=f)

    ###################
    # BASIC ENV LOGIC #
    ###################

    def step(
        self,
        joint_action: Tuple[Union[Tuple[int, int], str], ...],
        joint_agent_action_info: Optional[
            Union[Sequence[Dict[str, Any]], Dict[int, Dict[str, Any]]]
        ] = None,
        display_phi: bool = False,
    ) -> Tuple[OvercookedState, float, bool, bool, Dict[str, Any]]:
        """Performs a joint action, updating the environment state
        and providing a reward.

        On being done, stats about the episode are added to info:
            ep_sparse_r: the environment sparse reward, given only at soup delivery
            ep_shaped_r: the component of the reward that is due to reward shaped (excluding sparse rewards)
            ep_length: length of rollout

        Args:
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.
            joint_agent_action_info: One metadata dictionary per player, in
                player order or keyed by player index. Omit for empty records.
            display_phi: Compute the potential before and after the action.

        Returns:
            Tuple[OvercookedState, float, bool, bool, Dict[str, Any]]: Successor state, sparse
                team reward, terminal flag, truncation flag, and reward/event diagnostics.

        Raises:
            ValueError: A player action or metadata entry is invalid or missing.
        """
        assert not self.is_done()
        # Resolve all player metadata before advancing the state or counters.
        # An invalid record must leave the caller free to retry this step.
        count = self.mdp.num_players
        if joint_agent_action_info is None:
            agent_infos = [{} for _ in range(count)]
        else:
            if len(joint_agent_action_info) != count:
                raise ValueError(f"Expected action metadata for {count} players")
            try:
                agent_infos = [joint_agent_action_info[i] for i in range(count)]
            except KeyError as error:
                raise ValueError("Missing action metadata for a player index") from error
            if not all(isinstance(info, dict) for info in agent_infos):
                raise ValueError("Each player's action metadata must be a dictionary")
        next_state, mdp_infos = self.mdp.get_state_transition(
            self.state,
            joint_action,
            display_phi,
            self.mp if display_phi else None,
        )

        # Update game_stats
        self._update_game_stats(mdp_infos)

        # Update state and done
        self.state = next_state
        done = self.is_done()
        env_info = self._prepare_info_dict(agent_infos, mdp_infos)

        if done:
            self._add_episode_info(env_info)

        # This is one joint transition. A list containing two False values
        # evaluates to True in a normal Gym rollout loop. The task horizon
        # contributes to done above. External time limits belong to wrappers.
        truncated = False

        # Sum rewards together
        timestep_sparse_reward = sum(mdp_infos["sparse_reward_by_agent"])

        return next_state, timestep_sparse_reward, done, truncated, env_info

    def lossless_state_encoding_mdp(self, state: OvercookedState) -> Tuple[ndarray, ...]:
        """Wrapper of the mdp's lossless_encoding

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            Tuple[ndarray, ...]: One encoded observation array per player, in stable player
                order.
        """
        return self.mdp.lossless_state_encoding(state, self.horizon)

    def featurize_state_mdp(self, state: OvercookedState, num_pots: int = 2) -> Tuple[ndarray, ...]:
        """Encode policy inputs using only single-player shortest paths.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            num_pots (int): Number of pot feature slots represented in the engineered cooking
                observation. Defaults to ``2``.

        Returns:
            Tuple[ndarray, ...]: One encoded observation array per player, in stable player
                order.
        """
        # Pot and object distances measure one player's path at a time. Joint
        # planning would allocate a dense matrix over pairs of floor positions,
        # growing as the fourth power of the number of walkable cells.
        return self.mdp.featurize_state(state, self.mp, num_pots=num_pots)

    def reset(self, regen_mdp: bool = True, outside_info: Dict[str, Any] = {}) -> None:
        """Resets the environment. Does NOT reset the agent.

        Args:
            regen_mdp (bool): gives the option of not re-generating mdp on the reset, which is
                particularly helpful with reproducing results on variable mdp Defaults to
                ``True``.
            outside_info (Dict[str, Any]): the outside information that will be fed into the
                scheduling_fn (if used), which will in turn generate a new set of mdp_params
                that is used to regenerate mdp. Please note that, if you intend to use this
                arguments throughout the run, you need to have a "initial_info" dictionary with
                the same keys in the "env_params" Defaults to ``{}``.

        Returns:
            None: No value is returned.
        """

        if regen_mdp:
            self.mdp = self.mdp_generator_fn(outside_info)
            self._mlam = None
            # Fixed-layout generators return the same grid on every reset.
            # Distances depend on its terrain, never on a player's current
            # position or a pot's contents. A new grid needs its own table.
            if self._mp is not None and self._mp.mdp is not self.mdp:
                self._mp = None
        if self.start_state_fn is None:
            self.state = self.mdp.get_standard_start_state()
        else:
            self.state = self.start_state_fn()

        events_dict = {k: [[] for _ in range(self.mdp.num_players)] for k in EVENT_TYPES}
        rewards_dict = {
            # Recipe values, bonus multipliers and shaping rewards can be
            # fractional. In-place accumulation into integer arrays would fail.
            "cumulative_sparse_rewards_by_agent": np.zeros(self.mdp.num_players, dtype=np.float64),
            "cumulative_shaped_rewards_by_agent": np.zeros(self.mdp.num_players, dtype=np.float64),
        }
        self.game_stats = {**events_dict, **rewards_dict}

    def is_done(self) -> bool:
        """Whether the episode is over.

        Returns:
            bool: Whether the episode is over.
        """
        return self.state.timestep >= self.horizon or self.mdp.is_terminal(self.state)

    def potential(
        self,
        mlam: MediumLevelActionManager,
        state: Optional[OvercookedState] = None,
        gamma: float = 0.99,
    ) -> float:
        """Return the potential of the environment's current state, if no state is provided
        Otherwise return the potential of `state`
        args:
            mlam (MediumLevelActionManager): the mlam of self.mdp
            state (OvercookedState): the current state we are evaluating the potential on
            gamma (float): discount rate

        Args:
            mlam (MediumLevelActionManager): Precomputed manager mapping cooking tasks to
                feasible motion goals. Accepted for interface compatibility; this implementation
                does not read it directly.
            state (Optional[OvercookedState]): Complete cooking state, including players,
                objects, orders, and the current timestep. Defaults to ``None``.
            gamma (float): Discount factor multiplying rewards or bootstrap values one
                transition into the future. Defaults to ``0.99``.

        Returns:
            float: Heuristic cooking potential computed from the current state and motion
                planner.
        """
        state = state if state else self.state
        return self.mdp.potential_function(state, mp=self.mp, gamma=gamma)

    def _prepare_info_dict(
        self,
        joint_agent_action_info: List[Dict[str, Any]],
        mdp_infos: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Associate validated player records with this transition's rewards.

        Args:
            joint_agent_action_info: Action metadata in physical player order.
            mdp_infos: Per-player rewards, event flags and optional potentials.

        Returns:
            Player metadata, rewards and potentials for the current timestep.
        """
        return {
            "agent_infos": joint_agent_action_info,
            "sparse_r_by_agent": mdp_infos["sparse_reward_by_agent"],
            "shaped_r_by_agent": mdp_infos["shaped_reward_by_agent"],
            "phi_s": mdp_infos.get("phi_s"),
            "phi_s_prime": mdp_infos.get("phi_s_prime"),
        }

    def _add_episode_info(self, env_info: Dict[str, Any]) -> Dict[str, Any]:
        """Attach cumulative sparse/shaped rewards, per-agent totals, and episode length to
        env_info.

        Args:
            env_info (Dict[str, Any]): Named environment diagnostics or action metadata carried
                alongside the transition.

        Returns:
            Dict[str, Any]: Named environment diagnostics or action metadata carried alongside
                the transition.
        """
        env_info["episode"] = {
            "ep_game_stats": self.game_stats,
            "ep_sparse_r": sum(self.game_stats["cumulative_sparse_rewards_by_agent"]),
            "ep_shaped_r": sum(self.game_stats["cumulative_shaped_rewards_by_agent"]),
            "ep_sparse_r_by_agent": self.game_stats["cumulative_sparse_rewards_by_agent"],
            "ep_shaped_r_by_agent": self.game_stats["cumulative_shaped_rewards_by_agent"],
            "ep_length": self.state.timestep,
        }
        return env_info

    def _update_game_stats(self, infos: Dict[str, Any]) -> None:
        """Update the game stats dict based on the events of the current step
        NOTE: the timer ticks after events are logged, so there can be events from time 0 to time self.horizon - 1

        Args:
            infos (Dict[str, Any]): Named environment diagnostics or action metadata carried
                alongside the transition.

        Returns:
            None: No value is returned.
        """
        self.game_stats["cumulative_sparse_rewards_by_agent"] += np.array(
            infos["sparse_reward_by_agent"]
        )
        self.game_stats["cumulative_shaped_rewards_by_agent"] += np.array(
            infos["shaped_reward_by_agent"]
        )

        for event_type, bool_list_by_agent in infos["event_infos"].items():
            # For each event type, store the timestep if it occurred
            event_occurred_by_idx = [int(x) for x in bool_list_by_agent]
            for idx, event_by_agent in enumerate(event_occurred_by_idx):
                if event_by_agent:
                    self.game_stats[event_type][idx].append(self.state.timestep)

    ####################
    # TRAJECTORY LOGIC #
    ####################

    def execute_plan(
        self,
        start_state: OvercookedState,
        joint_action_plan: Sequence[Tuple[Union[Tuple[int, int], str], ...]],
        display: bool = False,
    ) -> Tuple[OvercookedState, bool]:
        """Executes action_plan (a list of joint actions) from a start
        state in the mdp and returns the resulting state.

        Args:
            start_state (OvercookedState): Initial cooking state from which the rollout or plan
                is executed.
            joint_action_plan (Sequence[Tuple[Union[Tuple[int, int], str], ...]]): Time-ordered
                joint movement and interaction actions for all players.
            display (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            Tuple[OvercookedState, bool]: Tuple containing ``successor_state``, ``done`` in that
                order.
        """
        self.state = start_state
        done = False
        if display:
            print("Starting state\n{}".format(self))
        for joint_action in joint_action_plan:
            self.step(joint_action)
            done = self.is_done()
            if display:
                print(self)
            if done:
                break
        successor_state = self.state
        self.reset(False)
        return successor_state, done

    def run_agents(
        self,
        agent_pair: AgentPair,
        include_final_state: bool = False,
        display: bool = False,
        dir: Optional[str] = None,
        display_phi: bool = False,
        display_until: float = np.inf,
    ) -> Tuple[ndarray, Any, Any, Any]:
        """Roll out an agent pair while preserving the five-column trajectory format.

        Args:
            agent_pair (AgentPair): Two policies combined into a joint-action interface for the
                rollout.
            include_final_state (bool): Whether the recorded trajectory includes the observation
                after its final action. Defaults to ``False``.
            display (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            dir (Optional[str]): Directory or file path used to load or save the requested data.
                Defaults to ``None``.
            display_phi (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            display_until (float): Last displayed timestep; positive infinity renders the full
                rollout. Defaults to ``np.inf``.

        Returns:
            Tuple[ndarray, Any, Any, Any]: Tuple containing ``np.array(trajectory,
                dtype=object)``, ``self.state.timestep``, ``total_sparse``, ``total_shaped`` in
                that order.
        """
        assert self.state.timestep == 0, "Did not reset environment before running agents"
        trajectory = []
        done = False
        # default is to not print to file
        fname = None

        if dir != None:
            fname = dir + "/roll_out_" + str(time.time()) + ".txt"
            with open(fname, "w+", encoding="utf-8") as f:
                print(self, file=f)
        while not done:
            s_t = self.state

            # Getting actions and action infos (optional) for both agents
            joint_action_and_infos = agent_pair.joint_action(s_t)
            a_t, a_info_t = zip(*joint_action_and_infos)
            assert all(a in Action.ALL_ACTIONS for a in a_t)
            assert all(type(a_info) is dict for a_info in a_info_t)

            # The stored trajectory has one end marker. The Gym-compatible
            # transition carries termination and truncation separately.
            s_tp1, r_t, terminated, truncated, info = self.step(a_t, a_info_t, display_phi)
            done = terminated or truncated
            trajectory.append((s_t, a_t, r_t, done, info))

            if display and self.state.timestep < display_until:
                self.print_state_transition(a_t, r_t, info, fname, display_phi)

        assert len(trajectory) == self.state.timestep, "{} vs {}".format(
            len(trajectory), self.state.timestep
        )

        # Add final state
        if include_final_state:
            trajectory.append((s_tp1, (None, None), 0, True, None))

        total_sparse = sum(self.game_stats["cumulative_sparse_rewards_by_agent"])
        total_shaped = sum(self.game_stats["cumulative_shaped_rewards_by_agent"])
        return (
            np.array(trajectory, dtype=object),
            self.state.timestep,
            total_sparse,
            total_shaped,
        )

    def get_rollouts(
        self,
        agent_pair: AgentPair,
        num_games: int,
        display: bool = False,
        dir: Optional[str] = None,
        final_state: bool = False,
        display_phi: bool = False,
        display_until: float = np.inf,
        metadata_fn: Optional[Callable[..., Any]] = None,
        metadata_info_fn: Optional[Callable[..., Any]] = None,
        info: bool = True,
    ) -> Dict[str, Any]:
        """Simulate `num_games` number rollouts with the current agent_pair and returns processed
        trajectories.

        Returning excessive information to be able to convert trajectories to any required format
        (baselines, stable_baselines, etc)

        metadata_fn returns some metadata information computed at the end of each trajectory based on
        some of the trajectory data.

        NOTE: this is the standard trajectories format used throughout the codebase

        Args:
            agent_pair (AgentPair): Two policies combined into a joint-action interface for the
                rollout.
            num_games (int): Number of complete episodes collected for the evaluation.
            display (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            dir (Optional[str]): Directory or file path used to load or save the requested data.
                Defaults to ``None``.
            final_state (bool): Whether to append the final state after the last recorded
                action. Defaults to ``False``.
            display_phi (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            display_until (float): Last displayed timestep; positive infinity renders the full
                rollout. Defaults to ``np.inf``.
            metadata_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            metadata_info_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            info (bool): Whether to print planner, search, or rollout progress diagnostics.
                Defaults to ``True``.

        Returns:
            Dict[str, Any]: Trajectory collections with one entry per evaluated game and aligned
                metadata.
        """
        trajectories = {k: [] for k in DEFAULT_TRAJ_KEYS}
        metadata_fn = (lambda x: {}) if metadata_fn is None else metadata_fn
        metadata_info_fn = (lambda x: "") if metadata_info_fn is None else metadata_info_fn
        range_iterator = tqdm.trange(num_games, desc="", leave=True) if info else range(num_games)
        for i in range_iterator:
            agent_pair.set_mdp(self.mdp)

            rollout_info = self.run_agents(
                agent_pair,
                display=display,
                dir=dir,
                include_final_state=final_state,
                display_phi=display_phi,
                display_until=display_until,
            )
            (
                trajectory,
                time_taken,
                tot_rews_sparse,
                _tot_rews_shaped,
            ) = rollout_info
            obs, actions, rews, dones, infos = (
                trajectory.T[0],
                trajectory.T[1],
                trajectory.T[2],
                trajectory.T[3],
                trajectory.T[4],
            )
            trajectories["ep_states"].append(obs)
            trajectories["ep_actions"].append(actions)
            trajectories["ep_rewards"].append(rews)
            trajectories["ep_dones"].append(dones)
            trajectories["ep_infos"].append(infos)
            trajectories["ep_returns"].append(tot_rews_sparse)
            trajectories["ep_lengths"].append(time_taken)
            trajectories["mdp_params"].append(self.mdp.mdp_params)
            trajectories["env_params"].append(self.env_params)
            trajectories["metadatas"].append(metadata_fn(rollout_info))

            # we do not need to regenerate MDP if we are trying to generate a series of rollouts using the same MDP
            # Basically, the FALSE here means that we are using the same layout and starting positions
            # (if regen_mdp == True, resetting will call mdp_gen_fn to generate another layout & starting position)
            self.reset(regen_mdp=False)
            agent_pair.reset()

            if info:
                mu, se = mean_and_std_err(trajectories["ep_returns"])
                description = "Avg rew: {:.2f} (std: {:.2f}, se: {:.2f}); avg len: {:.2f}; ".format(
                    mu,
                    np.std(trajectories["ep_returns"]),
                    se,
                    np.mean(trajectories["ep_lengths"]),
                )
                description += metadata_info_fn(trajectories["metadatas"])
                range_iterator.set_description(description)
                range_iterator.refresh()

        # Converting to numpy arrays
        trajectories = {k: np.array(v) for k, v in trajectories.items()}

        # Merging all metadata dictionaries assumes the same keys throughout all
        trajectories["metadatas"] = append_dictionaries(trajectories["metadatas"])

        # TODO: should probably transfer check methods over to Env class
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.benchmarking import (
            AgentEvaluator,
        )

        # These transitions were just simulated. Check the packed structure
        # here and reserve full dynamics replay for validation and file I/O.
        AgentEvaluator._check_standard_traj_keys(set(trajectories))
        AgentEvaluator._check_right_types(trajectories)
        return trajectories

    ####################
    # TRAJECTORY UTILS #
    ####################

    @staticmethod
    def get_discounted_rewards(trajectories: Dict[str, Any], gamma: float) -> ndarray:
        """Return each trajectory's discounted reward sum over its recorded horizon.

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.
            gamma (float): Discount factor multiplying rewards or bootstrap values one
                transition into the future.

        Returns:
            ndarray: Discounted episodic rewards over the requested horizon, retaining the
                leading trajectory axes.
        """
        # JSON loads lists and merged rollouts may have different horizons.
        # ep_lengths excludes the optional terminal observation.
        rows = trajectories["ep_rewards"]
        if isinstance(rows, np.ndarray) and rows.ndim == 2:
            # Rectangular rollouts have a zero reward for the optional final row.
            return OvercookedEnv._get_discounted_rewards_with_horizon(
                rows.astype(float, copy=False),
                gamma,
                rows.shape[1],
            )
        returns = []
        for rewards, length in zip(rows, trajectories["ep_lengths"]):
            steps = np.asarray(rewards[:length], dtype=float)
            returns.append(np.dot(steps, np.power(gamma, np.arange(length))))
        return np.asarray(returns, dtype=float)

    @staticmethod
    def _get_discounted_rewards_with_horizon(
        rewards_matrix: ndarray, gamma: float, horizon: int
    ) -> Union[float, ndarray]:
        """Discount reward-matrix columns by gamma and sum the requested horizon for each episode.

        Args:
            rewards_matrix (ndarray): Pairwise policy-evaluation rewards indexed by the two
                agent populations.
            gamma (float): Discount factor multiplying rewards or bootstrap values one
                transition into the future.
            horizon (int): Maximum number of environment transitions before the episode is
                truncated.

        Returns:
            Union[float, ndarray]: Discount reward-matrix columns by gamma and sum the requested
                horizon for each episode.
        """
        rewards_matrix = np.array(rewards_matrix)
        discount_array = [gamma**i for i in range(horizon)]
        rewards_matrix = rewards_matrix[:, :horizon]
        discounted_rews = np.sum(rewards_matrix * discount_array, axis=1)
        return discounted_rews

    @staticmethod
    def get_agent_infos_for_trajectories(
        trajectories: Dict[str, Any], agent_idx: int
    ) -> Dict[str, Any]:
        """Returns a dictionary of the form
        {
            "[agent_info_0]": [ [episode_values], [], ... ],
            "[agent_info_1]": [ [], [], ... ],
            ...
        }
        with as keys the keys returned by the agent in it's agent_info dictionary

        NOTE: deprecated

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.
            agent_idx (int): Zero-based index identifying the selected agent or player.

        Returns:
            Dict[str, Any]: Returns a dictionary of the form {     "[agent_info_0]": [
                [episode_values], [], ... ],     "[agent_info_1]": [ [], [], ... ],     ... }
                with as keys the keys returned by the agent in it's agent_info dictionary
        """
        agent_infos = []
        for traj_idx, length in enumerate(trajectories["ep_lengths"]):
            # The optional last observation has no action or agent metadata.
            ep_infos = trajectories["ep_infos"][traj_idx][:length]
            traj_agent_infos = [step_info["agent_infos"][agent_idx] for step_info in ep_infos]

            # Append all dictionaries together
            traj_agent_infos = append_dictionaries(traj_agent_infos)
            agent_infos.append(traj_agent_infos)

        # Append all dictionaries together once again
        agent_infos = append_dictionaries(agent_infos)
        agent_infos = {k: np.array(v) for k, v in agent_infos.items()}
        return agent_infos

    @staticmethod
    def proportion_stuck_time(
        trajectories: Dict[str, Any], agent_idx: int, stuck_time: int = 3
    ) -> List[Any]:
        """Simple util for calculating a guess for the proportion of time in the trajectories
        during which the agent with the desired agent index was stuck.

        NOTE: deprecated

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.
            agent_idx (int): Zero-based index identifying the selected agent or player.
            stuck_time (int): Step or episode counter used by the rollout, state, or stopping
                rule. Defaults to ``3``.

        Returns:
            List[Any]: Simple util for calculating a guess for the proportion of time in the
                trajectories during which the agent with the desired agent index was stuck.
        """
        stuck_matrix = []
        for traj_idx in range(len(trajectories["ep_lengths"])):
            stuck_matrix.append([])
            obs = trajectories["ep_states"][traj_idx]
            for traj_timestep in range(stuck_time, trajectories["ep_lengths"][traj_idx]):
                if traj_timestep >= stuck_time:
                    recent_states = obs[traj_timestep - stuck_time : traj_timestep + 1]
                    recent_player_pos_and_or = [
                        s.players[agent_idx].pos_and_or for s in recent_states
                    ]

                    if len({item for item in recent_player_pos_and_or}) == 1:
                        # If there is only one item in the last stuck_time steps, then we classify the agent as stuck
                        stuck_matrix[traj_idx].append(True)
                    else:
                        stuck_matrix[traj_idx].append(False)
                else:
                    stuck_matrix[traj_idx].append(False)
        return stuck_matrix


def __getattr__(name: str) -> type:
    """Keep the original PettingZoo import path available on demand.

    Args:
        name: Requested module attribute.

    Returns:
        The optional adapter class. Gym rollouts do not need its base class.

    Raises:
        AttributeError: The requested attribute is not a public adapter.
        ImportError: The caller selected the adapter without its dependencies.
    """
    if name == "OvercookedEnvPettingZoo":
        from .overcooked_pettingzoo import OvercookedEnvPettingZoo

        return OvercookedEnvPettingZoo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class OvercookedStateSpace(gym.Space):
    """Describe the Python state object in a native Overcooked observation.

    Args:
        initial: Standard starting state for this layout. A private copy is
            used for samples and supplies the recipe settings for JSON decoding.

    The state includes objects and recipes with variable lengths. It has no
    fixed tensor shape. The policy features live separately in both_agent_obs.
    """

    def __init__(self, initial: OvercookedState) -> None:
        """Save a detached start state without retaining the live simulator.

        Args:
            initial: Initial state of the two-player grid.

        Returns:
            None. Constructing this space does not reset or step the environment.
        """
        super().__init__(shape=None, dtype=None)
        self._initial = initial.deepcopy()

    @property
    def is_np_flattenable(self) -> bool:
        """Indicate whether Gymnasium can flatten this space into a Box.

        Returns:
            False because the full object has a variable number of items.
        """
        return False

    def contains(self, x: object) -> bool:
        """Check the observation type and player count without running dynamics.

        Args:
            x: Candidate state supplied to Gymnasium's membership check.

        Returns:
            True for a simulator state with the expected number of players.
        """
        return isinstance(x, OvercookedState) and len(x.players) == len(self._initial.players)

    def sample(self, mask: None = None, probability: None = None) -> OvercookedState:
        """Produce an independent valid example without consuming simulator draws.

        Args:
            mask: Unsupported for object states.
            probability: Unsupported for object states.

        Returns:
            A fresh copy of the layout's standard starting state.

        Raises:
            ValueError: A sampling mask or probability was supplied.
        """
        if mask is not None or probability is not None:
            raise ValueError("OvercookedStateSpace does not support weighted or masked sampling")
        return self._initial.deepcopy()

    def to_jsonable(self, sample_n: Sequence[OvercookedState]) -> List[Dict[str, Any]]:
        """Encode a batch of states using the simulator's state records.

        Args:
            sample_n: State objects in observation order.

        Returns:
            One dictionary per state, including players, items, orders and time.
        """
        return [state.to_dict() for state in sample_n]

    def from_jsonable(self, sample_n: Sequence[Dict[str, Any]]) -> List[OvercookedState]:
        """Restore state objects with this layout's recipe settings.

        Args:
            sample_n: State records produced by to_jsonable().

        Returns:
            Independent reconstructed states, even if a different layout has
            since changed the default recipe book.
        """
        return [
            OvercookedState.from_dict(record, book=self._initial._book) for record in sample_n
        ]


class Overcooked(gym.Env):
    """Expose the two-player cooking simulator through a joint Gymnasium API.

    Args:
        base_env: Simulator advanced by the pair of discrete actions.
        featurize_fn: Maps a state to two equally shaped player feature arrays.
        baselines_reproducible: Synchronize assignments using a private seed-zero stream.

    Every observation retains the full state and the physical index of the
    second player. The pair of feature rows follows policy order, which can
    change at each reset. PyMARL extracts these rows in physical player order.
    """

    env_name = "Overcooked-v0"

    def __init__(
        self,
        base_env: OvercookedEnv,
        featurize_fn: Callable[[OvercookedState], Sequence[ndarray]],
        baselines_reproducible: bool = False,
    ) -> None:
        """Build the joint spaces and initialize the native player assignment.

        Args:
            base_env: Two-player simulator with a fixed layout.
            featurize_fn: Produces a feature array for each physical player.
            baselines_reproducible: Use the baseline's seed-zero assignment sequence.

        Returns:
            None. All three native observation fields remain available to callers.
        """
        # Preserve the baseline's MT19937 sequence without reseeding replay.
        # The regular Gym adapter uses the environment's own Gymnasium generator.
        self._baseline_rng: Optional[np.random.RandomState] = (
            np.random.RandomState(0) if baselines_reproducible else None
        )
        self.base_env = base_env
        self.featurize_fn = featurize_fn
        self.observation_space = self._setup_observation_space()
        # A Gym step consumes both actions. Separate spaces also give each
        # player its own stream when action_space.seed() is used.
        self.action_space = gym.spaces.Tuple(
            tuple(gym.spaces.Discrete(len(Action.ALL_ACTIONS)) for _ in range(2)),
        )
        self.mdp: OvercookedGridworld
        self.agent_idx: int
        self.reset()

    @cached_property
    def visualizer(self) -> StateVisualizer:
        """Create this environment's visualizer only on first access.

        Returns:
            One reusable renderer. Loading sprites, fonts and notebook helpers
            is unnecessary when the policy only consumes vector observations.
        """
        from ..visualization.state_visualizer import StateVisualizer

        return StateVisualizer()

    def _setup_observation_space(self) -> gym.spaces.Dict:
        """Describe all fields emitted by both reset and step.

        Returns:
            Two interchangeable feature spaces, the raw simulator state and
            the physical index of the secondary policy.

        Raises:
            ValueError: The two assignments would require different feature shapes.
        """
        initial = self.base_env.mdp.get_standard_start_state()
        first, second = self.featurize_fn(initial)
        if first.shape != second.shape:
            raise ValueError("Overcooked player observations must have the same shape")
        # Either player can be first. Preserve the native feature precision
        # and signed distances, including negative relative coordinates.
        dtype = np.result_type(first.dtype, second.dtype)
        if np.issubdtype(dtype, np.integer):
            low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        elif np.issubdtype(dtype, np.bool_):
            low, high = 0, 1
        else:
            low, high = -np.inf, np.inf
        rows = tuple(
            gym.spaces.Box(low=low, high=high, shape=first.shape, dtype=dtype) for _ in range(2)
        )
        return gym.spaces.Dict(
            {
                "both_agent_obs": gym.spaces.Tuple(rows),
                "overcooked_state": OvercookedStateSpace(initial),
                "other_agent_env_idx": gym.spaces.Discrete(2),
            },
        )

    def step(
        self,
        action: Union[Sequence[int], ndarray],
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Map both policy actions into physical player order and advance once.

        Args:
            action: Two discrete indices, primary policy first. The native
                action space samples a tuple. PyMARL supplies a list.

        Returns:
            Policy-ordered observations, team reward, native termination,
            truncation and information including the player assignment.

        Raises:
            ValueError: A joint action has the wrong length or an illegal index.
        """
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid Overcooked joint action {action!r}")
        agent_action, other_agent_action = [Action.INDEX_TO_ACTION[a] for a in action]

        if self.agent_idx == 0:
            joint_action = (agent_action, other_agent_action)
        else:
            joint_action = (other_agent_action, agent_action)

        next_state, reward, done, truncated, env_info = self.base_env.step(joint_action)
        ob_p0, ob_p1 = self.featurize_fn(next_state)
        if self.agent_idx == 0:
            both_agents_ob = (ob_p0, ob_p1)
        else:
            both_agents_ob = (ob_p1, ob_p0)

        env_info["policy_agent_idx"] = self.agent_idx

        if "episode" in env_info.keys():
            env_info["episode"]["policy_agent_idx"] = self.agent_idx

        obs = {
            "both_agent_obs": both_agents_ob,
            "overcooked_state": next_state,
            "other_agent_env_idx": 1 - self.agent_idx,
        }

        return obs, reward, done, truncated, env_info

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Start the fixed layout and assign its two players to policy slots.

        Args:
            seed: Restart player assignment on this seed. An unseeded reset
                continues the current stream, including after a checkpoint.
            options: Gymnasium accepts None or an empty mapping for this fixed layout.

        Returns:
            The two policy-ordered observations, simulator state and secondary
            player's physical index in a dictionary, plus empty reset info.

        Raises:
            ValueError: A layout-specific reset option was supplied.
        """
        if options:
            raise ValueError("Overcooked does not support custom reset options")
        super().reset(seed=seed)
        self.base_env.reset()
        self.mdp = self.base_env.mdp
        if self._baseline_rng is not None:
            if seed is not None:
                self._baseline_rng.seed(seed)
            self.agent_idx = int(self._baseline_rng.choice([0, 1]))
        else:
            self.agent_idx = int(self.np_random.integers(2))
        ob_p0, ob_p1 = self.featurize_fn(self.base_env.state)

        if self.agent_idx == 0:
            both_agents_ob = (ob_p0, ob_p1)
        else:
            both_agents_ob = (ob_p1, ob_p0)
        return {
            "both_agent_obs": both_agents_ob,
            "overcooked_state": self.base_env.state,
            "other_agent_env_idx": 1 - self.agent_idx,
        }, {}  # Dictionary returned just for compatibility with gymnasium

    def render(
        self, mode: str = "human", **kwargs: Any
    ) -> ndarray:  # Use **kwargs just for support with gym
        """Render the current state and reward HUD, then return the oriented/resized RGB image.

        Args:
            mode (str): Operation or rendering mode selected by the caller. Defaults to
                ``'human'``. Accepted for interface compatibility; this implementation does not
                read it directly.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            ndarray: Render the current state and reward HUD, then return the oriented/resized
                RGB image.
        """
        import cv2
        import pygame

        rewards_dict = {}  # dictionary of details you want rendered in the UI
        for key, value in self.base_env.game_stats.items():
            if key in [
                "cumulative_shaped_rewards_by_agent",
                "cumulative_sparse_rewards_by_agent",
            ]:
                rewards_dict[key] = value

        image = self.visualizer.render_state(
            state=self.base_env.state,
            grid=self.base_env.mdp.terrain_mtx,
            hud_data=self.visualizer.default_hud_data(self.base_env.state, **rewards_dict),
        )

        buffer = pygame.surfarray.array3d(image)
        image = copy.deepcopy(buffer)
        image = np.flip(np.rot90(image, 3), 1)
        image = cv2.resize(image, (2 * 528, 2 * 464))
        return image
