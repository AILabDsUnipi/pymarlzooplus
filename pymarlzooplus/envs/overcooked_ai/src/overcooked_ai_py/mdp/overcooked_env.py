from __future__ import annotations

import copy
import time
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

import cv2
import gymnasium as gym
import numpy as np
import pygame
import tqdm
from pettingzoo.utils.env import ParallelEnv

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import AgentPair
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.actions import Action
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
    EVENT_TYPES,
    OvercookedGridworld,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_trajectory import (
    DEFAULT_TRAJ_KEYS,
    EPISODE_TRAJ_KEYS,
    TIMESTEP_TRAJ_KEYS,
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
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.visualization.state_visualizer import (
    StateVisualizer,
)

if TYPE_CHECKING:
    from gymnasium.spaces import Space
    from numpy import ndarray

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import Agent
    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
        OvercookedState,
    )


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
        self._mlam = None
        self._mp = None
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
        """Reuse the action manager's motion planner or lazily load/compute one independently.

        Returns:
            MotionPlanner: Lazily loaded or constructed single-player motion planner.
        """
        if self._mp is None:
            if self._mlam is not None:
                self._mp = self.mlam.motion_planner
            else:
                if self.info_level > 0:
                    print("Computing MotionPlanner")
                self._mp = MotionPlanner.from_pickle_or_compute(
                    self.mdp,
                    self.mlam_params["counter_goals"],
                    force_compute=False,
                )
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
        joint_agent_action_info: Optional[Dict[str, Any]] = None,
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
            joint_agent_action_info (Optional[Dict[str, Any]]): Named environment diagnostics or
                action metadata carried alongside the transition. Defaults to ``None``.
            display_phi (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.

        Returns:
            Tuple[OvercookedState, float, bool, bool, Dict[str, Any]]: Successor state, sparse
                team reward, terminal flag, truncation flag, and reward/event diagnostics.
        """
        assert not self.is_done()
        if joint_agent_action_info is None:
            joint_agent_action_info = [{}, {}]
        next_state, mdp_infos = self.mdp.get_state_transition(
            self.state, joint_action, display_phi, self.mp
        )

        # Update game_stats
        self._update_game_stats(mdp_infos)

        # Update state and done
        self.state = next_state
        done = self.is_done()
        env_info = self._prepare_info_dict(joint_agent_action_info, mdp_infos)

        if done:
            self._add_episode_info(env_info)

        # Just for support with gymnasium
        truncated = [False, False]  # Always 2 agents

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
        """Wrapper of the mdp's featurize_state

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            num_pots (int): Number of pot feature slots represented in the engineered cooking
                observation. Defaults to ``2``.

        Returns:
            Tuple[ndarray, ...]: One encoded observation array per player, in stable player
                order.
        """
        return self.mdp.featurize_state(state, self.mlam, num_pots=num_pots)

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
            self._mp = None
        if self.start_state_fn is None:
            self.state = self.mdp.get_standard_start_state()
        else:
            self.state = self.start_state_fn()

        events_dict = {k: [[] for _ in range(self.mdp.num_players)] for k in EVENT_TYPES}
        rewards_dict = {
            "cumulative_sparse_rewards_by_agent": np.array([0] * self.mdp.num_players),
            "cumulative_shaped_rewards_by_agent": np.array([0] * self.mdp.num_players),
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
        self, joint_agent_action_info: Dict[str, Any], mdp_infos: Dict[str, Any]
    ) -> Dict[str, Any]:
        """The normal timestep info dict will contain infos specifc to each agent's action taken,
        and reward shaping information.

        Args:
            joint_agent_action_info (Dict[str, Any]): Named environment diagnostics or action
                metadata carried alongside the transition.
            mdp_infos (Dict[str, Any]): Named environment diagnostics or action metadata carried
                alongside the transition.

        Returns:
            Dict[str, Any]: Named environment diagnostics or action metadata carried alongside
                the transition.
        """
        # Get the agent action info, that could contain info about action probs, or other
        # custom user defined information
        env_info = {
            "agent_infos": [
                joint_agent_action_info[agent_idx] for agent_idx in range(self.mdp.num_players)
            ]
        }
        # TODO: This can be further simplified by having all the mdp_infos copied over to the env_infos automatically
        env_info["sparse_r_by_agent"] = mdp_infos["sparse_reward_by_agent"]
        env_info["shaped_r_by_agent"] = mdp_infos["shaped_reward_by_agent"]
        env_info["phi_s"] = mdp_infos["phi_s"] if "phi_s" in mdp_infos else None
        env_info["phi_s_prime"] = mdp_infos["phi_s_prime"] if "phi_s_prime" in mdp_infos else None
        return env_info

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
        """Trajectory returned will a list of state-action pairs (s_t, joint_a_t, r_t, done_t, info_t).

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

            s_tp1, r_t, done, info = self.step(a_t, a_info_t, display_phi)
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

        AgentEvaluator.check_trajectories(trajectories, verbose=info)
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
        rews = trajectories["ep_rewards"]
        horizon = rews.shape[1]
        return OvercookedEnv._get_discounted_rewards_with_horizon(rews, gamma, horizon)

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
        for traj_idx in range(len(trajectories["ep_lengths"])):
            ep_infos = trajectories["ep_infos"][traj_idx]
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
        # we need agent-dependent observation space, and the best way to do it is just to include an agentPair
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
        self, joint_action: Tuple[Union[Tuple[int, int], str], ...]
    ) -> Tuple[Any, Any, bool, Any, Any]:
        """Translate named-agent action indices, step the base environment, and return per-agent
        result dictionaries.

        There is no early task termination; the base horizon supplies truncation. Clear the
        active-agent list when the episode is done.

        Args:
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.

        Returns:
            Tuple[Any, Any, bool, Any, Any]: Tuple containing ``obs``, ``reward``,
                ``terminated``, ``truncated``, ``info`` in that order.
        """
        joint_action = [Action.ALL_ACTIONS[joint_action[agent]] for agent in joint_action]
        obs, reward, done, truncated, info = self.base_env.step(joint_action)
        # https://gymnasium.farama.org/content/basic_usage/
        # We have no early termination condition in this env,
        # and the environment only terminates when the time horizon is reached.
        # Therefore, the terminated is always False.
        terminated = False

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
        if done:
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
        # when an environment terminates/truncates, PettingZoo wants all agents removed, so during reset we re-add them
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


class Overcooked(gym.Env):
    """Wrapper for the Env class above that is SOMEWHAT compatible with the standard gymnasium API.
    Why only somewhat? Because we need to flatten a multi-agent env to be a single-agent env (as gymnasium requires).

    NOTE: Observations returned are in a dictionary format with various information that is
     necessary to be able to handle the multi-agent nature of the environment. There are probably
     better ways to handle this, but we found this to work with minor modifications to OpenAI Baselines.

    NOTE: The index of the main agent (as gym envs are 'single-agent') in the mdp is randomized at each reset
     of the environment, and is kept track of by the self.agent_idx attribute. This means that it is necessary
     to pass on this information in the output to know for which agent index featurizations should be made for
     other agents.

    For example, say one is training A0 paired with A1, and A1 takes a custom state featurization.
    Then in the runner.py loop in OpenAI Baselines, we will get the lossless encodings of the state,
    and the true Overcooked state. When we encode the true state to feed to A1, we also need to know
    what agent index it has in the environment (as encodings will be index-dependent).

    Args:
        base_env (OvercookedEnv): Cooking environment wrapped to adapt observations,
            rewards, and episode control.
        featurize_fn (Callable[..., Any]): Callback implementing the named state-generation,
            search, metadata, or feature operation.
        baselines_reproducible (bool): Whether to use the compatibility behavior required by
            the baseline rollout interface. Defaults to ``False``.
    """

    env_name = "Overcooked-v0"

    # gym checks for the action space and obs space while initializing the env and throws an error if none exists
    # custom_init after __init__ no longer works
    # might as well move all the initialization into the actual __init__
    def __init__(
        self,
        base_env: OvercookedEnv,
        featurize_fn: Callable[..., Any],
        baselines_reproducible: bool = False,
    ) -> None:
        """base_env: OvercookedEnv
        featurize_fn(mdp, state): fn used to featurize states returned in the 'both_agent_obs' field

        Example creating a gym env:

        mdp = OvercookedGridworld.from_layout_name("asymmetric_advantages")
        base_env = OvercookedEnv.from_mdp(mdp, horizon=500)
        env = gym.make("Overcooked-v0",base_env = base_env, featurize_fn =base_env.featurize_state_mdp)

        Args:
            base_env (OvercookedEnv): Cooking environment wrapped to adapt observations,
                rewards, and episode control.
            featurize_fn (Callable[..., Any]): Callback implementing the named state-generation,
                search, metadata, or feature operation.
            baselines_reproducible (bool): Whether to use the compatibility behavior required by
                the baseline rollout interface. Defaults to ``False``.

        Returns:
            None: Initializes the instance in place.
        """
        if baselines_reproducible:
            # NOTE:
            # This will cause all agent indices to be chosen in sync across simulation
            # envs (for each update, all envs will have index 0 or index 1).
            # This is to prevent the randomness of choosing agent indexes
            # from leaking when using subprocess-vec-env in baselines (which
            # seeding does not reach), i.e., having different results for different
            # runs with the same seed.
            # The effect of this should be negligible, as all other randomness is
            # controlled by the actual run seeds
            np.random.seed(0)
        self.base_env = base_env
        self.featurize_fn = featurize_fn
        self.observation_space = self._setup_observation_space()
        self.action_space = gym.spaces.Discrete(len(Action.ALL_ACTIONS))
        self.reset()
        self.visualizer = StateVisualizer()

        # Placeholders
        self.mdp = None
        self.agent_idx = None

    def _setup_observation_space(self) -> Space:
        """Infer the feature space from the configured featurizer on a standard start state.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        dummy_mdp = self.base_env.mdp
        dummy_state = dummy_mdp.get_standard_start_state()
        obs_shape = self.featurize_fn(dummy_state)[0].shape
        high = np.ones(obs_shape) * float("inf")
        low = np.zeros(obs_shape)
        return gym.spaces.Box(low, high, dtype=np.float32)

    def step(
        self, action: Union[Tuple[int, int], str]
    ) -> Tuple[Dict[str, Any], Any, Any, Any, Any]:
        """action:
            (agent with index self.agent_idx action, other agent action)
            is a tuple with the joint action of the primary and secondary agents in index format

        returns:
            observation: formatted to be standard input for self.agent_idx's policy

        Args:
            action (Union[Tuple[int, int], str]): Movement vector or the interaction action in
                the Overcooked action vocabulary.

        Returns:
            Tuple[Dict[str, Any], Any, Any, Any, Any]: Tuple containing ``obs``, ``reward``,
                ``done``, ``truncated``, ``env_info`` in that order.
        """
        assert all(self.action_space.contains(a) for a in action), "%r (%s) invalid" % (
            action,
            type(action),
        )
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
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """When training on individual maps, we want to randomize which agent is assigned to which
        starting location, in order to make sure that the agents are trained to be able to
        complete the task starting at either of the hardcoded positions.

        NOTE: a nicer way to do this would be to just randomize starting positions, and not
        have to deal with randomizing indices.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``None``.
                Accepted for interface compatibility; this implementation does not read it
                directly.
            options (Optional[Dict[str, Any]]): Named configuration values passed to the
                selected component; supported keys depend on that component. Defaults to
                ``None``.

        Returns:
            Tuple[Dict[str, Any], Dict[str, Any]]: Tuple containing ``computed value``, ``{}``
                in that order.
        """

        # Options are used just for compatibility with gymnasium
        assert options is None, "Options must be None"

        # Randomness does not affect Overcooked, so we don't pass it to the environment
        self.base_env.reset()
        self.mdp = self.base_env.mdp
        self.agent_idx = np.random.choice([0, 1])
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
            hud_data=StateVisualizer.default_hud_data(self.base_env.state, **rewards_dict),
        )

        buffer = pygame.surfarray.array3d(image)
        image = copy.deepcopy(buffer)
        image = np.flip(np.rot90(image, 3), 1)
        image = cv2.resize(image, (2 * 528, 2 * 464))
        return image
