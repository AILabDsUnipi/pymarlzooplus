from __future__ import annotations

import copy
from contextvars import copy_context
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import (
    AgentPair,
    GreedyHumanModel,
    RandomAgent,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.layout_generator import (
    LayoutGenerator,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_env import (
    OvercookedEnv,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
    OvercookedGridworld,
    OvercookedState,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_trajectory import (
    DEFAULT_TRAJ_KEYS,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.planning.planners import (
    NO_COUNTERS_PARAMS,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import (
    is_iterable,
    load_from_json,
    load_pickle,
    merge_dictionaries,
    rm_idx_from_dict,
    save_as_json,
    save_pickle,
    take_indexes_from_dict,
)

if TYPE_CHECKING:
    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.agents.agent import Agent


class AgentEvaluator(object):
    """Class used to get rollouts and evaluate performance of various types of agents.

    TODO: This class currently only fully supports fixed mdps, or variable mdps that can be created with the LayoutGenerator class,
    but might break with other types of variable mdps. Some methods currently assume that the AgentEvaluator can be reconstructed
    from loaded params (which must be pickleable). However, some custom start_state_fns or mdp_generating_fns will not be easily
    pickleable. We should think about possible improvements/what makes most sense to do here.

    Args:
        env_params (Dict[str, Any]): Named configuration values passed to the selected
            component; supported keys depend on that component.
        mdp_fn (Callable[..., Any]): Callback implementing the named state-generation,
            search, metadata, or feature operation.
        force_compute (bool): Whether to enable the named diagnostic, rendering,
            recomputation, or plotting behavior. Defaults to ``False``.
        mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
            valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
        debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
            plotting behavior. Defaults to ``False``. Accepted for interface compatibility;
            this implementation does not read it directly.
    """

    def __init__(
        self,
        env_params: Dict[str, Any],
        mdp_fn: Callable[..., Any],
        force_compute: bool = False,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        debug: bool = False,
    ) -> None:
        """env_params (dict): params for creation of an OvercookedEnv
        mdp_fn (callable function): a function that can be used to create mdp
        force_compute (bool): whether should re-compute MediumLevelActionManager although matching file is found
        mlam_params (dict): the parameters for mlam, the MediumLevelActionManager
        debug (bool): whether to display debugging information on init

        Args:
            env_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            mdp_fn (Callable[..., Any]): Callback implementing the named state-generation,
                search, metadata, or feature operation.
            force_compute (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``. Accepted for interface compatibility;
                this implementation does not read it directly.

        Returns:
            None: Initializes the instance in place.
        """
        assert callable(mdp_fn), "mdp generating function must be a callable function"
        env_params["mlam_params"] = mlam_params
        self.mdp_fn = mdp_fn
        self.env = OvercookedEnv(self.mdp_fn, **env_params)
        self.force_compute = force_compute

    @staticmethod
    def from_mdp_params_infinite(
        mdp_params: Dict[str, Any],
        env_params: Dict[str, Any],
        outer_shape: Optional[Tuple[int, int]] = None,
        mdp_params_schedule_fn: Optional[Callable[..., Any]] = None,
        force_compute: bool = False,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        debug: bool = False,
    ) -> AgentEvaluator:
        """mdp_params (dict): params for creation of an OvercookedGridworld instance through the `from_layout_name` method
        outer_shape: the outer shape of environment
        mdp_params_schedule_fn: the schedule for varying mdp params
        Information for the rest of params please refer to the __init__ method above

        Infinitely generate mdp using the naive mdp_fn

        Args:
            mdp_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            env_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            outer_shape (Optional[Tuple[int, int]]): Two-dimensional grid or image extent in the
                coordinate ordering used by this operation. Defaults to ``None``.
            mdp_params_schedule_fn (Optional[Callable[..., Any]]): Callback implementing the
                named state-generation, search, metadata, or feature operation. Defaults to
                ``None``.
            force_compute (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            AgentEvaluator: Evaluator configured with the supplied gridworld generator and
                rollout parameters.
        """
        assert outer_shape is not None, "outer_shape needs to be defined for variable mdp"
        assert "num_mdp" in env_params and np.isinf(env_params["num_mdp"]), (
            "num_mdp needs to be specified and infinite"
        )
        mdp_fn_naive = LayoutGenerator.mdp_gen_fn_from_dict(
            mdp_params, outer_shape, mdp_params_schedule_fn
        )
        return AgentEvaluator(env_params, mdp_fn_naive, force_compute, mlam_params, debug)

    @staticmethod
    def from_mdp_params_finite(
        mdp_params: Dict[str, Any],
        env_params: Dict[str, Any],
        outer_shape: Optional[Tuple[int, int]] = None,
        mdp_params_schedule_fn: Optional[Callable[..., Any]] = None,
        force_compute: bool = False,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        debug: bool = False,
    ) -> AgentEvaluator:
        """mdp_params (dict): params for creation of an OvercookedGridworld instance through the `from_layout_name` method
        outer_shape: the outer shape of environment
        mdp_params_schedule_fn: the schedule for varying mdp params
        Information for the rest of params please refer to the __init__ method above

        Generate a finite list of mdp (mdp_lst) using the naive mdp_fn, and then use the from_mdp_lst to generate
        the AgentEvaluator

        Args:
            mdp_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            env_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            outer_shape (Optional[Tuple[int, int]]): Two-dimensional grid or image extent in the
                coordinate ordering used by this operation. Defaults to ``None``.
            mdp_params_schedule_fn (Optional[Callable[..., Any]]): Callback implementing the
                named state-generation, search, metadata, or feature operation. Defaults to
                ``None``.
            force_compute (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            AgentEvaluator: Evaluator configured with the supplied gridworld generator and
                rollout parameters.
        """
        assert outer_shape is not None, "outer_shape needs to be defined for variable mdp"
        assert "num_mdp" in env_params and not np.isinf(env_params["num_mdp"]), (
            "num_mdp needs to be specified and finite"
        )
        mdp_fn_naive = LayoutGenerator.mdp_gen_fn_from_dict(
            mdp_params, outer_shape, mdp_params_schedule_fn
        )
        # finite mdp, random choice
        num_mdp = env_params["num_mdp"]
        assert type(num_mdp) == int and num_mdp > 0, "invalid number of mdp: " + str(num_mdp)
        mdp_lst = [mdp_fn_naive() for _ in range(num_mdp)]
        return AgentEvaluator.from_mdp_lst(
            mdp_lst=mdp_lst,
            env_params=env_params,
            force_compute=force_compute,
            mlam_params=mlam_params,
            debug=debug,
        )

    @staticmethod
    def from_mdp(
        mdp: OvercookedGridworld,
        env_params: Dict[str, Any],
        force_compute: bool = False,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        debug: bool = False,
    ) -> AgentEvaluator:
        """mdp (OvercookedGridworld): the mdp that we want the AgentEvaluator to always generate
        Information for the rest of params please refer to the __init__ method above

        Args:
            mdp (OvercookedGridworld): Gridworld transition model defining terrain,
                interactions, and rewards.
            env_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            force_compute (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            AgentEvaluator: Evaluator configured with the supplied gridworld generator and
                rollout parameters.
        """
        assert type(mdp) == OvercookedGridworld, "mdp must be a OvercookedGridworld object"
        mdp_fn = lambda _ignored: mdp
        return AgentEvaluator(env_params, mdp_fn, force_compute, mlam_params, debug)

    @staticmethod
    def from_layout_name(
        mdp_params: Dict[str, Any],
        env_params: Dict[str, Any],
        force_compute: bool = False,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        debug: bool = False,
    ) -> AgentEvaluator:
        """mdp_params (dict): params for creation of an OvercookedGridworld instance through the `from_layout_name` method
        Information for the rest of params please refer to the __init__ method above

        Args:
            mdp_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            env_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            force_compute (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            AgentEvaluator: Evaluator configured with the supplied gridworld generator and
                rollout parameters.
        """
        assert type(mdp_params) is dict and "layout_name" in mdp_params
        mdp = OvercookedGridworld.from_layout_name(**mdp_params)
        return AgentEvaluator.from_mdp(mdp, env_params, force_compute, mlam_params, debug)

    @staticmethod
    def from_mdp_lst(
        mdp_lst: Sequence[OvercookedGridworld],
        env_params: Dict[str, Any],
        sampling_freq: Optional[Sequence[float]] = None,
        force_compute: bool = False,
        mlam_params: Dict[str, Any] = NO_COUNTERS_PARAMS,
        debug: bool = False,
    ) -> AgentEvaluator:
        """mdp_lst (list): a list of mdp (OvercookedGridworld) we would like to
        sampling_freq (list): a list of number that signify the sampling frequency of each mdp in the mdp_lst
        Information for the rest of params please refer to the __init__ method above

        Args:
            mdp_lst (Sequence[OvercookedGridworld]): Gridworld instances from which the
                evaluator selects episode layouts.
            env_params (Dict[str, Any]): Named configuration values passed to the selected
                component; supported keys depend on that component.
            sampling_freq (Optional[Sequence[float]]): Nonnegative sampling weights for the
                available gridworld instances. Defaults to ``None``.
            force_compute (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            mlam_params (Dict[str, Any]): Planner or potential-function settings controlling
                valid goals and heuristic costs. Defaults to ``NO_COUNTERS_PARAMS``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            AgentEvaluator: Evaluator configured with the supplied gridworld generator and
                rollout parameters.
        """
        assert is_iterable(mdp_lst), "mdp_lst must be a list"
        assert all([type(mdp) == OvercookedGridworld for mdp in mdp_lst]), (
            "some mdps are not OvercookedGridworld objects"
        )

        if sampling_freq is None:
            sampling_freq = np.ones(len(mdp_lst)) / len(mdp_lst)

        mdp_fn = lambda _ignored: np.random.choice(mdp_lst, p=sampling_freq)
        return AgentEvaluator(env_params, mdp_fn, force_compute, mlam_params, debug)

    def evaluate_random_pair(
        self,
        num_games: int = 1,
        all_actions: bool = True,
        display: bool = False,
        native_eval: bool = False,
    ) -> Dict[str, Any]:
        """Create two random agents and evaluate them using the standard agent-pair rollout path.

        Args:
            num_games (int): Number of complete episodes collected for the evaluation. Defaults
                to ``1``.
            all_actions (bool): Whether random policies sample the full action vocabulary,
                including interaction. Defaults to ``True``.
            display (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            native_eval (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """
        agent_pair = AgentPair(
            RandomAgent(all_actions=all_actions),
            RandomAgent(all_actions=all_actions),
        )
        return self.evaluate_agent_pair(
            agent_pair,
            num_games=num_games,
            display=display,
            native_eval=native_eval,
        )

    def evaluate_human_model_pair(
        self, num_games: int = 1, display: bool = False, native_eval: bool = False
    ) -> Dict[str, Any]:
        """Create two greedy human-model agents sharing the environment planner and evaluate their
        rollouts.

        Args:
            num_games (int): Number of complete episodes collected for the evaluation. Defaults
                to ``1``.
            display (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            native_eval (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """
        a0 = GreedyHumanModel(self.env.mlam)
        a1 = GreedyHumanModel(self.env.mlam)
        agent_pair = AgentPair(a0, a1)
        return self.evaluate_agent_pair(
            agent_pair,
            num_games=num_games,
            display=display,
            native_eval=native_eval,
        )

    def evaluate_agent_pair(
        self,
        agent_pair: AgentPair,
        num_games: int,
        game_length: Optional[int] = None,
        start_state_fn: Optional[Callable[..., Any]] = None,
        metadata_fn: Optional[Callable[..., Any]] = None,
        metadata_info_fn: Optional[Callable[..., Any]] = None,
        display: bool = False,
        dir: Optional[str] = None,
        display_phi: bool = False,
        info: bool = True,
        native_eval: bool = False,
    ) -> Dict[str, Any]:
        """Collect trajectories for an agent pair with optional horizon, start-state, display, and
        metadata overrides.

        Native evaluation reuses the current environment; otherwise a horizon-configured
        environment is constructed for evaluation.

        Args:
            agent_pair (AgentPair): Two policies combined into a joint-action interface for the
                rollout.
            num_games (int): Number of complete episodes collected for the evaluation.
            game_length (Optional[int]): Maximum number of environment transitions recorded for
                one evaluated game. Defaults to ``None``.
            start_state_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            metadata_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            metadata_info_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            display (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            dir (Optional[str]): Directory or file path used to load or save the requested data.
                Defaults to ``None``.
            display_phi (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            info (bool): Whether to print planner, search, or rollout progress diagnostics.
                Defaults to ``True``.
            native_eval (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """
        # this index has to be 0 because the Agent_Evaluator only has 1 env initiated
        # if you would like to evaluate on a different env using rllib, please modifiy
        # rllib/ -> rllib.py -> get_rllib_eval_function -> _evaluate

        # native eval: using self.env in evaluation instead of creating a copy
        # this is particulally helpful with variable MDP, where we want to make sure
        # the mdp used in evaluation is the same as the native self.env.mdp
        if native_eval:
            return self.env.get_rollouts(
                agent_pair,
                num_games=num_games,
                display=display,
                dir=dir,
                display_phi=display_phi,
                info=info,
                metadata_fn=metadata_fn,
                metadata_info_fn=metadata_info_fn,
            )
        else:
            horizon_env = self.env.copy()
            horizon_env.horizon = self.env.horizon if game_length is None else game_length
            horizon_env.start_state_fn = (
                self.env.start_state_fn if start_state_fn is None else start_state_fn
            )
            horizon_env.reset()
            return horizon_env.get_rollouts(
                agent_pair,
                num_games=num_games,
                display=display,
                dir=dir,
                display_phi=display_phi,
                info=info,
                metadata_fn=metadata_fn,
                metadata_info_fn=metadata_info_fn,
            )

    def get_agent_pair_trajs(
        self,
        a0: Agent,
        a1: Optional[Agent] = None,
        num_games: int = 100,
        game_length: Optional[int] = None,
        start_state_fn: Optional[Callable[..., Any]] = None,
        display: bool = False,
        info: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate agent pair on both indices, and return trajectories by index

        Args:
            a0 (Agent): Policy controlling player zero or player one in the evaluated pair.
            a1 (Optional[Agent]): Policy controlling player zero or player one in the evaluated
                pair. Defaults to ``None``.
            num_games (int): Number of complete episodes collected for the evaluation. Defaults
                to ``100``.
            game_length (Optional[int]): Maximum number of environment transitions recorded for
                one evaluated game. Defaults to ``None``.
            start_state_fn (Optional[Callable[..., Any]]): Callback implementing the named
                state-generation, search, metadata, or feature operation. Defaults to ``None``.
            display (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.
            info (bool): Whether to print planner, search, or rollout progress diagnostics.
                Defaults to ``True``.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """
        if a1 is None:
            ap = AgentPair(a0, a0, allow_duplicate_agents=True)
            trajs_0 = trajs_1 = self.evaluate_agent_pair(
                ap,
                num_games=num_games,
                game_length=game_length,
                start_state_fn=start_state_fn,
                display=display,
                info=info,
            )
        else:
            trajs_0 = self.evaluate_agent_pair(
                AgentPair(a0, a1),
                num_games=num_games,
                game_length=game_length,
                start_state_fn=start_state_fn,
                display=display,
                info=info,
            )
            trajs_1 = self.evaluate_agent_pair(
                AgentPair(a1, a0),
                num_games=num_games,
                game_length=game_length,
                start_state_fn=start_state_fn,
                display=display,
                info=info,
            )
        return trajs_0, trajs_1

    @staticmethod
    def check_trajectories(
        trajectories: Dict[str, Any], from_json: bool = False, **kwargs: Any
    ) -> None:
        """Check structure and replay the recorded fixed-grid episodes.

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.
            from_json (bool): Whether trajectory objects must be reconstructed from their JSON
                representation. Defaults to ``False``.
            kwargs: Set verbose=False to suppress messages for variable layouts.

        Returns:
            None. No training policy is invoked during replay.

        Raises:
            AssertionError: The trajectory field set is invalid.
            ValueError: An episode or transition disagrees with the recorded grid.
        """
        if not from_json:
            AgentEvaluator._check_standard_traj_keys(set(trajectories.keys()))
        AgentEvaluator._check_right_types(trajectories)
        AgentEvaluator._check_trajectories_dynamics(
            trajectories,
            verbose=kwargs.get("verbose", True),
        )

    @staticmethod
    def _check_standard_traj_keys(traj_keys_set: Set[str]) -> None:
        """Assert that a trajectory dictionary has exactly the canonical field names.

        Args:
            traj_keys_set (Set[str]): Required trajectory dictionary keys checked before replay
                or aggregation.

        Returns:
            None: No value is returned.
        """
        default_traj_keys = DEFAULT_TRAJ_KEYS
        assert traj_keys_set == set(default_traj_keys), (
            "Keys of traj dict did not match standard form.\nMissing keys: {}\nAdditional keys: {}".format(
                [k for k in default_traj_keys if k not in traj_keys_set],
                [k for k in traj_keys_set if k not in default_traj_keys],
            )
        )

    @staticmethod
    def _check_right_types(trajectories: Dict[str, Any]) -> None:
        """Validate stored state, joint-action, MDP-parameter, and environment-parameter types.

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.

        Returns:
            None. JSON may omit the diagnostics and metadata fields.

        Raises:
            ValueError: Episode counts or stored object types are inconsistent.
        """
        count = len(trajectories["ep_lengths"])
        fields = DEFAULT_TRAJ_KEYS - {"ep_infos", "metadatas"}
        if "ep_infos" in trajectories:
            fields.add("ep_infos")
        for key in fields:
            if len(trajectories[key]) != count:
                raise ValueError(f"Inconsistent number of episodes in {key}")
        for key, values in trajectories.get("metadatas", {}).items():
            if len(values) != count:
                raise ValueError(f"Inconsistent number of episodes in metadata {key}")
        for idx in range(count):
            states = trajectories["ep_states"][idx]
            actions = trajectories["ep_actions"][idx]
            mdp_params, env_params = (
                trajectories["mdp_params"][idx],
                trajectories["env_params"][idx],
            )
            if not all(isinstance(action, tuple) for action in actions):
                raise ValueError(f"Invalid joint actions for episode {idx}")
            if not all(isinstance(state, OvercookedState) for state in states):
                raise ValueError(f"Invalid states for episode {idx}")
            if not isinstance(mdp_params, dict) or not isinstance(env_params, dict):
                raise ValueError(f"Invalid environment parameters for episode {idx}")

    @staticmethod
    def _check_trajectories_dynamics(trajectories: Dict[str, Any], verbose: bool = True) -> None:
        """Replay recorded transitions with each episode's own grid settings.

        Args:
            trajectories: State, action, reward and ending rows grouped by episode.
            verbose: Report when variable-grid collection prevents a fixed-grid check.

        Returns:
            None. Recorded states and random start callbacks are left untouched.

        Raises:
            ValueError: A row is misaligned or disagrees with the simulator.
        """
        for idx, params in enumerate(trajectories["env_params"]):
            if params["num_mdp"] > 1:
                if verbose:
                    print(f"Skipping variable-grid trajectory {idx}")
                continue
            states = trajectories["ep_states"][idx]
            actions = trajectories["ep_actions"][idx]
            rewards = trajectories["ep_rewards"][idx]
            dones = trajectories["ep_dones"][idx]
            length = int(trajectories["ep_lengths"][idx])
            if not (
                length > 0
                and len(states) in (length, length + 1)
                and len(states) == len(actions) == len(rewards) == len(dones)
            ):
                raise ValueError(f"Misaligned rows in episode {idx}")

            # An optional final observation has no action. Without it the last
            # reward and ending still belong to a real step and must be checked.
            grid = AgentEvaluator._trajectory_grid(trajectories["mdp_params"][idx])
            env = OvercookedEnv.from_mdp(grid, horizon=params["horizon"], info_level=0)
            env.state = states[0]
            for step in range(length):
                state, reward, terminated, truncated, _ = env.step(actions[step])
                where = f"episode {idx}, step {step}"
                if step + 1 < len(states) and state != states[step + 1]:
                    raise ValueError(f"Unexpected successor state at {where}")
                if reward != rewards[step]:
                    raise ValueError(f"Unexpected reward at {where}")
                done = terminated or truncated
                if done != dones[step] or done != (step == length - 1):
                    raise ValueError(f"Unexpected ending at {where}")
            if len(states) > length and (
                actions[length] != (None,) * grid.num_players
                or rewards[length] != 0
                or not dones[length]
            ):
                raise ValueError(f"Invalid terminal observation in episode {idx}")
            if not np.isclose(sum(rewards[:length]), trajectories["ep_returns"][idx]):
                raise ValueError(f"Inconsistent total reward in episode {idx}")

    @staticmethod
    def _trajectory_grid(params: Dict[str, Any]) -> OvercookedGridworld:
        """Reconstruct a recorded grid without changing the caller's recipe defaults.

        Args:
            params: Layout parameters captured during collection.

        Returns:
            A grid using the recorded terrain, players and recipes. A named
            layout reference alone is resolved through the layout registry.
        """
        # A generated grid's name can contain a literal map and has no layout
        # file. The recorded constructor arguments also preserve local overrides.
        options = copy.deepcopy(params)
        if "terrain" in options:
            return copy_context().run(OvercookedGridworld, **options)
        return copy_context().run(OvercookedGridworld.from_layout_name, **options)

    @staticmethod
    def get_mdps_and_envs_from_trajectories(
        trajectories: Dict[str, Any],
    ) -> Tuple[List[OvercookedGridworld], List[OvercookedEnv]]:
        """Reconstruct an MDP and environment from the saved parameters for each episode.

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.

        Returns:
            The grids and corresponding fixed-layout environments in episode order.
        """
        mdps, envs = [], []
        for idx in range(len(trajectories["ep_lengths"])):
            mdp = AgentEvaluator._trajectory_grid(trajectories["mdp_params"][idx])
            env_params = copy.deepcopy(trajectories["env_params"][idx])
            # Each record describes the specific grid drawn for that episode.
            env_params["num_mdp"] = 1
            env = OvercookedEnv.from_mdp(mdp, **env_params)
            mdps.append(mdp)
            envs.append(env)
        return mdps, envs

    ### I/O METHODS ###

    @staticmethod
    def save_trajectories(trajectories: Dict[str, Any], filename: str) -> None:
        """Validate trajectories and serialize them to a pickle file.

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.
            filename (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.

        Returns:
            None. The validated trajectories are written to the specified file.

        Raises:
            ValueError: Stored transitions or episode counts are inconsistent.
        """
        AgentEvaluator.check_trajectories(trajectories)
        if any(params["start_state_fn"] is not None for params in trajectories["env_params"]):
            print(
                "Saving trajectories with a custom start state. This can currently "
                "cause things to break when loading in the trajectories."
            )
        save_pickle(trajectories, filename)

    @staticmethod
    def load_trajectories(filename: str) -> Dict[str, Any]:
        """Load pickled trajectories and validate their format and dynamics.

        Args:
            filename (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """
        trajs = load_pickle(filename)
        AgentEvaluator.check_trajectories(trajs)
        return trajs

    @staticmethod
    def save_traj_as_json(trajectory: Dict[str, Any], filename: str) -> None:
        """Validate a batch of episodes and export its compact JSON representation.

        Args:
            trajectory (Dict[str, Any]): Aligned trajectory fields containing recorded states,
                actions, rewards, and metadata.
            filename (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.

        Returns:
            None. The JSON file retains per-step rewards and episode totals.

        Raises:
            ValueError: Stored transitions or episode counts are inconsistent.
        """
        AgentEvaluator.check_trajectories(trajectory)
        trajectory = AgentEvaluator.make_trajectories_json_serializable(trajectory)
        save_as_json(trajectory, filename)

    @staticmethod
    def make_trajectories_json_serializable(trajectories: Dict[str, Any]) -> Dict[str, Any]:
        """Convert rollout arrays to the simulator's JSON trajectory format.

        Args:
            trajectories: Complete rollout dictionary with one row per episode.

        Returns:
            State records and native numeric lists. The compact JSON format
            omits per-step diagnostics and arbitrary callback metadata.
        """
        return {
            "ep_states": [
                [state.to_dict() for state in episode] for episode in trajectories["ep_states"]
            ],
            "ep_actions": [list(row) for row in trajectories["ep_actions"]],
            "ep_rewards": [
                np.asarray(row, dtype=float).tolist() for row in trajectories["ep_rewards"]
            ],
            "ep_dones": [
                np.asarray(row, dtype=bool).tolist() for row in trajectories["ep_dones"]
            ],
            "ep_returns": [float(value) for value in trajectories["ep_returns"]],
            "ep_lengths": [int(value) for value in trajectories["ep_lengths"]],
            "mdp_params": copy.deepcopy(list(trajectories["mdp_params"])),
            "env_params": copy.deepcopy(list(trajectories["env_params"])),
        }

    @staticmethod
    def load_traj_from_json(filename: str) -> Dict[str, Any]:
        """Load JSON trajectories and reconstruct Overcooked states and tuple-valued joint actions.

        Args:
            filename (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """
        traj_dict = load_from_json(filename)
        # A saved state contains ingredients and timers, while its reward
        # schedule and capacity belong to the episode's grid.
        for idx, records in enumerate(traj_dict["ep_states"]):
            grid = AgentEvaluator._trajectory_grid(traj_dict["mdp_params"][idx])
            traj_dict["ep_states"][idx] = [
                OvercookedState.from_dict(record, book=grid.recipe_book) for record in records
            ]
        traj_dict["ep_actions"] = [
            [tuple(tuple(a) if type(a) is list else a for a in j_a) for j_a in ep_acts]
            for ep_acts in traj_dict["ep_actions"]
        ]
        AgentEvaluator.check_trajectories(traj_dict, from_json=True)
        return traj_dict

    ############################
    # TRAJ MANIPULATION UTILS #
    ############################
    # TODO: add more documentation!

    @staticmethod
    def merge_trajs(trajs_n: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Takes in multiple trajectory objects and appends all the information into one trajectory object

        [trajs0, trajs1] -> trajs

        Args:
            trajs_n (Sequence[Dict[str, Any]]): Trajectory dictionaries to concatenate along
                their episode axis.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """
        metadatas_merged = merge_dictionaries([trajs["metadatas"] for trajs in trajs_n])
        merged_trajs = merge_dictionaries(trajs_n)
        merged_trajs["metadatas"] = metadatas_merged
        return merged_trajs

    @staticmethod
    def remove_traj_idx(trajs: Dict[str, Any], idx: int) -> Dict[str, Any]:
        """Remove an episode from trajectory fields and metadata in place, returning the removed
        records.

        Args:
            trajs (Dict[str, Any]): Trajectory dictionary containing aligned state, action,
                reward, length, and metadata collections.
            idx (int): Zero-based entry or graph-node index in the corresponding collection.

        Returns:
            Removed episode fields with the leading episode axis intact.

        Raises:
            IndexError: The index is missing from any field. The batch is
                updated in place only after all fields have been selected.
        """
        # Stage both parts in temporary mappings. An invalid index or
        # inconsistent metadata must leave the entire input untouched.
        fields = {key: value for key, value in trajs.items() if key != "metadatas"}
        removed = rm_idx_from_dict(fields, idx)
        if "metadatas" in trajs:
            metadata = dict(trajs["metadatas"])
            removed["metadatas"] = rm_idx_from_dict(metadata, idx)
            fields["metadatas"] = metadata
        trajs.update(fields)
        return removed

    @staticmethod
    def take_traj_indices(trajs: Dict[str, Any], indices: Sequence[int]) -> Dict[str, Any]:
        """Return an episode subset with aligned metadata without removing records from the input.

        Args:
            trajs (Dict[str, Any]): Trajectory dictionary containing aligned state, action,
                reward, length, and metadata collections.
            indices (Sequence[int]): Indices selecting entries in the corresponding trajectory,
                action, or value collection.

        Returns:
            A new episode batch retaining any nested timestep or player axes.

        Raises:
            IndexError: A requested episode is missing from an input field.
        """
        subset_trajs = take_indexes_from_dict(trajs, indices, keys_to_ignore=["metadatas"])
        if "metadatas" in trajs:
            subset_trajs["metadatas"] = take_indexes_from_dict(trajs["metadatas"], indices)
        return subset_trajs

    @staticmethod
    def add_metadata_to_traj(
        trajs: Dict[str, Any], metadata_fn: Callable[..., Any], input_keys: Sequence[str]
    ) -> Dict[str, Any]:
        """Add an additional metadata entry to the trajectory, based on manipulating
        the trajectory `input_keys` values

        Args:
            trajs (Dict[str, Any]): Trajectory dictionary containing aligned state, action,
                reward, length, and metadata collections.
            metadata_fn (Callable[..., Any]): Callback implementing the named state-generation,
                search, metadata, or feature operation.
            input_keys (Sequence[str]): Dictionary field names to select, validate, or exclude
                from the operation.

        Returns:
            Dict[str, Any]: Trajectory dictionary containing aligned state, action, reward,
                length, and metadata collections.
        """
        metadata_fn_input = [trajs[k] for k in input_keys]
        metadata_key, metadata_data = metadata_fn(metadata_fn_input)
        assert metadata_key not in trajs["metadatas"].keys()
        trajs["metadatas"][metadata_key] = metadata_data
        return trajs

    @staticmethod
    def add_observations_to_trajs_in_metadata(
        trajs: Dict[str, Any], encoding_fn: Callable[..., Any]
    ) -> Dict[str, Any]:
        """Adds processed observations (for both agent indices) in the metadatas

        Args:
            trajs (Dict[str, Any]): Trajectory dictionary containing aligned state, action,
                reward, length, and metadata collections.
            encoding_fn (Callable[..., Any]): Callback implementing the named state-generation,
                search, metadata, or feature operation. Accepted for interface compatibility;
                this implementation does not read it directly.

        Returns:
            Dict[str, Any]: Trajectory dictionary with aligned episodes, states, actions,
                rewards, lengths, and metadata.
        """

        def metadata_fn(data: Any) -> Tuple[str, List[Any]]:
            """Encode every recorded state and return the metadata key and per-episode observation
            sequences.

            Args:
                data (Any): Serialized payload, image data, or trajectory mapping accepted by this
                    utility; the caller determines its concrete schema.

            Returns:
                Tuple[str, List[Any]]: Tuple containing ``'ep_obs_for_both_agents'``,
                    ``obs_metadata`` in that order.
            """
            traj_ep_states = data[0]
            obs_metadata = []
            for one_traj_states in traj_ep_states:
                obs_metadata.append([encoding_fn(s) for s in one_traj_states])
            return "ep_obs_for_both_agents", obs_metadata

        return AgentEvaluator.add_metadata_to_traj(trajs, metadata_fn, ["ep_states"])

    # EVENTS VISUALIZATION METHODS #

    @staticmethod
    def events_visualization(trajs: Dict[str, Any], traj_index: int) -> None:
        """Reserve the event-visualization extension hook; it currently performs no work.

        Args:
            trajs (Dict[str, Any]): Trajectory dictionary containing aligned state, action,
                reward, length, and metadata collections. Accepted for interface compatibility;
                this implementation does not read it directly.
            traj_index (int): Index of the recorded episode to inspect or render. Accepted for
                interface compatibility; this implementation does not read it directly.

        Returns:
            None: No value is returned.
        """
        # TODO
        pass
