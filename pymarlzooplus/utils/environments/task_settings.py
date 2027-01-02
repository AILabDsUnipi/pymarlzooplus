from __future__ import annotations

import json
import re
from ast import literal_eval
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pymarlzooplus.utils.environments.foraging import validate_food_capacity

BackendOptions = Union[str, Dict[str, Any], List[Any], Tuple[Any, ...]]

# These parallel games give every player a copy of the same score. Keep the
# runner's reduction and the units recorded in model and replay files in sync.
PETTINGZOO_SHARED_SCORE_TASKS = (
    "pistonball_v6",
    "cooperative_pong_v5",
    "entombed_cooperative_v3",
)

# Share these IDs with Gymnasium registration so grid validation can identify
# opposing roles without importing a simulator or constructing a particle world.
MPE_OPPOSING_SCENARIOS = {
    "simple_adversary": "SimpleAdversary-v0",
    "simple_crypto": "SimpleCrypto-v0",
    "simple_push": "SimplePush-v0",
    "simple_tag": "SimpleTag-v0",
    "simple_world_comm": "SimpleWorldComm-v0",
    "sparse_predator_prey": "SparsePredatorPrey-v0",
}

# The same mapping drives registration, reward validation and UPDeT.
# Numbered teams also have constructor options supplied by their registration.
MPE_SCENARIOS = {
    "multi_speaker_listener": "MultiSpeakerListener-v0",
    **MPE_OPPOSING_SCENARIOS,
    "cooperative_predator_prey": "CooperativePredatorPrey-v0",
    "simple_reference": "SimpleReference-v0",
    "simple_speaker_listener": "SimpleSpeakerListener-v0",
    "simple_spread": "SimpleSpread-v0",
    "climbing_spread": "ClimbingSpread-v0",
}

# Workers may add a live Gymnasium space. It belongs to the running encoder,
# alongside rendering and execution choices that do not define a transition.
_EXECUTION_OPTIONS = {
    "seed",
    "render",
    "render_mode",
    "image_encoder_batch_size",
    "image_encoder_use_cuda",
    "centralized_image_encoding",
    "given_observation_space",
}


def validate_capture_probabilities(
    target_flick_prob: float,
    agent_trans_noise: float,
    tgt_trans_noise: float,
) -> None:
    """Check Capture Target randomness before any simulator state can change.

    Args:
        target_flick_prob: Per-agent probability of hiding the target.
        agent_trans_noise: Probability of an unintended lateral agent move.
        tgt_trans_noise: Probability of an unintended lateral target move.

    Returns:
        None. Zero and one are valid for all three settings.

    Raises:
        ValueError: A probability is boolean, nonnumeric or outside [0, 1].
    """
    for field, value in (
        ("target_flick_prob", target_flick_prob),
        ("agent_trans_noise", agent_trans_noise),
        ("tgt_trans_noise", tgt_trans_noise),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"env_args.{field} must be a number in [0, 1]")


def mpe_scenario(key: str, options: Dict[str, Any]) -> Optional[str]:
    """Resolve the particle scenario used by Gymma and observation layouts.

    Args:
        key: Gymma task ID, optionally including the full registration module.
        options: Simulator arguments that may override the registered scenario.

    Returns:
        The scenario module name for a bundled ID or explicit factory
        override. Unrelated registrations return None.
    """
    if not isinstance(key, str) or "mpe" not in key:
        return None
    if "scenario_name" in options:
        # Explicit factory arguments override the registration. The loader
        # uses the final path component, including for unregistered scenarios.
        return Path(options["scenario_name"]).name

    # Gymma accepts both short and qualified module prefixes. Gymnasium
    # resolves an unversioned name to its latest registered version.
    task = key.split(":", 2)[1] if ":" in key else key
    if re.fullmatch(r"SimpleSpread-[0-9]+(?:-v0)?", task):
        return "simple_spread"
    if re.fullmatch(r"DoubleSpread-[0-9]+ag(?:-v0)?", task):
        return "simple_doublespread"
    for scenario, registered in MPE_SCENARIOS.items():
        if task == registered or f"{task}-v0" == registered:
            return scenario
    return None


def mpe_team_score_units(scenario: Optional[str], options: Dict[str, Any]) -> Optional[str]:
    """Resolve which rewards contribute to a built-in particle task's Gymma score.

    Args:
        scenario: Effective scenario after applying registration overrides.
        options: Simulator arguments, possibly including a custom reward callback.

    Returns:
        The units of a global callback, "team_total" for a sum of individual
        payoffs, "pair" for one score per speaker-listener pair, or None for
        normal vector reduction. Replacement callbacks keep the native contract.
    """
    if "reward_callback" in options:
        return None
    if scenario == "simple_doublespread":
        return "occupancy_count"
    if scenario == "simple_speaker_listener":
        return "negative_squared_distance"
    if scenario in ("climbing_spread", "simple_spread", "simple_reference"):
        return "team_total"
    if scenario == "multi_speaker_listener":
        return "pair"
    return None


def mpe_has_opposing_roles(env_args: Dict[str, Any]) -> bool:
    """Identify particle tasks where one reward combines opposing objectives.

    Args:
        env_args: Gymma settings including the key and any scenario override.

    Returns:
        True when the effective scenario contains opposing sides.
    """
    scenario = mpe_scenario(env_args["key"], env_args)
    return scenario in MPE_OPPOSING_SCENARIOS


def mpe_scenario_options(
    scenario: Optional[str],
    exclude_self_collisions: bool,
    food_proximity: bool,
    linear_cutoff: bool = False,
    require_overlap: bool = False,
    unique_agents: bool = False,
    avoid_initial_capture: bool = False,
    prefer_shared: bool = False,
    avoid_initial_bonus: bool = False,
    *,
    double_start: bool = False,
    climbing_start: bool = False,
    adversary_start: bool = False,
    tag_start: bool = False,
    world_comm_start: bool = False,
    sparse_capture: bool = False,
) -> Dict[str, bool]:
    """Validate and forward the selected scenario's reward and reset options.

    Args:
        scenario: Effective particle module name, or None for unrelated tasks.
        exclude_self_collisions: Omit SimpleSpread's own-agent collision penalty.
        food_proximity: Subtract the nearest food distance term in SimpleWorldComm.
        linear_cutoff: Apply the MultiSpeakerListener goal radius in distance units.
        require_overlap: Use the sum of radii for ClimbingSpread occupancy.
        unique_agents: Count each agent on at most one DoubleSpread landmark.
        avoid_initial_capture: Redraw captured starts in CooperativePredatorPrey.
        prefer_shared: Prioritize the best shared landmark in ClimbingSpread.
        avoid_initial_bonus: Redraw MultiSpeakerListener starts with a goal bonus.
        double_start: Redraw positive DoubleSpread occupancy scores.
        climbing_start: Redraw positive ClimbingSpread team totals.
        adversary_start: Redraw positive combined SimpleAdversary scores.
        tag_start: Redraw positive combined SimpleTag scores.
        world_comm_start: Redraw positive combined SimpleWorldComm scores.
        sparse_capture: Redraw already-captured SparsePredatorPrey starts.

    Returns:
        Keyword arguments for the selected scenario. With all defaults this
        is empty, so other Gymnasium backends receive no particle options.

    Raises:
        ValueError: A choice is not a boolean or does not apply to this task.
    """
    enabled = {}
    for name, value, required in (
        ("mpe_spread_exclude_self_collisions", exclude_self_collisions, "simple_spread"),
        ("mpe_world_comm_food_proximity", food_proximity, "simple_world_comm"),
        ("mpe_multi_speaker_listener_linear_cutoff", linear_cutoff, "multi_speaker_listener"),
        (
            "mpe_multi_speaker_listener_avoid_initial_bonus",
            avoid_initial_bonus,
            "multi_speaker_listener",
        ),
        ("mpe_climbing_spread_require_overlap", require_overlap, "climbing_spread"),
        ("mpe_climbing_spread_prefer_shared", prefer_shared, "climbing_spread"),
        ("mpe_double_spread_unique_agents", unique_agents, "simple_doublespread"),
        ("mpe_double_spread_avoid_positive_start", double_start, "simple_doublespread"),
        ("mpe_climbing_spread_avoid_positive_start", climbing_start, "climbing_spread"),
        ("mpe_simple_adversary_avoid_positive_start", adversary_start, "simple_adversary"),
        ("mpe_simple_tag_avoid_positive_start", tag_start, "simple_tag"),
        ("mpe_world_comm_avoid_positive_start", world_comm_start, "simple_world_comm"),
        ("mpe_sparse_predator_prey_avoid_initial_capture", sparse_capture, "sparse_predator_prey"),
        (
            "mpe_predator_prey_avoid_initial_capture",
            avoid_initial_capture,
            "cooperative_predator_prey",
        ),
    ):
        if type(value) is not bool:
            raise ValueError(f"env_args.{name} must be a boolean")
        if value:
            if scenario != required:
                raise ValueError(
                    f"env_args.{name}=True requires {required}. "
                    "Check env_args.key and any scenario_name override."
                )
            enabled[name] = True
    return enabled


# Preserve the original entry point for callers validating only reward rules.
mpe_reward_options = mpe_scenario_options


def validate_gymma_reward_scalarisation(mode: str) -> None:
    """Validate how Gymma converts a vector of rewards to a single team reward.

    Args:
        mode: The configured reduction shared by collection and evaluation.

    Returns:
        None. Validation leaves the supplied setting unchanged.

    Raises:
        ValueError: The setting is neither the sum nor the arithmetic mean.
    """
    if not isinstance(mode, str) or mode not in ("sum", "mean"):
        raise ValueError("env_args.reward_scalarisation must be 'sum' or 'mean'")


def validate_lbf_action_mask(key: str, mode: str) -> None:
    """Validate Gymma's LBF action availability before launching workers.

    Args:
        key: Gymma task ID including its registration module.
        mode: "all" offers every command. "native" reads per-player LBF legality.

    Returns:
        None. The default is also valid for Gymma tasks outside LBF.

    Raises:
        ValueError: The mode is unknown or native masking lacks an LBF backend.
    """
    if not isinstance(mode, str) or mode not in ("all", "native"):
        raise ValueError("env_args.lbf_action_mask must be 'all' or 'native'")
    if mode == "native" and not (
        isinstance(key, str)
        and key.startswith("lbforaging:Foraging-")
        and key.endswith(("-v2", "-v3"))
    ):
        raise ValueError("env_args.lbf_action_mask='native' requires LBF v2 or v3")


def validate_lbf_food_placement(key: str, mode: str, options: Dict[str, Any]) -> None:
    """Check the food count rule before starting a Gymma task or search.

    Args:
        key: Module-prefixed task identifier for the selected backend.
        mode: "native" accepts the released count. "exact" retries shortfalls.
        options: Simulator arguments that may override dimensions in the ID.

    Returns:
        None. Grid and vector names encode the same board constraints.

    Raises:
        ValueError: Unknown mode, exact placement outside LBF v2/v3 or an
            impossible request in the registered catalog.
    """
    if not isinstance(mode, str) or mode not in ("native", "exact"):
        raise ValueError("env_args.lbf_food_placement must be 'native' or 'exact'")
    if mode == "native":
        return
    if not (
        isinstance(key, str)
        and key.startswith("lbforaging:Foraging-")
        and key.endswith(("-v2", "-v3"))
    ):
        raise ValueError("env_args.lbf_food_placement='exact' requires LBF v2 or v3")

    # Catch impossible grid-search combinations without importing Gymnasium.
    # Gymma also validates the actual backend, including custom registrations.
    match = re.search(r"-(\d+)x(\d+)-(\d+)p-(\d+)f-", key)
    if match:
        rows, cols, players, foods = map(int, match.groups())
        validate_food_capacity(
            options.get("field_size", (rows, cols)),
            options.get("players", players),
            options.get("max_num_food", foods),
        )


def validate_lbf_v3_loading(key: str, mode: str, options: Dict[str, Any]) -> None:
    """Validate the loading rule before starting cooperative LBF v3 workers.

    Args:
        key: Module-prefixed Gymma identifier.
        mode: "native" uses the simulator's rule. "joint" also requires
            two simultaneous loaders for each cooperative v3 pickup.
        options: Explicit simulator settings overriding the task defaults.

    Returns:
        None. The native setting leaves every other backend unchanged.

    Raises:
        ValueError: Unknown mode or joint loading outside a cooperative
            LBF v3 task with at least two players.
    """
    if not isinstance(mode, str) or mode not in ("native", "joint"):
        raise ValueError("env_args.lbf_v3_loading must be 'native' or 'joint'")
    if mode == "native":
        return
    if not (
        isinstance(key, str)
        and key.startswith("lbforaging:Foraging-")
        and key.endswith("-v3")
        and options.get("force_coop", key.endswith("-coop-v3"))
    ):
        raise ValueError("env_args.lbf_v3_loading='joint' requires cooperative LBF v3")
    # All registered cooperative tasks have at least two players. A direct
    # override can remove the only partner and make every pickup impossible.
    if "players" in options:
        players = options["players"]
        if not isinstance(players, Integral) or players < 2:
            raise ValueError("env_args.lbf_v3_loading='joint' requires at least two players")


def validate_rware_request_replacement(key: str, mode: str) -> None:
    """Validate how Gymma replenishes a delivered shelf request.

    Args:
        key: Registered Gymma task including its module prefix.
        mode: "off_goal" excludes all delivery bays. "original" permits
            every unrequested shelf, including those still on a goal.

    Returns:
        None. The default has no effect outside RWARE.

    Raises:
        ValueError: The mode is unknown or a non-RWARE task requests a change.
    """
    if not isinstance(mode, str) or mode not in ("off_goal", "original"):
        raise ValueError("env_args.rware_request_replacement must be 'off_goal' or 'original'")
    if mode == "original" and not (
        isinstance(key, str)
        and key.startswith("rware:rware-")
        and key.endswith(("-v1", "-v2"))
    ):
        raise ValueError("env_args.rware_request_replacement='original' requires RWARE v1 or v2")


def warehouse_default_requests(
    requested: int,
    shelf_rows: int,
    shelf_columns: int,
    column_height: int,
) -> int:
    """Keep automatic RWARE difficulty settings playable on generated layouts.

    Args:
        requested: Robot count scaled by difficulty and rounded down.
        shelf_rows: Number of rows of storage blocks in the map.
        shelf_columns: Odd number of storage blocks across each row.
        column_height: Shelf cells along one side of each block.

    Returns:
        A positive request count leaving one spare per delivery bay on the
        registered maps. Explicit queue sizes and text maps bypass this rule.

    Raises:
        ValueError: A custom block layout cannot support even one replacement.
    """
    # Both versions place two columns of shelves in each storage block.
    # The lower middle block is an empty access lane for the two goals.
    # A tiny map has 2 * 8 * (1 * 3 - 1) = 32 shelves. Requesting more
    # fails at reset. Requesting exactly 32 leaves an empty candidate set
    # at the first delivery. Reserve enough to replenish both bays together.
    shelves = 2 * column_height * (shelf_rows * shelf_columns - 1)
    if shelves < 2:
        raise ValueError("RWARE requires at least two shelves to replenish a request")
    return max(1, min(requested, shelves - 2))


def warehouse_observation_options(task: str, options: Dict[str, Any]) -> Dict[str, Any]:
    """Describe the observation format shared by both warehouse simulators.

    Args:
        task: RWARE task ID without the module prefix.
        options: Simulator arguments. Direct callers may supply native enums
            for the observation type and for each ordered image channel.

    Returns:
        A fresh mapping with stable names for checkpoint JSON and UPDeT.
        Spatial IDs imply the released channel order and reference frame
        unless explicitly overridden. Ordinary vector defaults need no keys.
    """
    default = None
    if task.startswith("rware-imgdict-"):
        default = "IMAGE_DICT"
    elif task.startswith("rware-img-"):
        default = "IMAGE"
    kind = options.get("observation_type", default)
    if isinstance(kind, Enum):
        kind = kind.name

    # Both versions flatten in channel order. Swapping channels or changing
    # the reference frame keeps the exact same input and projection shapes.
    view: Dict[str, Any] = {}
    if kind is not None:
        view["observation_type"] = kind
    spatial = kind in ("IMAGE", "IMAGE_DICT")
    if spatial or "image_observation_layers" in options:
        layers = options.get(
            "image_observation_layers",
            ("SHELVES", "REQUESTS", "AGENTS", "GOALS", "ACCESSIBLE"),
        )
        view["image_observation_layers"] = [
            layer.name if isinstance(layer, Enum) else layer for layer in layers
        ]
    if spatial:
        view["image_observation_directional"] = options.get(
            "image_observation_directional",
            "-Nd-" not in task,
        )
    return view


def validate_gymma_msg_bits(
    key: str,
    msg_bits: int,
    options: Optional[Dict[str, Any]] = None,
) -> None:
    """Validate the RWARE communication channel before opening the simulator.

    Args:
        key: Gymma task ID, optionally prefixed by its registration module.
        msg_bits: Binary digits chosen by each robot on each step. Zero
            leaves the five physical actions unchanged and is valid for all tasks.
        options: Gymma arguments. An explicit observation_type (a name or a
            native enum) overrides the default implied by the registered ID.

    Returns:
        None. Validation does not allocate the exponentially large action space.

    Raises:
        ValueError: The bit count is invalid, the action indices would overflow
            or the task does not expose local robot messages.
    """
    # Gymnasium Discrete and replay indices use signed int64. Five commands
    # times 2**60 still fits. Check before shifting, even for huge grid values.
    if type(msg_bits) is not int or not 0 <= msg_bits <= 60:
        raise ValueError("env_args.msg_bits must be an integer from 0 to 60")
    if not msg_bits:
        return
    task = key.rsplit(":", 1)[-1] if isinstance(key, str) else ""
    if not task.startswith("rware-"):
        raise ValueError("Positive env_args.msg_bits requires an RWARE task")
    # A spatial ID can be opened as a vector and a regular ID can emit
    # images. Follow the same precedence as the simulator and UPDeT.
    # Neither image format has a channel for a neighbor's message.
    view = warehouse_observation_options(task, options or {})
    if view.get("observation_type") in ("IMAGE", "IMAGE_DICT"):
        raise ValueError("env_args.msg_bits requires RWARE vector or dictionary observations")


def pettingzoo_options(
    options: BackendOptions,
    max_cycles: Optional[int],
    render_mode: Optional[str],
) -> Dict[str, Any]:
    """Resolve the backend settings seen by both the simulator and checkpoints.

    Args:
        options: Literal text, a dictionary, a name/value pair or a sequence of pairs.
        max_cycles: Wrapper horizon overriding any nested backend setting when supplied.
        render_mode: Wrapper display mode overriding any nested value when supplied.

    Returns:
        A fresh mapping from keyword names to simulator-specific values.

    Raises:
        ValueError: The input cannot be parsed as literal options with string names.
    """
    # Sacred may turn a dotted override into lists while leaving the very
    # same value as text in a nested configuration. Both must reach the
    # simulator unchanged. Treat text as data and never execute expressions.
    if isinstance(options, str):
        text = options.strip()
        try:
            options = literal_eval(text) if text else {}
        except (ValueError, SyntaxError) as error:
            raise ValueError("Invalid literal in PettingZoo kwargs") from error

    if isinstance(options, dict):
        pairs = options.items()
    elif isinstance(options, (list, tuple)):
        pairs = [options] if options and isinstance(options[0], str) else options
    else:
        raise ValueError("PettingZoo kwargs must be a dictionary or name/value pairs")

    normalized: Dict[str, Any] = {}
    for pair in pairs:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not isinstance(pair[0], str)
        ):
            raise ValueError("PettingZoo kwargs require (string name, value) pairs")
        normalized[pair[0]] = pair[1]

    if max_cycles is not None:
        normalized["max_cycles"] = max_cycles
    if render_mode is not None:
        normalized["render_mode"] = render_mode
    return normalized


def cooperative_options(key: Optional[str], options: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the action and image settings required by cooperative PettingZoo tasks.

    Args:
        key: Registered task key, if supplied.
        options: Parsed keyword arguments for the backend factory.

    Returns:
        A fresh mapping with the same effective choices for backend construction
        and checkpoint validation, including implicitly selected action modes.

    Raises:
        ValueError: An option conflicts with the policy head, the minimum
            playable piston count or the synchronized Atari observation pipeline.
    """
    resolved = options.copy()
    if key == "pistonball_v6":
        # PettingZoo defaults to continuous controls. Our team policy selects
        # one discrete index for each piston. Fewer than four pistons can end
        # the episode almost immediately.
        if resolved.setdefault("continuous", False) is not False:
            raise ValueError("pistonball_v6 requires continuous=False")
        if "n_pistons" in resolved:
            count = resolved["n_pistons"]
            if not isinstance(count, Integral) or count < 4:
                raise ValueError("pistonball_v6 requires integer n_pistons >= 4")
    elif key in ("entombed_cooperative_v3", "space_invaders_v2"):
        # Both games combine successive RGB frames, even in full observation
        # mode. RAM vectors and grayscale arrays cannot represent player colors.
        if resolved.setdefault("obs_type", "rgb_image") != "rgb_image":
            raise ValueError(f"{key} requires obs_type='rgb_image' for frame synchronization")
        if type(resolved.setdefault("full_action_space", False)) is not bool:
            raise ValueError(f"{key} requires a boolean full_action_space")
        if key == "space_invaders_v2":
            if resolved.setdefault("alternating_control", False) is not False:
                raise ValueError("space_invaders_v2 requires alternating_control=False")
    return resolved


def task_options(env: str, env_args: Dict[str, Any]) -> Dict[str, Any]:
    """Collect simulator settings for both model and replay identity.

    Args:
        env: Environment registry name.
        env_args: Resolved simulator options, potentially including worker objects.

    Returns:
        A JSON-compatible mapping of scenario, reward, horizon, observation and
        dynamics settings. New simulator options participate by default.

    Raises:
        ValueError: Backend options are invalid or contain nonfinite numbers.
        TypeError: A task setting cannot be represented in checkpoint JSON.
    """
    settings = {key: value for key, value in env_args.items() if key not in _EXECUTION_OPTIONS}
    key = settings.get("key")
    if env == "gymma" and isinstance(key, str):
        team_units = mpe_team_score_units(mpe_scenario(key, settings), settings)
        if team_units == "pair":
            # The reduction still matters. A previous per-agent sum counted
            # both members and cannot be mixed with a sum over pairs.
            settings["reward_scalarisation"] = "pair_" + settings.get("reward_scalarisation", "sum")
        elif team_units is not None:
            # Identify the scalar independently of the configured reduction.
            # This also separates new runs from old vector-based checkpoints.
            settings["reward_scalarisation"] = team_units
        # Older model and replay files predate the opt-ins. False preserves
        # the original rewards and reset distribution. Keep True in both
        # identities to prevent silently mixing different task rules.
        for field in (
            "mpe_spread_exclude_self_collisions",
            "mpe_world_comm_food_proximity",
            "mpe_multi_speaker_listener_linear_cutoff",
            "mpe_multi_speaker_listener_avoid_initial_bonus",
            "mpe_climbing_spread_require_overlap",
            "mpe_climbing_spread_prefer_shared",
            "mpe_double_spread_unique_agents",
            "mpe_predator_prey_avoid_initial_capture",
            "mpe_double_spread_avoid_positive_start",
            "mpe_climbing_spread_avoid_positive_start",
            "mpe_simple_adversary_avoid_positive_start",
            "mpe_simple_tag_avoid_positive_start",
            "mpe_world_comm_avoid_positive_start",
            "mpe_sparse_predator_prey_avoid_initial_capture",
        ):
            if settings.get(field) is False:
                del settings[field]
        if key.startswith("rware:"):
            settings.update(warehouse_observation_options(key.split(":", 1)[1], settings))
            # Only vectors and dictionaries expose absolute robot positions.
            # In both releases False is the native default. Omit that no-op
            # just like an absent override, and ignore it entirely for images.
            # Keep True so the model and replay both enforce fractional units.
            if (
                settings.get("observation_type") in ("IMAGE", "IMAGE_DICT")
                or settings.get("normalised_coordinates") is False
            ):
                settings.pop("normalised_coordinates", None)
        elif key.startswith("lbforaging:Foraging-grid-"):
            settings.setdefault("grid_observation", True)
    if env in ("capturetarget", "boxpushing") or (
        env == "pettingzoo" and key in PETTINGZOO_SHARED_SCORE_TASKS
    ):
        # Older runs summed a copy per agent and had no reward marker.
        # Record the effective units only in model and replay metadata.
        settings["reward_scalarisation"] = "team_score"
    if env == "capturetarget":
        if settings.get("avoid_initial_capture") is False:
            del settings["avoid_initial_capture"]
        # A uniformly moving target never evaluates the escape policy.
        # Disabled switches also match runs made before these options existed.
        for field in ("tgt_wrapped_distance", "tgt_avoid_all_agents"):
            if settings.get("tgt_avoid_agent") is False or settings.get(field) is False:
                settings.pop(field, None)
    if env == "boxpushing":
        # A blocked action used to move an agent backward and charge extra
        # penalties. Replay from those runs contains different transitions.
        settings["collision_rule"] = "one_penalty_per_agent"
        # Older sequential runs could push a delivered box off the board,
        # losing both the score and terminal flag. Simultaneous moves already
        # limited each box to one push per step.
        if not settings.get("simultaneous_moves", False):
            settings["delivery_rule"] = "stop_at_goal"
        for field in ("observe_initial_cell", "simultaneous_moves"):
            if settings.get(field) is False:
                del settings[field]
        if settings.get("random_init") is False or settings.get("avoid_initial_overlap") is False:
            settings.pop("avoid_initial_overlap", None)
    if settings.get("trainable_cnn"):
        # A policy CNN receives pixels and never consumes the frozen encoder.
        settings.pop("image_encoder", None)
    if env == "pettingzoo":
        # Compare actual backend arguments, independent of how Sacred parsed
        # them. Explicit wrapper horizons replace max_cycles even inside kwargs.
        options = pettingzoo_options(settings.get("kwargs", ""), settings.get("time_limit"), None)
        options.pop("render_mode", None)
        settings["kwargs"] = cooperative_options(settings.get("key"), options)

    # Tuples in the Python API and lists read back from disk have the same meaning.
    return json.loads(json.dumps(settings, allow_nan=False))
