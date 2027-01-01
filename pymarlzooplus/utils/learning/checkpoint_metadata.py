from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Sequence, Union, cast

from pymarlzooplus.utils.environments.task_settings import task_options
from pymarlzooplus.utils.runtime.config_utils import FIXED_OBSERVATION_CRITICS

_FILENAME = "checkpoint_metadata.json"
_VERSION = 3

# These switches can change the meaning of individual input columns without
# changing their width. Even standalone evaluation must use the same features.
_INPUT_OPTIONS = {
    "obs_one_hot",
    "partial_observation",
    "trainable_cnn",
    "image_encoder",
    # LBF grids may have the same width as entity records. In RWARE each
    # plane and its orientation must keep the meaning used during training.
    "grid_observation",
    "observe_agent_levels",
    # RWARE v2 stores x and y in exactly two slots for both integer cell
    # positions and fractions. A matching width cannot establish their units.
    "normalised_coordinates",
    "observation_type",
    "image_observation_layers",
    "image_observation_directional",
}

# Only settings that describe saved networks, their features or the units of
# their predictions belong here. Presets declare different subsets. In particular,
# the PPO value normalizers and running reward/return moments are independent.
_MODEL_FIELDS = (
    "use_rnn",
    "use_rnn_critic",
    "use_feature_normalization",
    "use_feature_normalization_critic",
    "standardise_rewards",
    "standardise_returns",
    "value_normalization",
    "hidden_dim",
    "transformer_embed_dim",
    "transformer_num_heads",
    "transformer_num_blocks",
    "use_decentralized_actor",
    "share_actor",
    "use_individual_q_outputs",
    "mask_other_agents",
    "eoi_mode",
    "num_latent_skills",
    "discriminator_hidden_dim",
    "discriminator_num_layers",
    "trajectory_encoder_hidden_dim",
    "world_latent_dim",
    "world_action_embed_dim",
    "distance_embed_dim",
    "observation_predictor_hidden_dim",
    "gat_hidden_dim",
    "gat_num_heads",
    "gat_num_heads_out",
)


def _shape(value: Union[int, Sequence[int]]) -> Union[int, Sequence[int]]:
    """Preserve the distinction between flat widths and ordered image axes.

    Args:
        value: Environment dimension or shape, possibly containing NumPy integers.

    Returns:
        A JSON integer or a list of integers in the original axis order.
    """
    if isinstance(value, (tuple, list)):
        return [int(size) for size in value]
    return int(value)


def _metadata(args: SimpleNamespace) -> Dict[str, object]:
    """Describe the model and its training task independently of replay storage.

    Args:
        args: Merged algorithm preset with the environment dimensions resolved by
            the runner. The observation width or pixel shape is stored in unit_dim.

    Returns:
        A JSON object with simulator options grouped under env_args. An
        enabled predator progress reward also records its discount separately.
        No training schedule, device, random seed or storage path is included.

    Raises:
        TypeError: A task setting cannot be represented in checkpoint JSON.
        ValueError: A simulator option is malformed or nonfinite.
    """
    # A previous action and an agent ID can have the same width. Recording their
    # flags separately protects the meaning of the first layer's learned columns.
    fields: Dict[str, object] = {
        "version": _VERSION,
        "env": args.env,
        "env_args": task_options(args.env, args.env_args),
        # A wrapper can derive an effective horizon from backend defaults or
        # frame skipping. Also keep the requested time_limit inside env_args.
        "episode_limit": int(args.episode_limit),
        "algorithm": args.name,
        "learner": args.learner,
        "mac": args.mac,
        "agent": args.agent,
        "agent_output_type": args.agent_output_type,
        "n_agents": int(args.n_agents),
        "n_actions": int(args.n_actions),
        "obs_shape": _shape(args.unit_dim),
        "state_shape": _shape(args.state_shape),
        "obs_agent_id": args.obs_agent_id,
        "obs_last_action": args.obs_last_action,
    }
    # Project the heterogeneous preset onto known fields. For example, MAGIC
    # has no use_rnn setting and value-based learners have no critic_type.
    preset = vars(args)
    fields.update({key: preset[key] for key in _MODEL_FIELDS if key in preset})
    if args.mpe_predator_prey_progress:
        # The discount defines the bonus and the units of its saved moments.
        # Omit the field for historical capture-only checkpoints.
        fields["mpe_predator_prey_progress"] = {"gamma": float(args.gamma)}
    if args.agent == "updet" and args.climbing_spread_landmark_ids:
        # Older models have three type rows and no flag. Keep their metadata
        # unchanged by default. A five-row model must match even for evaluation.
        fields["climbing_spread_landmark_ids"] = True
    if args.learner == "commformer_learner":
        # The edge scores always have shape (n_agents, n_agents). The configured
        # fraction determines which edges survive top-k and thus which relation
        # embeddings both actor modes see, even during deterministic evaluation.
        # Require the original fraction, including when two values round to the
        # same k. The preset accepts both 1 and 1.0 for a fully connected graph.
        fields["communication_graph_sparsity"] = float(args.communication_graph_sparsity)
    if args.name == "magic":
        # Record the architecture even for the default two-scheduler model.
        # Changing the graph mode changes which parameter sets exist.
        # The training options detach_gap and graph_reuse_mode leave the
        # model architecture unchanged.
        fields["communication_graph_mode"] = args.communication_graph_mode
        if args.communication_graph_mode == "independent":
            # Equal widths can hide a change from the initial graph encoding
            # to messages aggregated under the first sampled adjacency. The
            # same weights then score different pairs of agent features.
            fields["second_scheduler_input"] = args.second_scheduler_input
        # Both maps have the same weight shape. In particular, swapping an
        # encoder-only model for a decoder-only one preserves parameter count
        # but changes which activations and optimizer moments the weights see.
        # Require both keys even for complete graphs and evaluation-only loads.
        fields["message_encoder"] = args.message_encoder
        fields["message_decoder"] = args.message_decoder
        if args.communication_graph_mode != "complete":
            fields["graph_encoder_output_dim"] = args.graph_encoder_output_dim
            fields["graph_encoder_num_heads"] = args.graph_encoder_num_heads
    if "critic_type" in preset and args.learner != "q_learner":
        fields["critic_type"] = args.critic_type
        # The selected critic determines whether this switch changes the input
        # columns. The algorithm name alone is insufficient for IPPO and A2C.
        if args.critic_type not in FIXED_OBSERVATION_CRITICS:
            fields["obs_individual_obs"] = args.obs_individual_obs

    # EOI also declares QMIX settings when its selected learner is MAA2C.
    if "mixer" in preset and args.learner != "actor_critic_learner":
        fields["mixer"] = args.mixer
        if args.mixer in ("qmix", "maven", "qplex_qatten", "qtran_base", "qtran_alt"):
            fields["mixing_embed_dim"] = args.mixing_embed_dim
        if args.mixer == "qmix":
            fields["hypernet_layers"] = args.hypernet_layers
            if args.hypernet_layers == 2:
                fields["hypernet_hidden_dim"] = args.hypernet_hidden_dim
        if args.mixer in ("qplex", "qplex_qatten"):
            fields.update(
                hypernet_hidden_dim=args.hypernet_hidden_dim,
                adv_hypernet_layers=args.adv_hypernet_layers,
                advantage_hypernet_hidden_dim=args.advantage_hypernet_hidden_dim,
                advantage_attention_heads=args.advantage_attention_heads,
                use_mixer_state_weights=args.use_mixer_state_weights,
                subtract_one_from_advantage_weights=args.subtract_one_from_advantage_weights,
            )
        if args.mixer == "qplex_qatten":
            # The selected_q mode adds a column to each key projection.
            # Store the configured mode directly so mismatches name the setting.
            fields.update(
                mixer_attention_heads=args.mixer_attention_heads,
                use_advantage_attention=args.use_advantage_attention,
                attention_key_mode=args.attention_key_mode,
                use_mixer_state_bias=args.use_mixer_state_bias,
                mask_inactive_agents_in_attention=args.mask_inactive_agents_in_attention,
            )
        if args.mixer in ("qtran_base", "qtran_alt"):
            fields.update(qtran_arch=args.qtran_arch, network_size=args.network_size)

    if isinstance(args.unit_dim, tuple):
        fields["cnn_features_dim"] = args.cnn_features_dim
        # Older CNNs learned from unscaled pixels with identical input shapes.
        # Record the fixed preprocessing so validation catches that mismatch.
        fields["cnn_pixel_divisor"] = 255
    return fields


def save(path: str, args: SimpleNamespace) -> None:
    """Write the model description beside the learner's state dictionaries.

    Args:
        path: Existing checkpoint directory. The training loop publishes the
            entire staged directory only after all component writers succeed.
        args: Resolved settings shared by the learner and controller.

    Returns:
        None. Writes one UTF-8 JSON file for the whole learner.

    Raises:
        OSError: The metadata cannot be written.
        TypeError: A model or task setting cannot be represented in checkpoint JSON.
        ValueError: An option is malformed or nonfinite.
    """
    data = json.dumps(_metadata(args), allow_nan=False, indent=2, sort_keys=True)
    (Path(path) / _FILENAME).write_text(data + "\n", encoding="utf-8")


def _differences(saved: Dict[str, object], current: Dict[str, object]) -> Dict[str, str]:
    """Describe every changed, added or missing setting in stable order.

    Args:
        saved: JSON fields from the checkpoint.
        current: Corresponding fields for the receiving learner or simulator.

    Returns:
        Changed names mapped to their saved and current values. JSON comparison
        distinguishes booleans from integers even in nested backend options,
        while dictionary insertion order has no effect.

    Raises:
        ValueError: A setting contains a nonfinite number.
    """
    changes = {}
    for key in sorted(saved.keys() | current.keys()):
        if key in saved and key in current:
            left = json.dumps(saved[key], sort_keys=True, allow_nan=False)
            right = json.dumps(current[key], sort_keys=True, allow_nan=False)
            if left == right:
                continue
        before = repr(saved[key]) if key in saved else "<missing>"
        after = repr(current[key]) if key in current else "<missing>"
        changes[key] = f"saved={before}, current={after}"
    return changes


def validate(path: str, args: SimpleNamespace) -> None:
    """Require matching checkpoint metadata before reading any state tensors.

    Args:
        path: Selected learner checkpoint for training, evaluation or recording.
        args: Resolved configuration used to construct the receiving learner.

    Returns:
        None. Training requires the original task even with empty replay.
        Only training resumes must match the optional predator progress signal.
        Standalone evaluation and recording log one warning for a changed task
        after checking every model and observation setting. Every transfer
        needs two named scenarios, even if only a reward or horizon changes.

    Raises:
        FileNotFoundError: The checkpoint has no checkpoint_metadata.json.
        ValueError: Invalid metadata, unknown version or conflicting settings.
        OSError: The metadata file cannot be read.
    """
    directory = Path(path)
    source = directory / _FILENAME
    try:
        saved = json.loads(source.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"Invalid checkpoint configuration in {source}: {error}") from error
    if not isinstance(saved, dict):
        raise ValueError(f"Expected a JSON object in {source}")
    version = saved.get("version")
    if type(version) is not int or version != _VERSION:
        raise ValueError(f"Unsupported checkpoint metadata version {version!r} in {source}")

    # Separate simulator fields from model fields so a new model setting can
    # never silently become optional during a cross-task evaluation.
    current = _metadata(args)
    if args.evaluate or args.save_replay or args.save_video:
        # Standalone rollouts never shape rewards or update running moments.
        saved.pop("mpe_predator_prey_progress", None)
        current.pop("mpe_predator_prey_progress", None)
    options = saved.pop("env_args", None)
    expected = cast(Dict[str, object], current.pop("env_args"))
    conflicts = _differences(saved, current)
    task = {}
    if not isinstance(options, dict):
        conflicts["env_args"] = "missing or invalid simulator settings"
    else:
        for key, change in _differences(options, expected).items():
            # UPDeT derives token boundaries from the task, even when two
            # scenarios expose the same total observation width.
            if key in _INPUT_OPTIONS or (key == "key" and args.agent == "updet"):
                conflicts["env_args." + key] = change
            else:
                task["env_args." + key] = change

    # Only well-formed task differences can be relaxed. Missing identifiers
    # and malformed horizons are errors in every mode, even for recording.
    env = saved.get("env")
    if "env" in conflicts and args.agent != "updet" and isinstance(env, str) and env.strip():
        task["env"] = conflicts.pop("env")
    limit = saved.get("episode_limit")
    if "episode_limit" in conflicts and type(limit) is int and limit > 0:
        task["episode_limit"] = conflicts.pop("episode_limit")

    # Check both names after identifying all task differences. Comparing only
    # changed fields misses two absent or equally malformed keys when the
    # environment, reward, horizon or other simulator settings change.
    if task and isinstance(options, dict):
        names = (options.get("key"), expected.get("key"))
        if not all(isinstance(name, str) and name.strip() for name in names):
            conflicts["env_args.key"] = task.pop(
                "env_args.key",
                "task transfers require nonempty saved and current scenario names",
            )

    if not conflicts and not task:
        return
    details = "\n".join(f"  {key}: {value}" for key, value in {**conflicts, **task}.items())
    # These are exactly the standalone paths in run_sequential. Periodic
    # tests during training never authorize a change of training task.
    if conflicts or not (args.evaluate or args.save_replay or args.save_video):
        raise ValueError(f"Incompatible checkpoint configuration in {directory}:\n{details}")
    logging.getLogger(__name__).warning(
        "Evaluating a checkpoint on a different task from training in %s:\n%s",
        directory,
        details,
    )
