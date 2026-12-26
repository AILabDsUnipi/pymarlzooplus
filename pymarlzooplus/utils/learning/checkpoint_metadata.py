from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Sequence, Union

from pymarlzooplus.utils.runtime.config_utils import FIXED_OBSERVATION_CRITICS

_FILENAME = "checkpoint_metadata.json"
_VERSION = 1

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
    """Describe the configured model independently of replay and execution settings.

    Args:
        args: Merged algorithm preset with the environment dimensions resolved by
            the runner. The observation width or pixel shape is stored in unit_dim.

    Returns:
        A flat JSON object. Dotted names refer to individual environment options.
        No training schedule, device, random seed or storage path is included.
    """
    # A previous action and an agent ID can have the same width. Recording their
    # flags separately protects the meaning of the first layer's learned columns.
    fields: Dict[str, object] = {
        "version": _VERSION,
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
    if args.learner == "commformer_learner":
        # The edge scores always have shape (n_agents, n_agents). The configured
        # fraction determines which edges survive top-k and thus which relation
        # embeddings both actor modes see, even during deterministic evaluation.
        # Require the original fraction, including when two values round to the
        # same k. The preset accepts both 1 and 1.0 for a fully connected graph.
        fields["communication_graph_sparsity"] = float(args.communication_graph_sparsity)
    if args.name == "magic":
        # Version 1 already describes the two-scheduler model. Keep its exact
        # representation for existing independent checkpoints. Other modes
        # change the parameter set and must fail validation before loading.
        # The training options detach_gap and graph_reuse_mode leave the
        # model architecture unchanged.
        if args.communication_graph_mode != "independent":
            fields["communication_graph_mode"] = args.communication_graph_mode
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
            # Version 1 records the extra column in each key projection as a Boolean.
            # The two named modes have exactly the same layouts as the original flag.
            # Keep matching checkpoints loadable and reject a switch before tensor I/O.
            fields.update(
                mixer_attention_heads=args.mixer_attention_heads,
                use_advantage_attention=args.use_advantage_attention,
                include_q_values_in_attention_keys=args.attention_key_mode == "selected_q",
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
    options = args.env_args
    for key in ("obs_one_hot", "partial_observation", "trainable_cnn"):
        if key in options:
            fields["env_args." + key] = options[key]
    if "image_encoder" in options and not options.get("trainable_cnn"):
        fields["env_args.image_encoder"] = options["image_encoder"]
    if args.agent == "updet":
        # Token boundaries depend on the task even for two equal-width vectors.
        fields["env"] = args.env
        if "key" in options:
            fields["env_args.key"] = options["key"]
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
    """
    data = json.dumps(_metadata(args), allow_nan=False, indent=2, sort_keys=True)
    (Path(path) / _FILENAME).write_text(data + "\n", encoding="utf-8")


def validate(path: str, args: SimpleNamespace) -> None:
    """Require matching checkpoint metadata before reading any state tensors.

    Args:
        path: Selected learner checkpoint for training, evaluation or recording.
        args: Resolved configuration used to construct the receiving learner.

    Returns:
        None. Validation reads only the metadata saved in this step directory.
        A redundant Boolean observation flag from an earlier version-1 writer
        is ignored only for layouts with no configurable observation block.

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

    # Compare every field in both directions. JSON values distinguish True from
    # 1 even inside a shape. Report both sides of an equal-width input swap.
    current = _metadata(args)
    # Earlier version-1 writers also stored this flag for fixed-input critics
    # and two Q-learning presets. Only these layouts can have a redundant flag.
    # Unexpected fields on other presets and non-Boolean values still fail.
    fixed_inputs = current.get("critic_type") in FIXED_OBSERVATION_CRITICS or (
        args.learner == "q_learner" and args.name in ("eoi", "updet")
    )
    if fixed_inputs and type(saved.get("obs_individual_obs")) is bool:
        del saved["obs_individual_obs"]
    differences = []
    for key in sorted(saved.keys() | current.keys()):
        if key in saved and key in current and json.dumps(saved[key]) == json.dumps(current[key]):
            continue
        before = repr(saved[key]) if key in saved else "<missing>"
        after = repr(current[key]) if key in current else "<missing>"
        differences.append(f"  {key}: saved={before}, current={after}")
    if differences:
        details = "\n".join(differences)
        raise ValueError(f"Incompatible checkpoint configuration in {directory}:\n{details}")
