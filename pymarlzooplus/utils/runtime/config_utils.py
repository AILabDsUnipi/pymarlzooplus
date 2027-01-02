from __future__ import annotations

import logging
import math
import os
from numbers import Real
from types import SimpleNamespace
from typing import Any, Dict, Optional, Type, Union

from pymarlzooplus.components.optimizers import (
    is_valid_optimizer_rate,
    optimizer_spec,
    validate_gradient_clipping,
    validate_optimizer_epsilon,
    validate_rmsprop_alpha,
)
from pymarlzooplus.utils.environments.task_settings import (
    mpe_has_opposing_roles,
    mpe_scenario,
    mpe_scenario_options,
    validate_capture_probabilities,
    validate_gymma_msg_bits,
    validate_gymma_reward_scalarisation,
    validate_lbf_action_mask,
    validate_lbf_food_placement,
    validate_lbf_v3_loading,
    validate_rware_request_replacement,
)
from pymarlzooplus.utils.runtime.path_utils import checked_load_step

# These learners consume data from one behavior policy per update. MADDPG also
# outputs policy logits, but its critic and actors explicitly train off-policy.
PPO_LEARNERS = frozenset({"ppo_learner", "happo_learner", "mat_learner", "commformer_learner"})
ON_POLICY_LEARNERS = PPO_LEARNERS | {"actor_critic_learner", "coma_learner", "magic_learner"}

# These value learners always count episodes. The shared Q learner has a
# selectable clock and also supports soft target updates.
_EPISODE_TARGET_LEARNERS = frozenset(
    {
        "emc_learner",
        "ices_learner",
        "maser_learner",
        "maven_learner",
        "qplex_learner",
        "qtran_learner",
    }
)
_Q_LEARNERS = _EPISODE_TARGET_LEARNERS | {"q_learner"}
_PER_LEARNERS = _Q_LEARNERS | {"maddpg_learner"}

# The local critics already consume each agent's observation. The communication
# critics define their inputs in the architecture. Neither group has an optional
# observation block to append or to record as part of the checkpoint layout.
_LOCAL_VALUE_CRITICS = frozenset({"ac_critic", "ac_critic_ns"})
_COMMUNICATION_CRITICS = frozenset({"commformer_critic", "magic_critic"})
FIXED_OBSERVATION_CRITICS = _LOCAL_VALUE_CRITICS | _COMMUNICATION_CRITICS

# Keep registry keys here so grid validation never needs to import PyTorch.
# Sharing actor parameters and sharing critic parameters are independent choices.
_VALUE_CRITICS = _LOCAL_VALUE_CRITICS | {"cv_critic", "cv_critic_ns"}
_SELECTABLE_CRITICS = {
    "actor_critic_learner": _VALUE_CRITICS,
    "ppo_learner": _VALUE_CRITICS,
    "coma_learner": frozenset({"coma_critic", "coma_critic_ns"}),
}


def _require(condition: bool, message: str) -> None:
    """Enforce component contracts even in optimized Python interpreters.

    Args:
        condition: Whether the configuration satisfies the contract.
        message: Diagnostic identifying the incompatible setting.

    Raises:
        AssertionError: Preserves the public validator's original error type.
    """
    if not condition:
        raise AssertionError(message)


def validate_device_flags(settings: Dict[str, Any]) -> None:
    """Check device switches before hardware-dependent fallback can change them.

    Args:
        settings: Experiment configuration or the device subset used at startup.

    Returns:
        None. Validation leaves the requested devices unchanged.

    Raises:
        ValueError: A supplied switch is a string, integer or other nonboolean.
    """
    # A quoted "False" is truthy. It can enable CUDA on one machine while
    # another silently converts the same setting to False during CPU fallback.
    for key in ("use_cuda", "use_cuda_cnn_modules", "buffer_cpu_only"):
        if key in settings and type(settings[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")


def validate_image_encoder_options(env_args: Dict[str, Any]) -> None:
    """Check encoder placement and the active frozen inference batch limit.

    Args:
        env_args: Image options supplied to the environment or the direct encoder.
            Some direct environment callers leave batching and device selection
            to the wrapper's defaults.

    Returns:
        None. Raw images for a trainable CNN use a separate microbatch setting.

    Raises:
        ValueError: A switch is ambiguous or the frozen batch limit is invalid.
    """
    for key in ("centralized_image_encoding", "trainable_cnn", "image_encoder_use_cuda"):
        if key in env_args and type(env_args[key]) is not bool:
            raise ValueError(f"env_args.{key} must be a boolean")
    if not env_args["trainable_cnn"] and "image_encoder_batch_size" in env_args:
        limit = env_args["image_encoder_batch_size"]
        if type(limit) is not int or limit < 1:
            raise ValueError("env_args.image_encoder_batch_size must be a positive integer")


def validate_trainable_cnn_options(features_dim: int, microbatch_size: int) -> None:
    """Validate the image projection and frame limit before allocating a CNN.

    Args:
        features_dim: Number of learned features produced for each input frame.
        microbatch_size: Maximum frames per encoder pass. Zero disables splitting.

    Returns:
        None. Neither value is rounded or converted from a boolean.

    Raises:
        ValueError: A width is empty or negative, the frame limit is negative,
            or either parameter is not an integer.
    """
    # A zero-output Linear can silently remove every pixel feature while a
    # policy still has other inputs, for example agent IDs or previous actions.
    if type(features_dim) is not int or features_dim < 1:
        raise ValueError("cnn_features_dim must be a positive integer")
    if type(microbatch_size) is not int or microbatch_size < 0:
        raise ValueError("cnn_microbatch_size must be a nonnegative integer")


def resolve_image_encoding(
    env_args: Dict[str, Any],
    batch_size_run: int,
    logger: logging.Logger,
) -> None:
    """Resolve PettingZoo encoder sharing before recording or launching a run.

    Args:
        env_args: Merged environment options. Only PettingZoo declares encoder sharing.
        batch_size_run: Number of environments collecting a rollout together.
        logger: Receives a warning when a request for sharing is turned off.

    Returns:
        None. Updates only centralized_image_encoding in place. Repeated checks
        at the training and runner boundaries leave the effective value unchanged.

    Raises:
        ValueError: An image mode switch or the frozen batch limit is invalid.
    """
    if "centralized_image_encoding" not in env_args:
        return
    validate_image_encoder_options(env_args)
    if not env_args["centralized_image_encoding"]:
        return

    # Sharing lets multiple workers reuse a frozen feature extractor. A trainable
    # CNN belongs to the learner, which needs raw pixels in replay to recompute
    # features with its current weights and backpropagate through them.
    if env_args["trainable_cnn"]:
        reason = "env_args.trainable_cnn=True requires raw images"
    elif batch_size_run == 1:
        reason = "batch_size_run=1 leaves no other worker to share the encoder"
    else:
        return

    env_args["centralized_image_encoding"] = False
    logger.warning(f"Setting env_args.centralized_image_encoding=False because {reason}.")


def validate_critic_type(learner: str, critic_type: str) -> None:
    """Check that the selected critic produces the values the learner consumes.

    A2C and PPO need one baseline per agent, shaped (batch, time, agents, 1).
    COMA indexes the recorded action and averages over alternative actions,
    so it needs (batch, time, agents, actions). A registry lookup alone cannot
    establish that the outputs have the right meaning.

    Args:
        learner: Registry key of the A2C, PPO or COMA learner being constructed.
        critic_type: Critic registry key from the merged experiment settings.

    Returns:
        None. Preserves both shared and independent critics in each family.

    Raises:
        AssertionError: The critic is unknown or incompatible with this learner.
        KeyError: The learner does not offer a choice of critics.
    """
    allowed = _SELECTABLE_CRITICS[learner]
    _require(
        isinstance(critic_type, str) and critic_type in allowed,
        f"Invalid critic_type={critic_type!r} for {learner}. "
        f"Choose one of {', '.join(sorted(allowed))}.",
    )


def validate_agent_observations(*, agent_id: bool, last_action: bool) -> None:
    """Keep the policy input layout consistent across collection and training.

    Args:
        agent_id: Whether to append the one-hot agent identifier.
        last_action: Whether to append the preceding action.

    Returns:
        None. Neither flag is coerced or inferred from the algorithm name.

    Raises:
        AssertionError: A flag is missing its required boolean type.
    """
    # The controller computes widths by truthiness. Some learners test
    # identity with True or False when assembling replay features. For
    # example, 0 passes a falsey check but fails MAT-Dec's explicit False
    # requirement, and the string "False" enables an extra feature block.
    _require(type(agent_id) is bool, "obs_agent_id must be a boolean")
    _require(type(last_action) is bool, "obs_last_action must be a boolean")


def validate_critic_observations(args: SimpleNamespace) -> None:
    """Reject ineffective observation overrides before constructing a value network.

    Args:
        args: Merged settings after selecting the critic. The same IPPO or A2C
            preset can select a local critic or a centralized state-value critic.

    Returns:
        None. Local critics require the preset's False setting. CommFormer and
        MAGIC omit the field entirely. Centralized critics and MAT-Dec retain
        both layouts, including MAT-Dec's optional second copy of local inputs.

    Raises:
        AssertionError: The setting is ambiguous or cannot affect the selected critic.
        AttributeError: The critic type or a required observation flag is missing.
    """
    if args.critic_type in _LOCAL_VALUE_CRITICS:
        _require(
            args.obs_individual_obs is False,
            f"{args.critic_type} requires obs_individual_obs=False because it already "
            "uses local observations. Use cv_critic or cv_critic_ns to append them to state.",
        )
    elif args.critic_type in _COMMUNICATION_CRITICS:
        # Reject stale programmatic overrides of either sign. Removing the
        # preset key alone only catches overrides checked against the YAML.
        _require(
            not hasattr(args, "obs_individual_obs"),
            f"Remove obs_individual_obs. {args.critic_type} has fixed observation inputs.",
        )
    else:
        _require(type(args.obs_individual_obs) is bool, "obs_individual_obs must be a boolean")


def validate_hidden_dim(width: int, *, normalized: bool = False) -> None:
    """Check the feature width used by a recurrent or feed-forward policy.

    Args:
        width: Configured hidden_dim before layer or replay construction.
        normalized: Whether LayerNorm always operates on the hidden features.

    Returns:
        None. A one-unit policy is valid without hidden feature normalization.

    Raises:
        AssertionError: The width is invalid or normalization removes its signal.
    """
    _require(type(width) is int and width > 0, "hidden_dim must be a positive integer")
    if normalized:
        # With one coordinate x - mean(x) is identically zero. Even when
        # input normalization is off, HAPPO normalizes every hidden block.
        _require(width >= 2, "hidden_dim must be at least 2 for LayerNorm")


def validate_rnn_mode(use_rnn: bool, *, required: Optional[bool] = None) -> None:
    """Keep the recurrent layer and its forward signature consistent.

    Args:
        use_rnn: Raw setting from the merged experiment configuration.
        required: Fixed architecture choice, or None for a configurable agent.

    Returns:
        None. A shared or independent policy may use either boolean value.

    Raises:
        AssertionError: The setting is ambiguous or conflicts with the architecture.
    """
    # A truthy string such as "False" can construct a linear layer under an
    # identity test, then call it with both features and a hidden state. Check
    # the raw type before choosing layers or recording the model in a checkpoint.
    _require(type(use_rnn) is bool, "use_rnn must be a boolean")
    if required is not None:
        _require(use_rnn is required, f"This architecture requires use_rnn={required}")


def validate_transformer_input(width: int, *, mat_dec: bool) -> None:
    """Reject observation tokens that LayerNorm would map to a constant.

    Args:
        width: Features per agent after any image projection and identity
            augmentation. Count a repeated local observation only once.
        mat_dec: Whether the architecture can append one-hot agent IDs.

    Returns:
        None. The configured input layout and normalization stay unchanged.

    Raises:
        AssertionError: The observation has fewer than two usable coordinates.
    """
    # This normalization precedes the first linear projection. For x or [x, x],
    # subtracting the token mean leaves zero for every possible observation.
    # Increasing transformer_embed_dim cannot restore the lost signal.
    name = "MAT-Dec" if mat_dec else "CommFormer"
    remedy = "Use at least two observation features (cnn_features_dim >= 2 for images)."
    if mat_dec:
        remedy += " Alternatively set obs_agent_id=True. Repeating the scalar does not help."
    _require(width >= 2, f"{name} input LayerNorm would erase the observation. {remedy}")


def validate_happo_image_state(individual_obs: bool) -> None:
    """Keep the raw HAPPO state consistent with its single team-image encoder.

    Args:
        individual_obs: Whether to append local observations to the critic state.

    Returns:
        None. Call only for raw images. Frozen encoders supply ordinary vectors.

    Raises:
        AssertionError: Appending a second observation block was requested.
    """
    # The critic encodes the team stack once. Its projection has no extra
    # columns for a second copy, and its inputs cannot mix pixels and vectors.
    _require(
        individual_obs is False,
        "HAPPO requires obs_individual_obs=False for raw image states. "
        "Use env_args.trainable_cnn=False to append frozen feature vectors.",
    )


def validate_happo_input(width: int, *, critic: bool) -> None:
    """Check the exact vector passed to HAPPO's optional input LayerNorm.

    Args:
        width: Assembled actor input width or the unaugmented critic state width.
        critic: True for the value network and False for the policy.

    Returns:
        None. Only callers applying input normalization need this check.

    Raises:
        AssertionError: Subtracting the feature mean would erase the input.
    """
    network = "critic state" if critic else "actor input"
    flag = "use_feature_normalization_critic" if critic else "use_feature_normalization"
    _require(
        width >= 2,
        f"HAPPO {network} LayerNorm needs at least two features. "
        f"Set {flag}=False for a scalar {network}.",
    )


def validate_transformer_dimensions(args: SimpleNamespace, *, split_heads: bool) -> None:
    """Validate attention dimensions before constructing the policy or critic.

    Args:
        args: Merged settings for MAT-Dec, CommFormer or UPDeT.
        split_heads: MAT-Dec and CommFormer divide the embedding across
            attention heads. UPDeT projects a full embedding for each head.

    Returns:
        None. Width and head count may be coprime for UPDeT.

    Raises:
        AssertionError: A dimension is invalid or a head split loses features.
    """
    # LayerNorm over a single feature subtracts the feature from itself.
    # The normalized token then depends only on the learned bias. A zero
    # block count similarly removes all token interactions through range(0).
    width = args.transformer_embed_dim
    _require(
        type(width) is int and width >= 2,
        "transformer_embed_dim must be an integer of at least 2 for LayerNorm",
    )
    heads = args.transformer_num_heads
    for key, count in (
        ("transformer_num_heads", heads),
        ("transformer_num_blocks", args.transformer_num_blocks),
    ):
        _require(type(count) is int and count > 0, f"{key} must be a positive integer")
    if split_heads:
        _require(
            width % heads == 0,
            "transformer_embed_dim must be divisible by transformer_num_heads",
        )


def validate_updet_architecture(args: SimpleNamespace) -> None:
    """Validate UPDeT's attention dimensions and landmark embeddings.

    Args:
        args: Merged algorithm and environment settings, before network allocation.

    Returns:
        None. Direct construction and grid validation use the same scenario check.

    Raises:
        AssertionError: Invalid dimensions, a nonboolean identity option or
            distinct landmark identities requested outside ClimbingSpread.
    """
    validate_transformer_dimensions(args, split_heads=False)
    _require(
        type(args.climbing_spread_landmark_ids) is bool,
        "climbing_spread_landmark_ids must be a boolean",
    )
    if args.climbing_spread_landmark_ids:
        _require(
            args.env == "gymma"
            and mpe_scenario(args.env_args["key"], args.env_args) == "climbing_spread",
            "climbing_spread_landmark_ids=True requires Gymma ClimbingSpread. "
            "Check env_args.key and any scenario_name override.",
        )


def validate_happo_networks(args: SimpleNamespace) -> None:
    """Keep HAPPO's actor, critic and rollout storage on one recurrence mode.

    Args:
        args: Merged settings for the independent HAPPO policies and critics.

    Returns:
        None. Initialization and input normalization may differ between the
        two networks. The orthogonal switches also control the feed-forward
        projections, so both choices are meaningful without a GRU.

    Raises:
        AssertionError: Invalid hidden width, ambiguous switch or inconsistent layout.
    """
    validate_hidden_dim(args.hidden_dim, normalized=True)
    # Even equality between two identical strings or between 1 and True can
    # pass a mode comparison. The rollout schema uses boolean identity while
    # chunk sampling tests truthiness, so validate the types first.
    validate_rnn_mode(args.use_rnn)
    for key, value in (
        ("use_rnn_critic", args.use_rnn_critic),
        ("use_orthogonal_init_rnn", args.use_orthogonal_init_rnn),
        ("use_orthogonal_init_rnn_critic", args.use_orthogonal_init_rnn_critic),
        ("use_feature_normalization", args.use_feature_normalization),
        ("use_feature_normalization_critic", args.use_feature_normalization_critic),
    ):
        _require(type(value) is bool, f"HAPPO {key} must be a boolean")
    _require(
        args.use_rnn == args.use_rnn_critic,
        "HAPPO actor and critic recurrence must match",
    )


def validate_ppo_epochs(epochs: int) -> None:
    """Check that the policy update loop will execute at least once.

    Args:
        epochs: Configured optimization passes per batch of collected episodes.

    Raises:
        ValueError: The count is nonpositive or not an integer. In particular,
            a YAML boolean must not silently change the number of updates.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("ppo_epochs must be a positive integer")


def validate_ppo_minibatches(args: SimpleNamespace) -> None:
    """Validate how HAPPO, MAT-Dec and CommFormer partition their rollouts.

    Args:
        args: Merged settings for a learner that splits its PPO epochs.

    Returns:
        None. The learners cap the number of partitions at the available
        transitions or recurrent chunks, which is only known after collection.

    Raises:
        AttributeError: A required count is missing from the active configuration.
        AssertionError: A minibatch count or active chunk length cannot be used
            as a positive integer index.
    """
    count = args.ppo_num_minibatches
    _require(
        type(count) is int and count > 0,
        "ppo_num_minibatches must be a positive integer",
    )
    # Feed-forward HAPPO shuffles individual transitions just like MAT-Dec.
    # Recurrent HAPPO instead pads the last chunk of each episode separately.
    if args.learner == "happo_learner" and args.use_rnn:
        length = args.data_chunk_length
        _require(
            type(length) is int and length > 0,
            "HAPPO data_chunk_length must be a positive integer",
        )


def _require_unit_interval(key: str, value: object) -> None:
    """Validate a discount or interpolation coefficient before target construction.

    Args:
        key: Name to show in the configuration error.
        value: Candidate coefficient from the merged settings.

    Returns:
        None. Endpoints are usable, including a zero reward discount.

    Raises:
        AssertionError: The coefficient is boolean, nonnumeric or outside [0, 1].
    """
    _require(
        type(value) in (int, float) and 0 <= value <= 1,
        f"{key} must be a number in [0, 1]",
    )


def _validate_bootstrap(args: SimpleNamespace, *, nstep: bool) -> None:
    """Check time-limit handling and the active fixed-horizon estimator.

    Args:
        args: Merged settings of a learner with a configurable cutoff policy.
        nstep: Whether this estimator counts rewards before bootstrapping.

    Returns:
        None. A zero-step lookup returns the current value. Trace estimators
        ignore q_nstep even when the preset supplies it.

    Raises:
        AssertionError: The cutoff flag or active horizon is invalid.
    """
    _require(type(args.add_value_last_step) is bool, "add_value_last_step must be a boolean")
    if nstep:
        _require(
            type(args.q_nstep) is int and args.q_nstep >= 0,
            "q_nstep must be a nonnegative integer",
        )


def validate_ppo_advantages(args: SimpleNamespace) -> None:
    """Validate independent advantage settings for shared and non-shared IPPO/MAPPO.

    Args:
        args: Merged algorithm settings before network or optimizer construction.

    Returns:
        None. All eight combinations are supported.

    Raises:
        AssertionError: The estimator, bootstrap settings, update frequency or
            normalization flag is invalid.
    """
    _require(
        args.advantage_estimator in ("gae", "nstep"),
        "advantage_estimator must be 'gae' or 'nstep'",
    )
    _validate_bootstrap(args, nstep=args.advantage_estimator == "nstep")
    _require(
        args.advantage_update in ("per_rollout", "per_epoch"),
        "advantage_update must be 'per_rollout' or 'per_epoch'",
    )
    _require(
        type(args.standardise_advantages) is bool,
        "standardise_advantages must be a boolean",
    )


def validate_policy_loss_weights(args: SimpleNamespace) -> None:
    """Validate the coefficients that enter the selected policy's FP32 update.

    Args:
        args: Merged settings after resolving the learner, including the
            actor-critic or QMIX variant of EOI.

    Returns:
        None. Signed entropy weights allow either an exploration bonus or a
        penalty. Value regression has a nonnegative multiplier. Both terms
        accept an explicit zero for ablations.

    Raises:
        AssertionError: A weight is ambiguous, has an invalid sign or cannot
            be represented as a finite FP32 number without underflow.
        AttributeError: A coefficient used by this learner is missing.
    """
    # ICES trains a second, categorical policy alongside its Q learner.
    # EOI uses the ordinary entropy weight only with its MAA2C learner.
    if args.learner == "ices_learner":
        _require_signed_weight("intrinsic_entropy_coef", args.intrinsic_entropy_coef)
    elif args.learner in ON_POLICY_LEARNERS:
        _require_signed_weight("entropy_coef", args.entropy_coef)

    # IPPO and MAPPO optimize the critic separately without this multiplier.
    if args.learner in ("happo_learner", "mat_learner", "commformer_learner", "magic_learner"):
        _require_nonnegative_weight("value_loss_coef", args.value_loss_coef)


def validate_ppo_value_loss(args: SimpleNamespace) -> None:
    """Check the regression rule and clipping thresholds of each PPO learner.

    Args:
        args: Merged settings, including the epsilon shared with the actor.

    Returns:
        None. HAPPO always clips its value updates. The other learners expose a
        switch for that operation. All learners can select Huber regression.

    Raises:
        AssertionError: A switch is ambiguous or a threshold is not positive in FP32.
    """
    if args.learner != "happo_learner":
        _require(
            type(args.use_clipped_value_loss) is bool,
            "use_clipped_value_loss must be a boolean",
        )
    # HAPPO tests identity with True. MAT-Dec and CommFormer test truthiness.
    # A quoted boolean or integer could silently select different regressions.
    _require(type(args.use_huber_loss) is bool, "use_huber_loss must be a boolean")
    for name, value in (
        ("ppo_clip_epsilon", args.ppo_clip_epsilon),
        ("huber_delta", args.huber_delta),
    ):
        _require(
            type(value) in (float, int) and is_valid_optimizer_rate(value) and value > 0,
            f"{name} must be a finite positive number in FP32",
        )


def validate_value_normalization(args: SimpleNamespace) -> None:
    """Check the critic target convention used by HAPPO, MAT-Dec and CommFormer.

    Args:
        args: Merged settings passed by the launcher or normalizer factory.

    Returns:
        None. HAPPO exposes both ValueNorm schedules. MAT-Dec and CommFormer
        already update once per minibatch under their existing valuenorm mode.

    Raises:
        AssertionError: A removed boolean override or an unsupported mode was supplied.
    """
    modes = ("none", "valuenorm", "popart")
    if args.learner == "happo_learner":
        modes += ("valuenorm_per_minibatch",)

    # API overrides can still supply a retired key alongside the new YAML default.
    # Reject it explicitly so an old experiment cannot silently switch objectives.
    _require(
        not hasattr(args, "use_popart"),
        f"use_popart was removed. Choose a value_normalization mode from {modes}.",
    )
    _require(
        args.value_normalization in modes,
        f"{args.learner} requires value_normalization to be one of {modes}",
    )


def validate_target_interval_episodes(interval: int) -> None:
    """Check the episode count between hard target copies.

    Args:
        interval: Number of completed episodes between copies.

    Returns:
        None. Episode counts are checked without rounding or coercion.

    Raises:
        AssertionError: The interval is not a positive integer.
    """
    _require(
        type(interval) is int and interval > 0,
        "target_update_interval_episodes must be a positive integer",
    )


def validate_target_interval_or_tau(value: Union[int, float]) -> None:
    """Check the interval or interpolation weight before optimization starts.

    Args:
        value: An integer interval above one or a weight in (0, 1]. Both
            1 and 1.0 copy the online network on every update.

    Returns:
        None. The learner retains its existing update clock.

    Raises:
        AssertionError: The interval or weight is invalid.
    """
    _require(
        (type(value) is int and value > 0) or (type(value) is float and 0 < value <= 1),
        "target_update_interval_or_tau must be an integer > 1 or a weight in (0, 1]",
    )


def validate_target_update(args: SimpleNamespace) -> None:
    """Check the target interval and the clock used for hard network copies.

    Args:
        args: Merged Q-learning, actor-critic or COMA settings.

    Returns:
        None. Soft updates accept a weight in (0, 1], including an exact
        copy at one. Larger values must be integer intervals.

    Raises:
        AssertionError: A clock is unknown or an interval or weight is invalid.
    """
    units = ("episodes", "learner_updates")
    if args.learner == "coma_learner":
        units += ("critic_updates",)
    _require(args.target_update_unit in units, f"target_update_unit must be one of {units}")
    validate_target_interval_or_tau(args.target_update_interval_or_tau)


def validate_replay_config(
    args: SimpleNamespace,
    learner_class: Optional[Type[Any]] = None,
) -> None:
    """Check prioritized replay compatibility and its importance sampling schedule.

    Args:
        args: Merged algorithm and replay settings.
        learner_class: Registered learner with a supports_per capability flag.
            Grid search checks the learner name without importing PyTorch.

    Returns:
        None. Uniform replay ignores unused alpha and beta settings.

    Raises:
        ValueError: The flag, learner capability or replay schedule is invalid.
    """
    # Dictionary keys 0 and 1 compare equal to False and True. Reject them
    # before dispatch so buffer construction and tuple unpacking always agree.
    if type(args.prioritized_buffer) is not bool:
        raise ValueError("prioritized_buffer must be a boolean")
    if not args.prioritized_buffer:
        return
    supports_per = (
        args.learner in _PER_LEARNERS if learner_class is None else learner_class.supports_per
    )
    if not supports_per:
        raise ValueError(
            f"{args.learner} does not support prioritized replay. On-policy algorithms must use "
            "prioritized_buffer=False."
        )
    for name, value in (
        ("prioritized_buffer_alpha", args.prioritized_buffer_alpha),
        ("prioritized_buffer_beta", args.prioritized_buffer_beta),
        ("prioritized_buffer_beta_finish", args.prioritized_buffer_beta_finish),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if args.prioritized_buffer_beta_finish < args.prioritized_buffer_beta:
        raise ValueError("prioritized_buffer_beta_finish must be at least prioritized_buffer_beta")


def _validate_epsilon_schedule(args: SimpleNamespace, owner: str) -> None:
    """Check the endpoints and duration of a linear exploration decay.

    Args:
        args: Merged settings with training probabilities and a decay duration.
        owner: Name of the selector or algorithm to identify in error messages.

    Returns:
        None. Equal endpoints keep exploration constant. Set both to zero to
        disable it. The caller determines which clock advances the schedule.

    Raises:
        AssertionError: Probabilities are invalid or increasing, or the duration
            is not a positive integer.
    """
    _require(
        type(args.epsilon_start) in (int, float) and 0 <= args.epsilon_start <= 1,
        f"{owner} epsilon_start must be a number in [0, 1]",
    )
    _require(
        type(args.epsilon_finish) in (int, float)
        and 0 <= args.epsilon_finish <= args.epsilon_start,
        f"{owner} epsilon_finish must be a number in [0, epsilon_start]",
    )
    _require(
        type(args.epsilon_anneal_time) is int and args.epsilon_anneal_time > 0,
        f"{owner} epsilon_anneal_time must be a positive integer",
    )


def validate_epsilon_greedy(args: SimpleNamespace) -> None:
    """Check epsilon-greedy exploration before launch or direct selector construction.

    Args:
        args: Merged settings with a training schedule in environment steps and
            a separate, fixed probability of random actions during evaluation.

    Returns:
        None. Evaluation may use any valid probability, independent of training.

    Raises:
        AssertionError: The decay schedule or evaluation probability is invalid.
    """
    # DecayThenFlatSchedule uses the finish as a lower bound. Reversing the
    # endpoints would start at that bound and then increase without limit.
    _validate_epsilon_schedule(args, "epsilon_greedy")
    _require(
        type(args.evaluation_epsilon) in (int, float) and 0 <= args.evaluation_epsilon <= 1,
        "evaluation_epsilon must be a number in [0, 1]",
    )


def validate_coma_exploration(args: SimpleNamespace) -> None:
    """Check COMA's linear exploration schedule before launch or direct construction.

    Args:
        args: Merged settings with probability endpoints, duration and clock unit.

    Returns:
        None. Equal endpoints define a constant schedule. Zero disables mixing
        when both endpoints are zero.

    Raises:
        AssertionError: A retired option, invalid probability, increasing
            schedule, nonpositive or nonintegral duration, or unknown unit.
    """
    # The API can merge extra keys before Sacred sees them. An obsolete override
    # must not silently run with the new YAML defaults.
    _require(
        not hasattr(args, "coma_epsilon_schedule"),
        "coma_epsilon_schedule was removed. Set epsilon_start, epsilon_finish, "
        "epsilon_anneal_time and epsilon_anneal_unit.",
    )
    _validate_epsilon_schedule(args, "COMA")
    _require(
        args.epsilon_anneal_unit in ("episodes", "env_steps"),
        "COMA epsilon_anneal_unit must be 'episodes' or 'env_steps'",
    )


def _require_optimizer_rate(field: str, value: object) -> None:
    """Validate an active learning rate or weight decay under its actual config key.

    Args:
        field: User-facing key for the optimizer or independently trained component.
        value: Raw setting before Python float conversion or a learner fallback.

    Returns:
        None. Explicit zero rates are valid, including for a frozen actor.

    Raises:
        AssertionError: The setting is neither zero nor finite and positive in FP32.
    """
    _require(
        is_valid_optimizer_rate(value),
        f"{field} must be zero or a finite positive number in FP32",
    )


def validate_coma_returns(args: SimpleNamespace) -> None:
    """Validate how both COMA critic architectures estimate and fit returns.

    Args:
        args: Merged settings with a critic rate, fitting mode, cutoff policy and estimator.

    Returns:
        None. Only the selected estimator's horizon or trace decay is required.

    Raises:
        AssertionError: The rate, fit mode, estimator, cutoff flag or active parameter is invalid.
    """
    # A null critic rate would otherwise inherit the actor rate when a direct
    # caller bypasses experiment validation and supplies the optional override.
    _require_optimizer_rate("critic_lr", args.critic_lr)
    _require(
        args.critic_update_mode in ("sequential", "pymarl_sequential", "batch"),
        "COMA critic_update_mode must be 'sequential', 'pymarl_sequential' or 'batch'",
    )
    _require(
        args.return_estimator in ("td_lambda", "nstep"),
        "COMA return_estimator must be 'td_lambda' or 'nstep'",
    )
    _validate_bootstrap(args, nstep=args.return_estimator == "nstep")
    if args.return_estimator == "td_lambda":
        _require_unit_interval("td_lambda", args.td_lambda)


def validate_commformer_objectives(args: SimpleNamespace) -> None:
    """Validate independent CommFormer policy and value objectives.

    Args:
        args: Merged settings used by the launcher or a directly constructed learner.

    Returns:
        None. All four combinations support either rollout allocation. Target
        refreshes use the number of completed PPO batches as their only clock.

    Raises:
        AssertionError: The edge rate, a mode, hard interval or interpolation weight is invalid.
    """
    _require_optimizer_rate("edge_lr", args.edge_lr)
    _require(
        args.advantage_mode in ("per_agent", "joint"),
        "CommFormer advantage_mode must be 'per_agent' or 'joint'",
    )
    _require(
        args.critic_target_mode in ("gae", "td_target"),
        "CommFormer critic_target_mode must be 'gae' or 'td_target'",
    )
    validate_target_interval_or_tau(args.target_update_interval_or_tau)


def validate_commformer_graph(args: SimpleNamespace) -> None:
    """Validate CommFormer graph density, rollout allocation and the training schedule.

    Args:
        args: CommFormer options shared by the launcher and the graph encoder.

    Returns:
        None. The graph training fraction applies to episodes with valid decisions.
        The learner checks their actual count when an edge update is scheduled.

    Raises:
        AssertionError: A mode, graph fraction, training flag or rollout count is invalid,
            or a caller supplied the former environment-step option.
    """
    fraction = args.communication_graph_sparsity
    _require(
        type(fraction) in (int, float) and 0 < fraction <= 1,
        "communication_graph_sparsity must be a number in (0, 1]",
    )
    # Programmatic overrides can retain removed keys. A given number of environment
    # steps can represent different numbers of PPO batches, even within a single run.
    _require(
        not hasattr(args, "communication_graph_warmup_steps"),
        "communication_graph_warmup_steps was removed. Set communication_graph_warmup_rollouts "
        "to a count of PPO batches (11 for the released default, 0 to disable).",
    )
    warmup = args.communication_graph_warmup_rollouts
    _require(
        type(warmup) is int and warmup >= 0,
        "communication_graph_warmup_rollouts must be a nonnegative integer",
    )
    _require(type(args.use_bilevel) is bool, "use_bilevel must be a boolean")
    _require(
        args.bilevel_rollout_mode in ("shared", "separate"),
        "CommFormer bilevel_rollout_mode must be 'shared' or 'separate'",
    )
    graph_fraction = args.graph_training_fraction
    _require(
        type(graph_fraction) in (int, float) and 0 < graph_fraction < 1,
        "graph_training_fraction must be a number strictly between 0 and 1",
    )
    _require(type(args.clip_edge_gradients) is bool, "clip_edge_gradients must be a boolean")
    _require(
        type(args.freeze_communication_graph) is bool,
        "freeze_communication_graph must be a boolean",
    )
    if args.freeze_communication_graph:
        freeze = args.communication_graph_freeze_fraction
        _require(
            type(freeze) in (int, float) and 0 < freeze <= 1,
            "communication_graph_freeze_fraction must be a number in (0, 1]",
        )


def validate_commformer_ppo_graph_mode(mode: str) -> None:
    """Validate how CommFormer scores stored actions during PPO training.

    Args:
        mode: Graph selection rule for the policy likelihood and entropy.

    Raises:
        AssertionError: The mode selects neither the shared training graph nor
            the deterministic rollout rule.
    """
    _require(
        mode in ("original", "rollout_consistent"),
        "CommFormer ppo_graph_mode must be 'original' or 'rollout_consistent'",
    )


def validate_maddpg_teammate_actions(mode: str) -> None:
    """Validate the source of teammates' actions during MADDPG actor updates.

    Args:
        mode: Joint-action context for both shared and non-shared policies.

    Returns:
        None. Leaves the selected mode unchanged.

    Raises:
        AssertionError: The mode selects an unsupported source of teammate actions.
    """
    _require(
        mode in ("replay", "current_policy"),
        "MADDPG actor_teammate_actions must be 'replay' or 'current_policy'",
    )


def validate_maddpg_logit_penalty(value: object) -> None:
    """Validate the raw-score L2 coefficient for either MADDPG actor architecture.

    Args:
        value: Raw actor_logit_l2_coef before any conversion to a Python float.

    Returns:
        None. Numeric zero disables the entire regularization term.

    Raises:
        AssertionError: The coefficient is negative, nonnumeric or outside FP32 range.
    """
    _require(
        is_valid_optimizer_rate(value),
        "actor_logit_l2_coef must be zero or a finite positive number in FP32",
    )


def validate_maddpg_target_action_mode(mode: str) -> None:
    """Check how MADDPG target policies supply actions for critic bootstrapping.

    Args:
        mode: Next-state action rule for both shared and non-shared target policies.

    Returns:
        None. Leaves the selected mode unchanged.

    Raises:
        AssertionError: The mode selects an unsupported target action rule.
    """
    _require(
        mode in ("greedy", "gumbel_soft"),
        "MADDPG target_action_mode must be 'greedy' or 'gumbel_soft'",
    )


def validate_magic_graph_reuse_mode(mode: str) -> None:
    """Check how MAGIC carries sampled communication decisions into the loss.

    Args:
        mode: Retain live rollout outputs or reconstruct them from Gumbel noise.

    Raises:
        AssertionError: The mode does not select a supported training path.
    """
    _require(
        mode in ("original", "replay_noise"),
        "MAGIC graph_reuse_mode must be 'original' or 'replay_noise'",
    )


def validate_magic_dimensions(args: SimpleNamespace) -> None:
    """Check widths and head counts for the active MAGIC networks.

    Args:
        args: Policy settings, including the communication graph mode.

    Returns:
        None. Complete graphs have no scheduler or graph encoder to validate.

    Raises:
        AssertionError: A layer has an invalid width or no attention heads.
    """
    validate_hidden_dim(args.hidden_dim)
    # Each head has its own projection. The first round concatenates heads
    # and the second averages them, so neither count must divide hidden_dim.
    fields = ("gat_hidden_dim", "gat_num_heads", "gat_num_heads_out")
    if args.communication_graph_mode != "complete":
        fields += ("graph_encoder_output_dim", "graph_encoder_num_heads")
    for field in fields:
        size = getattr(args, field)
        _require(type(size) is int and size > 0, f"MAGIC {field} must be a positive integer")


def validate_magic_networks(args: SimpleNamespace) -> None:
    """Validate the MAGIC architecture before creating agent parameters.

    Args:
        args: Policy options shared by the launcher, controller and agent.

    Returns:
        None. Each message projection is optional in every graph mode.
        Only independent graphs consume a second scheduler input.

    Raises:
        AssertionError: Invalid graph mode, scheduler input, message switch or dimensions.
    """
    _require(
        args.communication_graph_mode in ("independent", "shared", "complete"),
        "MAGIC communication_graph_mode must be 'independent', 'shared' or 'complete'",
    )
    if args.communication_graph_mode == "independent":
        _require(
            args.second_scheduler_input in ("initial_encoding", "first_round_messages"),
            "MAGIC second_scheduler_input must be 'initial_encoding' or 'first_round_messages'",
        )
    _require(type(args.message_encoder) is bool, "MAGIC message_encoder must be a boolean")
    _require(type(args.message_decoder) is bool, "MAGIC message_decoder must be a boolean")
    validate_magic_dimensions(args)


def validate_running_normalization(args: SimpleNamespace) -> None:
    """Validate reward and return switches consumed by the selected learner.

    Args:
        args: Merged algorithm settings before allocating running statistics.

    Returns:
        None. EMC and QPLEX (including CDS) only consume the reward switch.
        Presets without running normalization need neither key.

    Raises:
        AssertionError: A switch is ambiguous or conflicts with an internal
            value normalizer that requires external scaling to stay disabled.
    """
    if args.learner in PPO_LEARNERS and args.learner != "ppo_learner":
        _require(
            args.standardise_rewards is False,
            f"{args.learner} requires standardise_rewards=False",
        )
        _require(
            args.standardise_returns is False,
            f"{args.learner} requires standardise_returns=False",
        )
        return

    reward_only = args.learner in ("emc_learner", "qplex_learner")
    if reward_only or args.learner in ON_POLICY_LEARNERS or args.learner in (
        "q_learner",
        "maddpg_learner",
    ):
        # A nonempty string such as "False" otherwise enables statistics,
        # changing both the learning targets and the required checkpoint files.
        _require(type(args.standardise_rewards) is bool, "standardise_rewards must be a boolean")
        if not reward_only:
            _require(
                type(args.standardise_returns) is bool,
                "standardise_returns must be a boolean",
            )


def validate_magic_normalization(args: SimpleNamespace) -> None:
    """Keep MAGIC's reward, return and advantage transformations independent.

    Args:
        args: Merged settings for the launcher or directly constructed learner.

    Returns:
        None. All eight boolean combinations are supported.

    Raises:
        AssertionError: A switch is ambiguous, including a nonempty string
            such as "False" that would otherwise turn normalization on.
    """
    validate_running_normalization(args)
    _require(
        type(args.standardise_advantages) is bool,
        "standardise_advantages must be a boolean",
    )


def validate_magic_config(args: SimpleNamespace) -> None:
    """Validate MAGIC's critic inputs, communication links and gradient boundaries.

    Args:
        args: Merged settings for the launcher or directly constructed controller.

    Returns:
        None. All three graph choices support either rollout recovery path.

    Raises:
        AssertionError: Invalid critic, network, normalization, recovery or truncation setting.
    """
    # MAGIC passes two feature tensors directly to the value head. Swapping in
    # a batch-based critic cannot enable a different observation layout.
    _require(
        args.critic_type == "magic_critic",
        "MAGIC requires critic_type='magic_critic' for recurrent and communicated features",
    )
    validate_magic_graph_reuse_mode(args.graph_reuse_mode)
    validate_magic_networks(args)
    validate_magic_normalization(args)
    _require(
        type(args.detach_gap) is int and args.detach_gap >= 0,
        "MAGIC detach_gap must be a nonnegative integer (0 disables truncation)",
    )


def resolve_eoi_mode(learner: str, mode: str) -> str:
    """Resolve the EOI preset after the learner and mode overrides have been merged.

    Args:
        learner: Selected MAA2C or QMIX learner registry key.
        mode: Explicit integration or the learner-dependent "auto" setting.

    Returns:
        The concrete mode to record in experiment and checkpoint metadata.

    Raises:
        AssertionError: The mode is unknown or incompatible with the learner.
    """
    _require(
        learner in ("actor_critic_learner", "q_learner"),
        "EOI requires learner='actor_critic_learner' (MAA2C) or 'q_learner' (QMIX)",
    )
    if mode == "auto":
        return "exploration" if learner == "q_learner" else "reward_shaping"
    _require(
        mode in ("reward_shaping", "exploration", "auxiliary_gradient"),
        "eoi_mode must be 'auto', 'reward_shaping', 'exploration' or 'auxiliary_gradient'",
    )
    _require(
        mode != "auxiliary_gradient" or learner == "q_learner",
        "eoi_mode='auxiliary_gradient' requires QMIX (learner='q_learner')",
    )
    return mode


def validate_eoi_config(args: SimpleNamespace) -> str:
    """Check active EOI settings without mutating a preset during grid validation.

    Args:
        args: Merged settings used by the launcher, learner or standalone explorer.

    Returns:
        Effective mode for training and checkpoint compatibility.

    Raises:
        AssertionError: The learner, mode, controller or active hyperparameter is invalid.
    """
    mode = resolve_eoi_mode(args.learner, args.eoi_mode)
    _require_optimizer_rate("eoi_lr", args.eoi_lr)
    # Only exploration and auxiliary gradients train an intrinsic value network.
    if mode != "reward_shaping":
        _require_optimizer_rate("ivf_lr", args.ivf_lr)
    if args.learner == "q_learner":
        _require(args.mixer == "qmix", "EOI with q_learner requires mixer='qmix'")
        _require(
            args.obs_individual_obs is False,
            "EOI with QMIX requires obs_individual_obs=False because it has no separate critic",
        )
    _require(
        type(args.eoi_batch_size) is int and args.eoi_batch_size > 0,
        "eoi_batch_size must be a positive integer",
    )
    _require(
        isinstance(args.eoi_log_prob_mode, str)
        and args.eoi_log_prob_mode in ("original", "logits"),
        "EOI eoi_log_prob_mode must be 'original' or 'logits'",
    )
    if mode == "auxiliary_gradient":
        _require(
            args.mac in ("basic_mac", "non_shared_mac"),
            "EOI auxiliary_gradient requires a controller that records QMIX action values",
        )
        _require_nonnegative_weight(
            "eoi_auxiliary_gradient_coef",
            args.eoi_auxiliary_gradient_coef,
        )
    elif mode == "reward_shaping":
        _require_nonnegative_weight("eoi_intrinsic_reward_coef", args.eoi_intrinsic_reward_coef)
    else:
        # The scalar auxiliary IVF uses the task discount and QMIX schedule.
        # Only the exploration IVF has its own discount and soft target update.
        _require_unit_interval("ivf_gamma", args.ivf_gamma)
        _require_unit_interval("ivf_target_update_coef", args.ivf_target_update_coef)
        for key, probability in (
            ("eoi_exploration_episode_prob", args.eoi_exploration_episode_prob),
            ("eoi_action_override_prob", args.eoi_action_override_prob),
        ):
            _require(
                type(probability) in (float, int) and 0 <= probability <= 1,
                f"{key} must be a probability in [0, 1]",
            )
    return mode


def validate_maven_bandit_log_prob_mode(mode: str) -> None:
    """Check MAVEN replay scoring before launch or direct bandit construction.

    Args:
        mode: How to compute the log probability of a previously sampled skill.

    Returns:
        None. The choice applies only to bandit training.

    Raises:
        AssertionError: The mode is unknown.
    """
    _require(
        isinstance(mode, str) and mode in ("original", "logits"),
        "MAVEN bandit_log_prob_mode must be 'original' or 'logits'",
    )


def validate_maven_bandit(args: SimpleNamespace) -> None:
    """Validate the skill sampler and its replay updates before construction.

    Args:
        args: MAVEN settings shared by training, grid search and the bandit.

    Returns:
        None. Single-skill policies and sampling more rows than the number of
        retained records are both supported.

    Raises:
        AssertionError: A count, replay scoring mode or regularizer is invalid.
    """
    validate_maven_bandit_log_prob_mode(args.bandit_log_prob_mode)
    # A zero-capacity deque silently discards every example. Each collection
    # needs at least one update because the last minibatch supplies the entropy
    # report. Sampling uses replacement, so capacity need not cover a full batch.
    for key, count in (
        ("num_latent_skills", args.num_latent_skills),
        ("bandit_buffer_size", args.bandit_buffer_size),
        ("bandit_batch_size", args.bandit_batch_size),
        ("bandit_update_epochs", args.bandit_update_epochs),
    ):
        _require(type(count) is int and count > 0, f"MAVEN {key} must be a positive integer")
    _require_signed_weight("bandit_entropy_coef", args.bandit_entropy_coef)


def _require_signed_weight(key: str, coefficient: object) -> None:
    """Check the magnitude of a loss weight multiplied into an FP32 tensor.

    Args:
        key: Configuration field to identify in the error message.
        coefficient: Original signed scalar before conversion to tensor precision.

    Returns:
        None. Preserve the configured sign and allow explicit zero for ablations.

    Raises:
        AssertionError: A nonnumeric value, overflow or underflow would corrupt
            the loss or silently disable it.
    """
    _require(
        isinstance(coefficient, Real)
        and not isinstance(coefficient, bool)
        and is_valid_optimizer_rate(abs(coefficient)),
        f"{key} must be zero or a finite nonzero number in FP32",
    )


def validate_maven_networks(args: SimpleNamespace) -> None:
    """Check the latent policy, mixer and trajectory classifier before allocation.

    Args:
        args: Merged MAVEN network settings and mutual-information weight.

    Returns:
        None. The discriminator depth counts hidden layers only. Even at zero
        loss weight the network is built, saved and evaluated for diagnostics.

    Raises:
        AssertionError: A dimension or depth is not a positive integer or the
            mutual-information weight is invalid in FP32.
    """
    # The classifier builds its first hidden layer unconditionally and then
    # adds depth - 1 layers. Accepting zero would record the wrong architecture
    # in the experiment settings and checkpoint metadata.
    for key, width in (
        ("hidden_dim", args.hidden_dim),
        ("num_latent_skills", args.num_latent_skills),
        ("mixing_embed_dim", args.mixing_embed_dim),
        ("trajectory_encoder_hidden_dim", args.trajectory_encoder_hidden_dim),
        ("discriminator_hidden_dim", args.discriminator_hidden_dim),
        ("discriminator_num_layers", args.discriminator_num_layers),
    ):
        _require(type(width) is int and width > 0, f"MAVEN {key} must be a positive integer")
    _require_signed_weight("mutual_information_loss_coef", args.mutual_information_loss_coef)


def validate_ices_kl_mode(mode: str) -> None:
    """Check the ICES reward convention before allocating world models.

    Args:
        mode: Configured intrinsic score formula.

    Raises:
        AssertionError: The mode does not select a supported formula.
    """
    _require(
        mode in ("original", "standard"),
        "ICES intrinsic_kl_mode must be 'original' or 'standard'",
    )


def validate_ices_intrinsic_schedule(args: SimpleNamespace) -> None:
    """Check ICES action mixing before launch or direct controller construction.

    Args:
        args: Merged settings for the intrinsic policy's initial probability and floor.

    Returns:
        None. Equal endpoints keep the probability constant, including zero.

    Raises:
        AssertionError: An endpoint is outside [0, 1], is nonnumeric or Boolean,
            or the floor exceeds the initial probability.
    """
    start = args.intrinsic_action_prob_start
    finish = args.intrinsic_action_prob_finish
    for key, value in (
        ("intrinsic_action_prob_start", start),
        ("intrinsic_action_prob_finish", finish),
    ):
        _require(
            isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= 1,
            f"ICES {key} must be a number in [0, 1]",
        )
    # The controller applies the floor from the first decision. A higher floor
    # would silently replace the requested start for the entire training run.
    _require(
        finish <= start,
        "ICES intrinsic_action_prob_finish must be at most intrinsic_action_prob_start. "
        "Set both to 0 to disable intrinsic action selection.",
    )


def validate_ices_returns(args: SimpleNamespace) -> None:
    """Check ICES's choice of trace target and its additive reward offset.

    Args:
        args: Merged settings used by the extrinsic Q learner.

    Returns:
        None. Both estimators use the same trace coefficient. The step
        offset is signed and an explicit zero leaves the reward unchanged.

    Raises:
        AssertionError: The switch is ambiguous, lambda is outside [0, 1]
            or the offset would overflow or underflow in FP32.
    """
    # A quoted "False" is truthy and would enable the recorded-action
    # correction even though the experiment requested plain TD(lambda).
    _require(type(args.q_lambda) is bool, "ICES q_lambda must be a boolean")
    _require_unit_interval("td_lambda", args.td_lambda)
    _require_signed_weight("extrinsic_step_penalty", args.extrinsic_step_penalty)


def validate_ices_learner_optimizer(args: SimpleNamespace) -> None:
    """Check ICES overrides before an omitted value can select a different optimizer rate.

    Args:
        args: Merged ICES settings for the extrinsic and both intrinsic optimizers.

    Returns:
        None. The baseline uses its own epsilon and learning rate.

    Raises:
        AssertionError: Either intrinsic learning rate is invalid.
        ValueError: The learner epsilon is invalid in FP32.
    """
    # The shared factory treats None as "use the learner default". These
    # settings are required, so null must not select lr or the baseline epsilon.
    _require_optimizer_rate("intrinsic_actor_lr", args.intrinsic_actor_lr)
    _require_optimizer_rate("intrinsic_critic_lr", args.intrinsic_critic_lr)
    validate_optimizer_epsilon(args.learner_optim_eps, "learner_optim_eps")


def validate_ices_world_dimensions(args: SimpleNamespace) -> None:
    """Require a state-dependent predictor with nonempty actions and latent features.

    Args:
        args: Merged ICES settings for the baseline, priors and decoder.

    Returns:
        None. Even with zero world updates, both priors still compute
        intrinsic rewards from the global and masked joint actions.

    Raises:
        AssertionError: A width is zero, negative or not an integer.
    """
    # Empty embeddings erase the only action input. A zero-width Gaussian
    # leaves the influence calculation averaging an empty axis in both KL
    # modes. A zero hidden width leaves only the output biases.
    for key, width in (
        ("hidden_dim", args.hidden_dim),
        ("world_action_embed_dim", args.world_action_embed_dim),
        ("world_latent_dim", args.world_latent_dim),
    ):
        _require(type(width) is int and width > 0, f"ICES {key} must be a positive integer")


def validate_ices_world_schedule(args: SimpleNamespace) -> None:
    """Check ICES world training before launch or direct explorer construction.

    Args:
        args: Merged ICES settings for the alternating global and local models.

    Returns:
        None. A factor of one keeps the rate constant. Zero steps skip world training.

    Raises:
        AssertionError: A rate, mode, decay factor, prediction horizon or step count is invalid.
    """
    # Pyro creates its optimizers lazily outside the shared Adam/RMSprop factory.
    _require_optimizer_rate("world_lr", args.world_lr)
    _require_optimizer_rate("world_baseline_lr", args.world_baseline_lr)
    _require(
        args.world_lr_decay_mode in ("original", "env_steps"),
        "ICES world_lr_decay_mode must be 'original' or 'env_steps'",
    )
    # ClippedAdam multiplies the rate by factor**(1 / planned_steps) before
    # the first update in original mode. A zero factor freezes both variational
    # models immediately while the separately optimized baselines keep learning.
    # In env_steps mode the same factor sets the rate relative to world_lr at t_max.
    factor = args.world_lr_decay_factor
    _require(
        isinstance(factor, Real) and not isinstance(factor, bool) and 0 < factor <= 1,
        "ICES world_lr_decay_factor must be a number in (0, 1] for both schedules",
    )
    # The horizon counts prediction offsets starting at one. It also enters
    # the original schedule's denominator even when no replay draws are requested.
    horizon = args.world_prediction_horizon
    _require(
        type(horizon) is int and horizon > 0,
        "ICES world_prediction_horizon must be a positive integer",
    )
    steps = args.world_train_steps
    _require(
        type(steps) is int and steps >= 0,
        "ICES world_train_steps must be a nonnegative integer",
    )


def validate_maser_subgoals(args: SimpleNamespace) -> None:
    """Check MASER's goal selection and learned distance network.

    Args:
        args: Merged settings for the launcher or standalone MASER learner.

    Returns:
        None. Either individual utility or team utility alone can select goals.

    Raises:
        AssertionError: The mixture is outside the unit interval or the distance
            encoder cannot use its configured hidden width.
    """
    # The per-agent score uses alpha for individual Q and 1-alpha for the
    # team's per-agent share. Outside [0, 1] one contribution changes sign.
    _require_unit_interval(
        "maser_subgoal_individual_q_weight",
        args.maser_subgoal_individual_q_weight,
    )
    # With no hidden units every observation produces the same output bias.
    # All pairwise distances then vanish, including the shaping signal.
    width = args.distance_embed_dim
    _require(
        type(width) is int and width > 0,
        "MASER distance_embed_dim must be a positive integer",
    )


def validate_maser_losses(args: SimpleNamespace) -> None:
    """Validate MASER's shaping coefficient, loss weights and reduction rule.

    Args:
        args: Merged settings used by the launcher or standalone MASER learner.

    Returns:
        None. A zero shaping coefficient leaves task rewards unchanged. The three
        nonnegative auxiliary weights can independently disable their terms.

    Raises:
        AssertionError: A nested weight, unknown reduction, or invalid coefficient
            would change the intended objective.
    """
    # Programmatic overrides may still contain the former shared multiplier.
    # Silently ignoring it would reinterpret the other three weights at a new scale.
    _require(
        not hasattr(args, "maser_auxiliary_loss_coef"),
        "maser_auxiliary_loss_coef was removed. Multiply the old individual TD weight "
        "by 0.001 and the old exploration and distance weights by "
        "0.001 * maser_auxiliary_loss_coef. See maser.yaml.",
    )
    _require(
        args.maser_loss_aggregation in ("original", "paper"),
        "maser_loss_aggregation must be 'original' or 'paper'",
    )
    # Distances enter both the team and individual rewards before TD regression.
    # Preserve the sign of the shaping experiment while checking representability
    # at tensor precision. The three loss weights remain nonnegative penalties.
    _require_signed_weight("maser_intrinsic_reward_coef", args.maser_intrinsic_reward_coef)
    for key, value in (
        ("maser_individual_td_loss_coef", args.maser_individual_td_loss_coef),
        ("maser_exploration_loss_coef", args.maser_exploration_loss_coef),
        ("maser_distance_loss_coef", args.maser_distance_loss_coef),
    ):
        _require_nonnegative_weight(key, value)


def validate_double_q_flag(double_q: bool) -> None:
    """Require a boolean action selector before evaluating its truth value.

    Args:
        double_q: True for online selection or False for target-network selection.

    Returns:
        None. Neither numeric switches nor strings are converted to booleans.

    Raises:
        AssertionError: The setting is ambiguous, including the truthy string "False".
    """
    _require(type(double_q) is bool, "double_q must be a boolean")


# MASER exposes the selector check to callers that only have the flag.
validate_maser_double_q = validate_double_q_flag


def validate_double_q(args: SimpleNamespace) -> None:
    """Check which network selects the next action before computing target values.

    Args:
        args: Settings for a learner with a configurable action selector for
            bootstrapping. ICES always selects with its own fixed rule.

    Returns:
        None. True selects with the online network and False with the target.
        Both branches evaluate the selected action using the target network.

    Raises:
        AttributeError: A required learner setting is missing.
        AssertionError: The choice is ambiguous or the learner requires Double Q.
    """
    validate_double_q_flag(args.double_q)
    if args.name == "cds":
        _require(args.double_q, "CDS requires double_q=True for its sequence targets")
    if args.learner == "emc_learner":
        _require(args.double_q, "EMC requires double_q=True for its sequence targets")
    if args.learner in ("qplex_learner", "emc_learner") and args.mixer == "qplex_qatten":
        _require(args.double_q, "qplex_qatten requires double_q=True in the current learners")


def validate_maser_reward_allocation(mode: str) -> None:
    """Check how MASER divides the shaped team reward among agents.

    Args:
        mode: Allocation rule shared by the launcher and standalone learner.

    Raises:
        AssertionError: The mode selects neither the released code nor Equation 4.
    """
    _require(
        mode in ("original", "paper"),
        "maser_reward_allocation must be 'original' or 'paper'",
    )


def validate_predator_prey_progress(args: SimpleNamespace) -> None:
    """Check the pursuit bonus before launching workers or building a learner.

    Args:
        args: Merged algorithm settings and the effective Gymma scenario.

    Returns:
        None. Disabled shaping needs no pursuit-specific settings.

    Raises:
        AssertionError: Invalid switch, learner, scenario or discount.
        ValueError: The team reward reduction is unknown.
    """
    _require(
        type(args.mpe_predator_prey_progress) is bool,
        "mpe_predator_prey_progress must be a boolean",
    )
    if not args.mpe_predator_prey_progress:
        return
    _require(
        args.name in ("qmix", "updet")
        and args.learner == "q_learner"
        and args.env == "gymma"
        and mpe_scenario(args.env_args["key"], args.env_args) == "cooperative_predator_prey",
        "mpe_predator_prey_progress=True requires QMIX or UPDeT with Gymma "
        "CooperativePredatorPrey. Check env_args.key and any scenario_name override.",
    )
    validate_gymma_reward_scalarisation(args.env_args["reward_scalarisation"])
    _require_unit_interval("gamma", args.gamma)


def validate_qmix_config(args: SimpleNamespace) -> None:
    """Validate the dimensions used to mix agent values into a joint action value.

    A zero-width mixing layer removes the path from the agents' values to the team
    value. A one-layer hypernetwork projects the state directly to mixing weights.
    Only the two-layer variant needs a hidden width between the projections.

    Args:
        args: QMIX settings supplied by the selected algorithm preset and overrides.

    Returns:
        None. Validation leaves the preset and its target-update schedule unchanged.

    Raises:
        AttributeError: A setting required by the selected architecture is missing.
        AssertionError: A width is not a positive integer or the depth is unsupported.
    """
    _require(
        type(args.hypernet_layers) is int and args.hypernet_layers in (1, 2),
        "QMIX requires hypernet_layers to be the integer 1 or 2",
    )
    _require(
        type(args.mixing_embed_dim) is int and args.mixing_embed_dim > 0,
        "QMIX requires mixing_embed_dim to be a positive integer",
    )
    if args.hypernet_layers == 2:
        _require(
            type(args.hypernet_hidden_dim) is int and args.hypernet_hidden_dim > 0,
            "QMIX with hypernet_layers=2 requires hypernet_hidden_dim to be a positive integer",
        )


def validate_qtran_mixer(args: SimpleNamespace) -> None:
    """Check QTRAN's two joint-action encodings and their network dimensions.

    Args:
        args: Settings for a QTRAN joint value and state baseline.

    Returns:
        None. Both architectures use the mixer width. Only the history encoder
        also needs the agent width.

    Raises:
        AttributeError: A required setting is missing.
        AssertionError: The architecture, depth or an active width is unsupported.
    """
    _require(
        args.qtran_arch in ("qtran_paper", "coma_critic"),
        "QTRAN qtran_arch must be qtran_paper or coma_critic",
    )
    _require(args.network_size in ("small", "big"), "QTRAN network_size must be small or big")
    _require(
        type(args.mixing_embed_dim) is int and args.mixing_embed_dim > 0,
        "QTRAN mixing_embed_dim must be a positive integer",
    )
    if args.qtran_arch == "qtran_paper":
        _require(
            type(args.hidden_dim) is int and args.hidden_dim > 0,
            "QTRAN hidden_dim must be a positive integer",
        )


def _require_nonnegative_weight(key: str, weight: object) -> None:
    """Check a penalty before multiplying it into an FP32 training tensor.

    Args:
        key: Name of the setting in the merged configuration.
        weight: Original scalar, before conversion to a Python float.

    Returns:
        None. Explicit zero disables the term. A positive nonzero weight must
        survive the same FP32 conversion as a learning rate.

    Raises:
        AssertionError: The weight is ambiguous, negative, or outside FP32 range.
    """
    _require(
        is_valid_optimizer_rate(weight),
        f"{key} must be zero or a finite positive number in FP32",
    )


def validate_qtran_config(args: SimpleNamespace) -> None:
    """Reject unsupported QTRAN objectives before allocating the mixer.

    Args:
        args: Settings supplied through the launcher or the learner registry.

    Returns:
        None. Both supported joint-action encodings implement QTRAN-base.

    Raises:
        AttributeError: A required setting is missing.
        AssertionError: The requested mixer or constraint penalty is invalid.
    """
    _require(args.mixer == "qtran_base", "QTRAN requires mixer='qtran_base'")
    validate_qtran_mixer(args)
    # These are penalties on squared residuals. Negative coefficients reward
    # constraint violations. A non-finite multiplier can corrupt even a zero loss.
    _require_nonnegative_weight("opt_loss", args.opt_loss)
    _require_nonnegative_weight("nopt_min_loss", args.nopt_min_loss)


def validate_simple_advantage_depth(depth: int) -> None:
    """Check Qatten's non-attention advantage network before constructing its layers.

    Args:
        depth: Number of layers in each state-action weight network.

    Returns:
        None. The simple branch supports a linear map or one hidden layer.

    Raises:
        AssertionError: The requested depth is not the integer 1 or 2.
    """
    _require(
        type(depth) is int and depth in (1, 2),
        "qplex_qatten with use_advantage_attention=False requires adv_hypernet_layers=1 or 2",
    )


def validate_qplex_values(args: SimpleNamespace, *, qatten: bool) -> None:
    """Check the value networks built by the selected QPLEX mixer.

    Both mixers build state projections with hypernet_hidden_dim. Qatten also
    stacks one set of attention weights per value head. Each head projects
    queries and keys to mixing_embed_dim features. Value attention stays
    active even when the advantage branch uses no attention. Its key mode
    determines whether the input projection needs one extra column per agent.

    Args:
        args: Mixer settings from QPLEX, CDS or EMC.
        qatten: Whether the value network uses Qatten.

    Returns:
        None. Plain QPLEX ignores the Qatten-only settings.

    Raises:
        AssertionError: An active width or head count is not a positive integer,
            the attention key mode is unsupported, or the retired flag was supplied.
    """
    _require(
        type(args.hypernet_hidden_dim) is int and args.hypernet_hidden_dim > 0,
        "QPLEX requires hypernet_hidden_dim to be a positive integer",
    )
    if qatten:
        # API overrides can still supply the old flag alongside the preset's mode.
        # Ignoring True would silently train a different mixer with state-only keys.
        _require(
            not hasattr(args, "include_q_values_in_attention_keys"),
            "include_q_values_in_attention_keys was removed. Use attention_key_mode='state' "
            "for False or 'selected_q' for True.",
        )
        _require(
            isinstance(args.attention_key_mode, str)
            and args.attention_key_mode in ("state", "selected_q"),
            "qplex_qatten requires attention_key_mode to be 'state' or 'selected_q'",
        )
        _require(
            type(args.mixing_embed_dim) is int and args.mixing_embed_dim > 0,
            "qplex_qatten requires mixing_embed_dim to be a positive integer",
        )
        _require(
            type(args.mixer_attention_heads) is int and args.mixer_attention_heads > 0,
            "qplex_qatten requires mixer_attention_heads to be a positive integer",
        )


def validate_qplex_advantage(args: SimpleNamespace, *, attention: bool) -> None:
    """Check the network that weights each agent's advantage.

    A single linear projection needs no hidden width. At greater depths PyTorch
    can construct a zero-width hidden layer and still produce finite outputs
    from the final biases alone. The weights then lose their dependence on the
    state and joint action, even though the optimizer can continue to step.

    Args:
        args: Mixer settings from QPLEX, CDS or EMC.
        attention: Whether to build the multi-head network or the simple network.

    Returns:
        None. Only the multi-head network consumes advantage_attention_heads.

    Raises:
        AssertionError: The branch selection, depth, width or head count is invalid.
    """
    _require(
        type(attention) is bool,
        "qplex_qatten requires use_advantage_attention to be True or False",
    )
    depth = args.adv_hypernet_layers
    if attention:
        _require(
            type(depth) is int and depth in (1, 2, 3),
            "QPLEX advantage attention requires adv_hypernet_layers to be 1, 2 or 3 (integer)",
        )
        heads = args.advantage_attention_heads
        _require(
            type(heads) is int and heads > 0,
            "QPLEX requires advantage_attention_heads to be a positive integer",
        )
    else:
        validate_simple_advantage_depth(depth)
    if depth > 1:
        width = args.advantage_hypernet_hidden_dim
        _require(
            type(width) is int and width > 0,
            "QPLEX requires advantage_hypernet_hidden_dim to be a positive integer",
        )


def validate_qplex_config(args: SimpleNamespace, *, qatten: bool) -> None:
    """Check both branches before allocating any mixer layers or image encoders.

    Args:
        args: Merged settings for a run that uses a QPLEX mixer.
        qatten: The actual mixer variant. Direct callers may construct either
            class from the same preset regardless of its mixer registry key.

    Returns:
        None. Plain QPLEX always uses advantage attention. Only Qatten can opt out.

    Raises:
        AttributeError: A setting required by the selected architecture is missing.
        AssertionError: An active architecture setting is invalid.
    """
    validate_qplex_values(args, qatten=qatten)
    validate_qplex_advantage(args, attention=args.use_advantage_attention if qatten else True)


def validate_run_settings(args: SimpleNamespace) -> None:
    """Resolve the constraints on execution mode before opening any output writer.

    A nonempty string such as "False" is truthy in Python. Letting it select
    evaluation can skip training and its W&B resume check. Letting it enable a
    writer can create an unwanted run before the first environment is built.
    Apply these checks to each grid combination and again at the run boundary.

    Args:
        args: Merged settings before SDK initialization or worker startup.

    Returns:
        None. Evaluation and recording use separate runs, even with a model checkpoint.

    Raises:
        ValueError: A switch, checkpoint request, recording or resume is invalid,
            or training would combine opposing MPE rewards without explicit consent.
    """
    for field in (
        "allow_mpe_combined_reward",
        "evaluate",
        "save_replay",
        "save_video",
        "render",
        "save_model",
        "save_replay_buffer",
        "use_tensorboard",
    ):
        if type(getattr(args, field)) is not bool:
            raise ValueError(f"{field} must be a boolean")
    if not isinstance(args.wandb, dict) or type(args.wandb.get("enable")) is not bool:
        raise ValueError("wandb.enable must be a boolean")
    if args.wandb["enable"] and type(args.wandb.get("resume")) is not bool:
        raise ValueError("wandb.resume must be a boolean")

    if not isinstance(args.checkpoint_path, (str, os.PathLike)):
        raise ValueError("checkpoint_path must be a directory path or an empty string")
    if checked_load_step(args.load_step) and not args.checkpoint_path:
        raise ValueError("A positive load_step requires checkpoint_path")
    evaluating = args.evaluate or args.save_replay or args.save_video
    if evaluating and not args.checkpoint_path:
        raise ValueError("Evaluation and recording require a nonempty checkpoint_path")
    if args.save_video and (type(args.video_fps) is not int or args.video_fps < 1):
        raise ValueError("video_fps must be a positive integer")
    if args.save_replay_buffer and not (args.save_model or args.checkpoint_path):
        raise ValueError("save_replay_buffer requires save_model or a checkpoint_path to resume")
    # A checkpoint path alone resumes training. Only standalone evaluation
    # and recording avoid optimizing the scalar reward shared by both sides.
    if (
        not evaluating
        and args.env == "gymma"
        and not args.allow_mpe_combined_reward
        and mpe_has_opposing_roles(args.env_args)
    ):
        raise ValueError(
            f"Training with env_args.key={args.env_args['key']} would combine rewards "
            "from opposing MPE roles. Both 'sum' and 'mean' give all agents one objective. "
            "Set allow_mpe_combined_reward=True to train on that objective."
        )
    if not args.checkpoint_path or evaluating:
        return
    if args.wandb["enable"] and args.wandb["resume"] is not True:
        raise ValueError(
            "Resuming training with W&B enabled requires wandb.resume=True. "
            "Set wandb.resume=True or disable W&B with wandb.enable=False."
        )


def _validate_collection_schedule(args: SimpleNamespace) -> None:
    """Check storage dimensions, loop counts and the training step budget.

    Args:
        args: Merged settings for a single run or a grid combination.

    Returns:
        None. A zero budget still permits setup without collecting a rollout.
        Standalone evaluation and recording ignore training step thresholds.

    Raises:
        AssertionError: A count, storage bound or active step threshold is invalid.
    """
    # These settings index tensors, count episodes or feed range(). A positive
    # float can pass a bounds check and then fail after an expensive rollout.
    for field, count in (
        ("batch_size_run", args.batch_size_run),
        ("batch_size", args.batch_size),
        ("buffer_size", args.buffer_size),
        ("training_updates_per_collection", args.training_updates_per_collection),
        ("test_nepisode", args.test_nepisode),
    ):
        _require(type(count) is int and count > 0, f"{field} must be a positive integer")
    if args.runner == "episode":
        _require(args.batch_size_run == 1, "The episode runner requires batch_size_run=1")
    _require(args.batch_size <= args.buffer_size, "Require 0 < batch_size <= buffer_size")
    burn_in = args.replay_burn_in_episodes
    _require(
        type(burn_in) is int and 0 <= burn_in <= args.buffer_size,
        "replay_burn_in_episodes must be an integer between 0 and buffer_size",
    )
    if args.evaluate or args.save_replay or args.save_video:
        return

    # These use comparisons with the step counter. Zero triggers every
    # opportunity, while NaN can silently suppress all intermediate events.
    # A disabled checkpoint writer never reads its interval.
    thresholds = {
        "t_max": args.t_max,
        "log_interval": args.log_interval,
        "runner_log_interval": args.runner_log_interval,
        "learner_log_interval": args.learner_log_interval,
    }
    if args.save_model:
        thresholds["save_model_interval"] = args.save_model_interval
    for field, value in thresholds.items():
        _require(
            type(value) in (int, float) and 0 <= value < math.inf,
            f"{field} must be a finite nonnegative number of environment steps",
        )
    # Periodic evaluation divides by this interval, so zero is invalid here.
    _require(
        type(args.test_interval) in (int, float) and 0 < args.test_interval < math.inf,
        "test_interval must be a finite positive number of environment steps",
    )


def validate_algorithm_config(args: SimpleNamespace) -> None:
    """Check component contracts before constructing environments or networks.

    These checks cover combinations whose tensor or rollout interfaces are
    incompatible. They do not fill in missing settings or choose alternatives:
    defaults belong in YAML, and a missing required field raises AttributeError.
    Environment-dependent shapes are checked by the components after construction.

    Args:
        args (SimpleNamespace): Merged default, algorithm, environment, and command-line
            settings. Environment-provided dimensions are not required yet.

    Returns:
        None: The configuration is left unchanged.

    Raises:
        AssertionError: A component setting, return parameter or collection schedule is invalid.
        AttributeError: A required configuration field is missing.
        ValueError: An optimizer setting, gradient clipping setting, PPO epoch count,
            device flag, CNN setting, environment setting, update schedule, run mode, recording,
            checkpoint request or W&B resume is invalid.
    """
    # Grid search and training validate the same keys before opening environments.
    validate_run_settings(args)
    validate_predator_prey_progress(args)
    validate_device_flags(vars(args))
    validate_agent_observations(agent_id=args.obs_agent_id, last_action=args.obs_last_action)
    if args.env == "gymma":
        validate_gymma_reward_scalarisation(args.env_args["reward_scalarisation"])
        mpe_scenario_options(
            mpe_scenario(args.env_args["key"], args.env_args),
            args.env_args["mpe_spread_exclude_self_collisions"],
            args.env_args["mpe_world_comm_food_proximity"],
            args.env_args["mpe_multi_speaker_listener_linear_cutoff"],
            args.env_args["mpe_climbing_spread_require_overlap"],
            args.env_args["mpe_double_spread_unique_agents"],
            args.env_args["mpe_predator_prey_avoid_initial_capture"],
            prefer_shared=args.env_args["mpe_climbing_spread_prefer_shared"],
            avoid_initial_bonus=args.env_args["mpe_multi_speaker_listener_avoid_initial_bonus"],
            double_start=args.env_args["mpe_double_spread_avoid_positive_start"],
            climbing_start=args.env_args["mpe_climbing_spread_avoid_positive_start"],
            adversary_start=args.env_args["mpe_simple_adversary_avoid_positive_start"],
            tag_start=args.env_args["mpe_simple_tag_avoid_positive_start"],
            world_comm_start=args.env_args["mpe_world_comm_avoid_positive_start"],
            sparse_capture=args.env_args["mpe_sparse_predator_prey_avoid_initial_capture"],
        )
        validate_gymma_msg_bits(args.env_args["key"], args.env_args["msg_bits"], args.env_args)
        validate_lbf_action_mask(args.env_args["key"], args.env_args["lbf_action_mask"])
        validate_lbf_food_placement(
            args.env_args["key"],
            args.env_args["lbf_food_placement"],
            args.env_args,
        )
        validate_lbf_v3_loading(
            args.env_args["key"],
            args.env_args["lbf_v3_loading"],
            args.env_args,
        )
        validate_rware_request_replacement(
            args.env_args["key"],
            args.env_args["rware_request_replacement"],
        )
    elif args.env == "capturetarget":
        validate_capture_probabilities(
            args.env_args["target_flick_prob"],
            args.env_args["agent_trans_noise"],
            args.env_args["tgt_trans_noise"],
        )
        for field in (
            "obs_one_hot",
            "tgt_avoid_agent",
            "avoid_initial_capture",
            "tgt_wrapped_distance",
            "tgt_avoid_all_agents",
        ):
            if type(args.env_args[field]) is not bool:
                raise ValueError(f"env_args.{field} must be a boolean")
    elif args.env == "boxpushing":
        for field in (
            "random_init",
            "observe_initial_cell",
            "avoid_initial_overlap",
            "simultaneous_moves",
        ):
            if type(args.env_args[field]) is not bool:
                raise ValueError(f"env_args.{field} must be a boolean")
    elif args.env == "pettingzoo" and args.env_args["trainable_cnn"] is True:
        validate_trainable_cnn_options(args.cnn_features_dim, args.cnn_microbatch_size)
        # A raw-image token's width is known before launching workers. Vector
        # widths come from the environment and are checked at model construction.
        if args.learner == "commformer_learner":
            validate_transformer_input(args.cnn_features_dim, mat_dec=False)
        elif args.learner == "mat_learner" and not args.obs_agent_id:
            validate_transformer_input(args.cnn_features_dim, mat_dec=True)
        elif args.learner == "happo_learner":
            validate_happo_image_state(args.obs_individual_obs)
    optimizer_spec(args.optimizer)
    _require_optimizer_rate("lr", args.lr)
    _require_optimizer_rate("weight_decay", args.weight_decay)
    validate_optimizer_epsilon(args.optim_eps)
    # Only the learner reads optim_alpha. Auxiliary RMSprop groups have their own decay.
    if args.optimizer == "rmsprop":
        validate_rmsprop_alpha(args.optim_alpha)
    if args.learner == "ices_learner":
        validate_ices_learner_optimizer(args)
    validate_gradient_clipping(args)
    validate_policy_loss_weights(args)
    validate_running_normalization(args)
    if args.name in ("cds", "commformer", "emc", "eoi", "ices", "maven"):
        optimizer_spec(args.aux_optimizer, "aux_optimizer")

    _require(args.runner in ("episode", "parallel"), "runner must be episode or parallel")
    _validate_collection_schedule(args)
    _require_unit_interval("gamma", args.gamma)
    if args.learner == "actor_critic_learner":
        _validate_bootstrap(args, nstep=True)
    elif args.learner == "ices_learner":
        validate_ices_returns(args)

    if args.learner in ("q_learner", "actor_critic_learner", "coma_learner"):
        validate_target_update(args)
    elif args.learner in ("ppo_learner", "maddpg_learner"):
        validate_target_interval_or_tau(args.target_update_interval_or_tau)
    elif args.learner in _EPISODE_TARGET_LEARNERS:
        validate_target_interval_episodes(args.target_update_interval_episodes)

    if args.learner in ON_POLICY_LEARNERS and args.training_updates_per_collection != 1:
        message = f"{args.learner} requires training_updates_per_collection=1."
        if args.learner in PPO_LEARNERS:
            message += " Use ppo_epochs to optimize the same rollout more than once."
        raise ValueError(message)
    if args.name == "updet":
        validate_updet_architecture(args)
        _require(args.obs_individual_obs is False, "UPDeT requires obs_individual_obs=False")
        _require(not args.obs_agent_id, "UPDeT requires obs_agent_id=False")
        _require(not args.obs_last_action, "UPDeT requires obs_last_action=False")

    # Q learners consume unnormalized action values; policy learners consume
    # probabilities produced from logits. Swapping them silently changes the loss.
    uses_critic = args.learner in ON_POLICY_LEARNERS or args.learner == "maddpg_learner"
    if args.learner in _Q_LEARNERS:
        _require(
            args.agent_output_type == "q",
            f"{args.learner} requires agent_output_type='q'",
        )
        _require(
            args.action_selector == "epsilon_greedy",
            f"{args.learner} requires action_selector='epsilon_greedy'",
        )
        validate_epsilon_greedy(args)
        if args.learner != "ices_learner":
            validate_double_q(args)
    elif uses_critic:
        _require(
            args.agent_output_type == "pi_logits",
            f"{args.learner} requires agent_output_type='pi_logits'",
        )
        # MADDPG samples Gumbel-Softmax actions internally and has no selector.
        if args.learner != "maddpg_learner":
            _require(
                args.action_selector == "soft_policies",
                f"{args.learner} requires action_selector='soft_policies'",
            )
            # MAT-Dec and CommFormer choose actions inside the transformer.
            if args.learner not in ("mat_learner", "commformer_learner"):
                _require(type(args.test_greedy) is bool, "test_greedy must be a boolean")

    if args.agent in ("rnn", "rnn_ns", "rnn_cds", "rnn_emc"):
        validate_hidden_dim(args.hidden_dim)
    if args.agent in ("rnn", "rnn_ns"):
        validate_rnn_mode(args.use_rnn)
    if args.learner == "happo_learner":
        validate_happo_networks(args)
    if args.learner in ("mat_learner", "commformer_learner"):
        validate_transformer_dimensions(args, split_heads=True)
    if args.learner in PPO_LEARNERS:
        validate_ppo_epochs(args.ppo_epochs)
        validate_ppo_value_loss(args)
    if args.learner == "ppo_learner":
        validate_ppo_advantages(args)

    # Only these controllers provide behavior log probabilities and values.
    expected_fields = set()
    if args.learner in PPO_LEARNERS and args.learner != "ppo_learner":
        validate_ppo_minibatches(args)
        validate_value_normalization(args)
        _require_unit_interval("gae_lambda", args.gae_lambda)
        _require(args.runner == "parallel", f"{args.learner} requires runner='parallel'")
        _require(not args.obs_last_action, f"{args.learner} requires obs_last_action=False")
        expected_fields.update(("log_probs", "values"))
    if args.learner == "happo_learner":
        _require(
            (args.mac, args.agent, args.critic_type) == (
                "happo_mac",
                "rnn_happo",
                "happo_critic",
            ),
            "HAPPO requires happo_mac, rnn_happo, and happo_critic",
        )
        if args.use_rnn:
            expected_fields.update(("hidden_states", "hidden_states_critic"))
    elif args.learner == "mat_learner":
        _require(
            (args.mac, args.agent, args.critic_type) == (
                "mat_mac",
                "mlp_mat",
                "mat_critic",
            ),
            "MAT requires mat_mac, mlp_mat, and mat_critic",
        )
        validate_rnn_mode(args.use_rnn, required=False)
    elif args.learner == "commformer_learner":
        _require(
            (args.mac, args.agent, args.critic_type) == (
                "commformer_mac",
                "commformer_agent",
                "commformer_critic",
            ),
            "CommFormer requires commformer_mac, commformer_agent, and commformer_critic",
        )
        _require(not args.obs_agent_id, "CommFormer requires obs_agent_id=False")
        validate_rnn_mode(args.use_rnn, required=False)
        validate_commformer_objectives(args)
        validate_commformer_graph(args)
        validate_commformer_ppo_graph_mode(args.ppo_graph_mode)
    elif args.learner == "magic_learner":
        validate_magic_config(args)
    _require(
        set(args.extra_in_buffer) == expected_fields,
        f"{args.learner} requires extra_in_buffer={sorted(expected_fields)}",
    )

    if args.learner == "maddpg_learner":
        validate_maddpg_logit_penalty(args.actor_logit_l2_coef)
        validate_maddpg_teammate_actions(args.actor_teammate_actions)
        validate_maddpg_target_action_mode(args.target_action_mode)
        _require(args.mac == "maddpg_mac", "MADDPG requires maddpg_mac")
        _require(args.runner == "episode", "MADDPG currently requires runner='episode'")
        _require(
            args.name in ("maddpg", "maddpg_ns"),
            "MADDPG requires its algorithm name for critic dispatch",
        )
        expected_critic = "maddpg_critic_ns" if args.name == "maddpg_ns" else "maddpg_critic"
        _require(
            args.critic_type == expected_critic,
            f"{args.name} requires critic_type='{expected_critic}'",
        )
        if args.name == "maddpg_ns":
            _require(not args.obs_agent_id, "MADDPG-NS requires obs_agent_id=False")

    # The corresponding explorer produces data consumed by these learners.
    _require(
        args.has_explorer == (args.explorer is not None),
        "has_explorer must agree with whether explorer is configured",
    )
    if args.name in ("eoi", "maven", "ices"):
        _require(
            args.has_explorer and args.explorer == args.name,
            f"{args.name} requires has_explorer=True and explorer='{args.name}'",
        )

    if args.name == "eoi":
        validate_eoi_config(args)

    # Resolve the learner before checking critic inputs. EOI's QMIX mode
    # leaves the MAA2C critic settings in the preset but builds no value head.
    if args.learner in _SELECTABLE_CRITICS:
        validate_critic_type(args.learner, args.critic_type)
    if uses_critic:
        validate_critic_observations(args)

    if args.learner == "coma_learner":
        validate_coma_exploration(args)
        validate_coma_returns(args)

    if args.name == "cds":
        _require(
            (args.mac, args.agent) == ("cds_mac", "rnn_cds"),
            "CDS requires cds_mac and rnn_cds",
        )
        validate_rnn_mode(args.use_rnn, required=True)
        _require(
            not args.obs_agent_id and args.obs_last_action,
            "CDS requires obs_agent_id=False and obs_last_action=True",
        )
    if args.learner == "emc_learner":
        _require(
            args.name == "emc",
            "EMC requires name='emc' to construct its episodic memory",
        )
        _require(
            (args.mac, args.agent) == ("emc_mac", "rnn_emc"),
            "EMC requires emc_mac and rnn_emc",
        )
        validate_rnn_mode(args.use_rnn, required=True)
        _require(
            not args.use_individual_q_outputs,
            "EMC requires use_individual_q_outputs=False",
        )

    if args.learner in ("qplex_learner", "emc_learner"):
        _require(
            args.mixer in (None, "qplex", "qplex_qatten"),
            f"{args.learner} mixer must be null, qplex, or qplex_qatten",
        )
        if args.mixer == "qplex_qatten":
            _require(
                not args.mask_inactive_agents_in_attention,
                (
                    "The current learners require mask_inactive_agents_in_attention=False; "
                    "their value branch does not receive actions"
                ),
            )
        if args.mixer is not None:
            validate_qplex_config(args, qatten=args.mixer == "qplex_qatten")
    elif args.learner == "q_learner":
        _require(
            args.mixer in (None, "vdn", "qmix"),
            "q_learner mixer must be null, vdn, or qmix",
        )
    elif args.learner == "qtran_learner":
        validate_qtran_config(args)
    elif args.learner == "maser_learner":
        _require(args.mixer in ("vdn", "qmix"), "MASER mixer must be vdn or qmix")
        validate_maser_subgoals(args)
        validate_maser_losses(args)
        validate_maser_reward_allocation(args.maser_reward_allocation)
    elif args.learner == "maven_learner":
        _require(args.mixer == "maven", "MAVEN requires mixer='maven'")
        validate_maven_bandit(args)
        validate_maven_networks(args)
        _require(
            type(args.evaluate_uniform_skills) is bool,
            "MAVEN evaluate_uniform_skills must be a boolean",
        )
    elif args.learner == "ices_learner":
        _require(args.mixer == "qmix", "ICES requires mixer='qmix'")
        validate_ices_kl_mode(args.intrinsic_kl_mode)
        validate_ices_intrinsic_schedule(args)
        validate_ices_world_dimensions(args)
        validate_ices_world_schedule(args)

    # EOI also declares mixer="qmix" when its default MAA2C learner is active.
    if args.learner in ("q_learner", "maser_learner", "ices_learner") and args.mixer == "qmix":
        validate_qmix_config(args)
