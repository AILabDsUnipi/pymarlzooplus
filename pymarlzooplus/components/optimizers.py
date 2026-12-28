from __future__ import annotations

import math
from ctypes import c_float
from dataclasses import dataclass
from numbers import Real
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Iterable, NamedTuple, Optional

if TYPE_CHECKING:
    from torch import Tensor
    from torch.optim import Optimizer


@dataclass(frozen=True)
class OptimizerSettings:
    """Hyperparameters for one parameter group, independent of its training schedule.

    Args:
        lr: Finite nonnegative learning rate. Zero freezes the parameter updates.
        eps: Denominator stabilizer that must remain finite and positive in FP32.
            A policy and a separately trained auxiliary model can use different values.
        weight_decay: Finite nonnegative L2 penalty. Zero disables the penalty.
        alpha: RMSprop squared-gradient decay in [0, 1). Adam ignores this value.
    """

    lr: float
    eps: float = 1e-8
    weight_decay: float = 0.0
    alpha: float = 0.99


def _adam(params: Iterable[Tensor], settings: OptimizerSettings) -> Optimizer:
    """Construct Adam with PyTorch's original beta pair.

    Args:
        params: Parameters owned by this optimizer.
        settings: Fixed learning rate, epsilon and weight decay.

    Returns:
        An independent Adam instance with no accumulated moments.
    """
    from torch.optim import Adam

    return Adam(
        params,
        lr=float(settings.lr),
        eps=float(settings.eps),
        weight_decay=float(settings.weight_decay),
    )


def _rmsprop(params: Iterable[Tensor], settings: OptimizerSettings) -> Optimizer:
    """Construct uncentered RMSprop without momentum, as in PyMARL.

    Args:
        params: Parameters owned by this optimizer.
        settings: Fixed learning rate, epsilon, weight decay and RMSprop alpha.

    Returns:
        An independent RMSprop instance with an empty squared-gradient history.

    Raises:
        ValueError: The decay is invalid for RMSprop.
    """
    # Direct callers and auxiliary models can bypass the experiment validator.
    # Check this group's own decay before PyTorch consumes the parameter iterator.
    validate_rmsprop_alpha(settings.alpha)
    from torch.optim import RMSprop

    return RMSprop(
        params,
        lr=float(settings.lr),
        eps=float(settings.eps),
        weight_decay=float(settings.weight_decay),
        alpha=settings.alpha,
    )


class OptimizerSpec(NamedTuple):
    """Register a constructor alongside its identifying PyTorch parameter-group option.

    Attributes:
        build: Factory accepting the live parameters and settings for one optimizer.
        group_key: Option present even before the first step, including in checkpoints
            written before optimizer selection was configurable.
    """

    build: Callable[[Iterable[Tensor], OptimizerSettings], Optimizer]
    group_key: str


# Keep torch imports inside the factories so grid validation stays lightweight.
REGISTRY = {
    "adam": OptimizerSpec(_adam, "betas"),
    "rmsprop": OptimizerSpec(_rmsprop, "alpha"),
}


def optimizer_spec(name: str, field: str = "optimizer") -> OptimizerSpec:
    """Resolve the same selector during grid validation and learner construction.

    Args:
        name: Optimizer key from the merged experiment settings.
        field: Configuration option to identify in the error message.

    Returns:
        The registered factory and its checkpoint signature, without importing torch.

    Raises:
        ValueError: The selector is missing a valid registry key.
    """
    if not isinstance(name, str) or name not in REGISTRY:
        raise ValueError(f"Unknown {field} {name!r}. Choose from {', '.join(REGISTRY)}.")
    return REGISTRY[name]


def _is_positive_fp32(value: object) -> bool:
    """Test a raw scalar at the precision of the gradients and optimizer state.

    Args:
        value: Unconverted setting. Strings and booleans are not numeric overrides.

    Returns:
        True for real numbers that remain finite and strictly positive in FP32.
        The check leaves the configured value unchanged.
    """
    # Use a C float so the grid launcher needs neither torch nor NumPy.
    try:
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and 0 < c_float(float(value)).value < math.inf
        )
    except OverflowError:
        # A YAML integer can exceed even the range of a Python float.
        return False


def is_valid_optimizer_rate(value: object) -> bool:
    """Check a component's learning rate or weight decay before type conversion.

    Args:
        value: Raw setting from a preset, command line or direct optimizer call.

    Returns:
        True for an explicit numeric zero or a finite positive FP32 value. A
        nonzero rate that underflows would silently freeze a group or erase its
        L2 penalty. An infinite rate can produce NaNs even on a zero gradient.
    """
    if isinstance(value, Real) and not isinstance(value, bool) and value == 0:
        return True
    return _is_positive_fp32(value)


def validate_optimizer_epsilon(value: object, field: str = "optim_eps") -> None:
    """Check that the denominator stabilizer survives conversion to FP32.

    Args:
        value: Raw configuration value before any conversion of booleans or strings.
        field: Name of the setting to report, including ICES's learner_optim_eps.

    Returns:
        None. The FP32 conversion is only a check. Optimizers keep the configured
        precision in their parameter groups and checkpoints.

    Raises:
        ValueError: The value is not a real number or is nonpositive or nonfinite
            when represented in FP32.
    """
    # An unavailable action can have both zero gradient and zero second moment.
    # Adam and RMSprop then compute 0/0 if epsilon rounds to zero, even when the
    # loss and gradient norm are finite. A Python float such as 1e-50 passes a
    # simple positivity check.
    if not _is_positive_fp32(value):
        raise ValueError(f"{field} must be a finite positive number in FP32")


def validate_rmsprop_alpha(value: object) -> None:
    """Check that the RMSprop average gives positive weight to the current gradient.

    Args:
        value: Raw decay coefficient, before any conversion of booleans or strings.

    Returns:
        None. Zero is valid and uses only the current squared gradient.

    Raises:
        ValueError: The coefficient is a boolean or is not a finite real in [0, 1).
    """
    # RMSprop updates v = alpha * v + (1 - alpha) * grad**2. At alpha=1 a
    # fresh average stays zero, so the step divides by epsilon alone. Above
    # one the first nonzero gradient makes v negative and sqrt(v) yields NaN,
    # even when the loss and gradient norm logged for this step are finite.
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value < 1:
        raise ValueError("optim_alpha must be a finite number in [0, 1) for RMSprop")


def build_optimizer(
    name: str,
    params: Iterable[Tensor],
    settings: OptimizerSettings,
) -> Optimizer:
    """Bind one independently trained group to a registered optimizer.

    Args:
        name: Registry key selected by the preset or a command-line override.
        params: Live parameters, consumed once without copying or moving tensors.
        settings: Hyperparameters for this group, including any role-specific rate.

    Returns:
        A new optimizer. Its caller owns gradient clipping, stepping and checkpointing.

    Raises:
        ValueError: The optimizer is unknown or its numerical settings are invalid.
    """
    spec = optimizer_spec(name)
    # Auxiliary models and direct callers can bypass experiment validation.
    for field, value in (("lr", settings.lr), ("weight_decay", settings.weight_decay)):
        if not is_valid_optimizer_rate(value):
            raise ValueError(f"{field} must be zero or a finite positive number in FP32")
    validate_optimizer_epsilon(settings.eps)
    return spec.build(params, settings)


def validate_gradient_clipping(args: SimpleNamespace) -> None:
    """Validate the clipping rule for startup, grid search and direct construction.

    Args:
        args: Merged settings with a global switch and a maximum gradient L2
            norm. ICES also has an elementwise bound for its Pyro optimizers.

    Returns:
        None. Disabled clipping leaves all thresholds unused and unchanged.

    Raises:
        ValueError: The switch is not a boolean or an active limit is not a
            finite, strictly positive number in FP32.
    """
    if type(args.use_grad_norm_clip) is not bool:
        raise ValueError("use_grad_norm_clip must be a boolean")
    if not args.use_grad_norm_clip:
        return

    # PyTorch caps the gradient multiplier at one but has no lower bound.
    # A negative limit reverses gradients and zero erases them. Logged norms
    # are measured before clipping, so they cannot reveal either mistake.
    limits = {"grad_norm_clip": args.grad_norm_clip}
    if args.learner == "ices_learner":
        limits["world_grad_clip"] = args.world_grad_clip
    for field, limit in limits.items():
        # A tiny Python float can become a zero multiplier on FP32 gradients.
        # At the other extreme Pyro's elementwise clamp can overflow at the
        # first step, even when every gradient already lies inside the limit.
        if not _is_positive_fp32(limit):
            raise ValueError(f"{field} must be a finite positive number in FP32")


def learner_optimizer(
    args: SimpleNamespace,
    params: Iterable[Tensor],
    *,
    lr: Optional[float] = None,
    eps: Optional[float] = None,
) -> Optimizer:
    """Apply the learner settings while keeping distinct parameter groups independent.

    Args:
        args: Merged algorithm settings. A selector change preserves the preset's
            explicit epsilon and learning rate for controlled comparisons.
        params: Live parameters for a policy, critic, or joint model.
        lr: Optional role-specific rate. Zero intentionally freezes updates.
        eps: Optional role-specific epsilon. ICES reserves optim_eps for its baselines.

    Returns:
        A new optimizer for this group, even when the actor and critic share a rate.

    Raises:
        ValueError: The optimizer, its settings or the active clipping rule is invalid.
    """
    # Direct learner construction can bypass the training and grid launchers.
    validate_gradient_clipping(args)
    # Validate raw values before converting to the Python floats stored in the
    # parameter groups. Otherwise a boolean override silently becomes 0 or 1.
    settings = OptimizerSettings(
        lr=args.lr if lr is None else lr,
        eps=args.optim_eps if eps is None else eps,
        weight_decay=args.weight_decay,
        alpha=args.optim_alpha,
    )
    return build_optimizer(args.optimizer, params, settings)
