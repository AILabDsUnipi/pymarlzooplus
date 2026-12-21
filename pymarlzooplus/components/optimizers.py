from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Iterable, NamedTuple, Optional

if TYPE_CHECKING:
    from torch import Tensor
    from torch.optim import Optimizer


@dataclass(frozen=True)
class OptimizerSettings:
    """Hyperparameters for one parameter group, independent of its training schedule.

    Args:
        lr: Learning rate for the component that owns the parameters.
        eps: Denominator stabilizer. The same optimizer can use different values
            for a policy and a separately trained auxiliary model.
        weight_decay: L2 penalty applied by the optimizer.
        alpha: Decay of the squared-gradient average for RMSprop only.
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

    return Adam(params, lr=settings.lr, eps=settings.eps, weight_decay=settings.weight_decay)


def _rmsprop(params: Iterable[Tensor], settings: OptimizerSettings) -> Optimizer:
    """Construct uncentered RMSprop without momentum, as in PyMARL.

    Args:
        params: Parameters owned by this optimizer.
        settings: Fixed learning rate, epsilon, weight decay and RMSprop alpha.

    Returns:
        An independent RMSprop instance with an empty squared-gradient history.
    """
    from torch.optim import RMSprop

    return RMSprop(
        params,
        lr=settings.lr,
        eps=settings.eps,
        weight_decay=settings.weight_decay,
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
    return optimizer_spec(name).build(params, settings)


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
        ValueError: The selected optimizer or its settings are invalid.
    """
    settings = OptimizerSettings(
        lr=float(args.lr if lr is None else lr),
        eps=float(args.optim_eps if eps is None else eps),
        weight_decay=float(args.weight_decay),
        alpha=args.optim_alpha,
    )
    return build_optimizer(args.optimizer, params, settings)
