from __future__ import annotations

from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import torch as th
from torch import Tensor, nn


class _CudaMovable(Protocol):
    """Default-CUDA transfer supported by tensors, modules, and learner/controller wrappers."""

    def cuda(self) -> Any:
        """Move to the default CUDA device, optionally returning the moved object."""
        ...


class _DeviceMovable(Protocol):
    """Explicit device transfer supported by tensors, modules, and episode batches."""

    def to(self, device: Union[str, th.device]) -> Any:
        """Move to the requested device, optionally returning the moved object."""
        ...


_Movable = TypeVar("_Movable", bound=Union[_CudaMovable, _DeviceMovable])
_Module = TypeVar("_Module", bound=nn.Module)


def promote_fp16(values: Tensor) -> Tensor:
    """Widen half-precision inputs before numerically sensitive operations.

    Args:
        values: Floating scores on the device used by the calling network.

    Returns:
        A differentiable FP32 cast for FP16 inputs, or the original tensor for
        every other dtype. The caller controls where the higher precision starts,
        for example before softmax so the backward pass also uses FP32 probabilities.
    """
    return values.float() if values.dtype == th.float16 else values


def validate_torch_num_threads(num_threads: int, parameter_name: str) -> int:
    """Validate a process-local PyTorch CPU thread count without changing runtime state.

    Args:
        num_threads: Positive integer supplied by the resolved experiment configuration.
            Booleans, strings, fractional values, and automatic/sentinel values are rejected.
        parameter_name: Configuration key included in an actionable validation error.

    Returns:
        int: The validated count, suitable for ``torch.set_num_threads`` in the process
            that owns the CPU computation. Validation does not allocate any worker threads.

    Raises:
        ValueError: The configured count is not a positive Python integer.
    """
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise ValueError(f"{parameter_name} must be a positive integer; got {num_threads!r}")
    return num_threads


def to_cuda(module: _Movable, device: Optional[Union[str, th.device]] = None) -> _Movable:
    """Move a tensor, module, or controller to CUDA or an explicitly selected device.

    Args:
        module (_Movable): Object implementing the selected transfer method:
            ``cuda()`` for the default destination, or ``to(device)`` for an
            explicit destination. Only that method is required; learner wrappers
            and episode batches need not expose the complete tensor interface.
        device (Optional[Union[str, th.device]]): Destination device. ``None`` uses
            ``cuda()``; an explicit CPU device moves the object back to CPU.

    Returns:
        _Movable: Moved object. Controllers whose transfer method returns ``None``
            are returned unchanged after their contained modules have been moved.
    """
    moved = (
        cast(_CudaMovable, module).cuda()
        if device is None
        else cast(_DeviceMovable, module).to(device)
    )
    return module if moved is None else moved


@contextmanager
def preserve_optimizer_bindings(
    modules: Iterable[Optional[nn.Module]],
    optimizers: Iterable[th.optim.Optimizer],
    parameter_lists: Iterable[List[nn.Parameter]] = (),
) -> Iterator[None]:
    """Keep live parameter identities across a learner's in-place CUDA transfer.

    PyTorch may replace parameters during conversion. The controller API also
    permits a transfer after construction or checkpoint loading. Preserve group
    order, optimizer moments and the lists used for gradient clipping in all cases.

    Args:
        modules: Online modules being moved. None denotes a disabled mixer.
        optimizers: Optimizers owning parameters of those modules.
        parameter_lists: Cached references used for clipping or manual updates.

    Yields:
        None: The caller moves the modules once, without changing their topology.

    Raises:
        RuntimeError: Conversion changed the number of registered parameters.
    """
    sources = [module for module in modules if module is not None]
    before = [param for module in sources for param in module.parameters()]
    yield
    after = [param for module in sources for param in module.parameters()]
    if len(before) != len(after):
        raise RuntimeError("Device transfer changed the model parameter count")
    replacements = {old: new for old, new in zip(before, after) if old is not new}
    for params in parameter_lists:
        params[:] = [replacements.get(param, param) for param in params]
    for optimizer in optimizers:
        # The public loader maps momentum tensors to the live parameter devices
        # and handles optimizer-specific placement of scalar step counters.
        state = optimizer.state_dict() if optimizer.state else None
        for group in optimizer.param_groups:
            group["params"] = [replacements.get(param, param) for param in group["params"]]
        if state is not None:
            optimizer.load_state_dict(state)


@th.no_grad()
def init(
    module: _Module,
    weight_init: Callable[..., Tensor],
    bias_init: Callable[..., Tensor] = nn.init.zeros_,
    gain: float = 1,
) -> _Module:
    """Initialize a layer's weights and optional bias without creating a gradient graph.

    Args:
        module (_Module): Layer exposing ``weight`` and ``bias`` attributes.
        weight_init (Callable[..., Tensor]): In-place weight initializer accepting ``gain``.
        bias_init (Callable[..., Tensor]): In-place bias initializer; defaults to zeros.
            It is not called for layers constructed with ``bias=False``.
        gain (float): Gain passed to the weight initializer. Defaults to ``1``.

    Returns:
        _Module: The same layer, preserving its parameter objects, device, and dtype.
    """
    weight_init(module.weight, gain=gain)
    if module.bias is not None:
        bias_init(module.bias)
    return module


def init_orthogonal(module: _Module, gain: float = 0.01, activate: bool = False) -> _Module:
    """Initialize orthogonal weights and zero bias using the MAT/CommFormer convention.

    Args:
        module (_Module): Layer exposing ``weight`` and an optional ``bias`` tensor.
        gain (float): Output-layer gain. Defaults to ``0.01``.
        activate (bool): Use the ReLU gain instead of ``gain`` for hidden layers.
            This preserves the existing convention, including layers followed by GELU.

    Returns:
        _Module: The initialized layer.
    """
    if activate:
        gain = nn.init.calculate_gain("relu")
    return init(module, nn.init.orthogonal_, gain=gain)


def init_gru(gru: nn.GRU, weight_init: Callable[..., Tensor]) -> None:
    """Initialize recurrent weights and biases with HAPPO's RNNLayer convention.

    PKU-MARL/TRPO-PPO-in-MARL applies one initializer to each complete
    three-gate matrix. Initializing each gate separately changes the scale
    of both Xavier and orthogonal weights. Both bias vectors start at zero.

    Args:
        gru: Newly constructed GRU whose existing parameters are initialized
            in place on their original device before optimizer construction.
        weight_init: In-place PyTorch initializer with default unit gain,
            selected independently for the policy and value networks.

    Returns:
        None. Initialization preserves parameter identities and gradient flags.
    """
    for name, parameter in gru.named_parameters():
        if name.startswith("weight_"):
            weight_init(parameter)
        elif name.startswith("bias_"):
            nn.init.zeros_(parameter)


@th.no_grad()
def soft_update(
    target_parameters: Iterable[Tensor], source_parameters: Iterable[Tensor], tau: float
) -> None:
    """Interpolate target parameters toward source parameters in place.

    Each target becomes ``(1 - tau) * target + tau * source``. Only the supplied
    parameters are updated; module buffers are deliberately not included. Iterable
    inputs also support controllers and non-shared networks with custom parameter lists.

    Args:
        target_parameters (Iterable[Tensor]): Target parameters in model order.
        source_parameters (Iterable[Tensor]): Source parameters in the same order.
        tau (float): Source weight in ``[0, 1]``.

    Returns:
        None: Updates target values while preserving parameter identities and gradients.

    Raises:
        ValueError: The weight is outside ``[0, 1]``, or parameter counts/shapes differ.
            These checks complete before any target is modified.
    """
    if not 0 <= tau <= 1:
        raise ValueError("tau must be between 0 and 1")
    targets, sources = list(target_parameters), list(source_parameters)
    if len(targets) != len(sources):
        raise ValueError("Source and target must have the same number of parameters")
    if any(target.shape != source.shape for target, source in zip(targets, sources)):
        raise ValueError("Source and target parameter shapes must match")
    for target, source in zip(targets, sources):
        target.copy_(target * (1.0 - tau) + source * tau)


def recurrent_boundaries(masks: Tensor) -> Tuple[int, ...]:
    """Locate the timesteps where a batched GRU needs to apply a reset mask.

    Args:
        masks: Time-major validity indicators of shape (time, sequences). PPO
            supplies CPU metadata so that forming Python slice bounds never
            waits for the corresponding GPU computations.

    Returns:
        Zero, each later time at which any sequence resets, then the exclusive
        end of the sequence. A reset on the first step is already covered by zero.
    """
    resets = (masks[1:] == 0).any(dim=1).tolist()
    return (0, *(step for step, reset in enumerate(resets, 1) if reset), masks.size(0))


def masked_gru(
    gru: nn.GRU,
    inputs: Tensor,
    hidden_states: Tensor,
    masks: Tensor,
    boundaries: Optional[Tuple[int, ...]] = None,
) -> Tuple[Tensor, Tensor]:
    """Unroll a single-layer GRU in the same segments for policy and value updates.

    Args:
        gru: Time-major GRU owned by the caller.
        inputs: Features of shape (time, sequences, features).
        hidden_states: Stored chunk-start states of shape (sequences, 1, hidden).
        masks: Matching (time, sequences) reset masks on the input device.
        boundaries: Slice endpoints computed from these masks, shared by actor
            and critic. Standalone calls may omit them and derive them here.

    Returns:
        Time-major outputs and final states in the original hidden-state layout.
        Multiplication by the device mask cuts recurrent gradients only for the
        sequences that reset, even when other sequences share the same segment.
    """
    if boundaries is None:
        boundaries = recurrent_boundaries(masks)
    hidden = hidden_states.transpose(0, 1)
    outputs = []
    for start, end in zip(boundaries, boundaries[1:]):
        initial = (hidden * masks[start].view(1, -1, 1)).contiguous()
        output, hidden = gru(inputs[start:end], initial)
        outputs.append(output)
    return th.cat(outputs, dim=0), hidden.transpose(0, 1)


def get_grad_norm(parameters: Iterable[Tensor]) -> Tensor:
    """Compute the total L2 gradient norm without modifying gradients.

    Args:
        parameters: Parameters on one or more devices. Ignore missing gradients.

    Returns:
        Detached scalar on the first contributing gradient's device. Without gradients
        return zero on the first parameter's device, or a CPU zero for an empty iterable.
    """
    parameters = list(parameters)
    by_device: Dict[th.device, List[Tensor]] = {}
    for parameter in parameters:
        if parameter.grad is not None:
            grad = parameter.grad.detach()
            by_device.setdefault(grad.device, []).append(grad.norm())
    if not by_device:
        return parameters[0].new_zeros(()) if parameters else th.tensor(0.0)

    # A CUDA CNN can feed a CPU learner. Transfer just one vector of scalar norms
    # per additional device, leaving all gradients with their original parameters.
    destination = next(iter(by_device))
    groups = [th.stack(norms).to(destination) for norms in by_device.values()]
    return groups[0].norm() if len(groups) == 1 else th.cat(groups).norm()


def clip_grad_norm(
    parameters: Iterable[Tensor],
    max_norm: float,
    *,
    enabled: bool,
    collect_stats: bool = True,
) -> Optional[Tensor]:
    """Optionally clip one optimizer group's gradients and report their original L2 norm.

    Call once after accumulating the complete loss and before stepping the
    optimizer. Each group has its own norm, so a large critic gradient cannot
    rescale a separately optimized actor. Logging never controls the update.

    Args:
        parameters: Live parameters, possibly a single-use iterator. Missing
            gradients are ignored. Gradients stay on their original devices.
        max_norm: Validated positive limit. Ignored when clipping is disabled.
        enabled: Allow PyTorch to rescale the gradients in place.
        collect_stats: Return the pre-clipping norm for this update.

    Returns:
        Detached scalar norm on the first contributing gradient's device when
        requested, otherwise None. An unclipped, unlogged step skips the reduction.
    """
    if enabled:
        # Reuse the norm PyTorch computes even when it leaves the group unchanged.
        norm = nn.utils.clip_grad_norm_(parameters, max_norm)
        return norm if collect_stats else None
    # Measuring directly avoids a write to .grad and preserves nonfinite values
    # for diagnostics without multiplying them by a clipping coefficient.
    return get_grad_norm(parameters) if collect_stats else None


def huber_loss(error: Tensor, delta: float) -> Tensor:
    """Return the elementwise Huber loss, leaving masking and reduction to the caller.

    Args:
        error (Tensor): Signed prediction errors.
        delta (float): Positive threshold separating quadratic and linear penalties.

    Returns:
        Tensor: Half the squared error inside the threshold and
            ``delta * (abs(error) - delta / 2)`` outside it, with the input shape.
    """
    if not delta > 0:
        raise ValueError("delta must be positive")
    absolute_error = error.abs()
    return th.where(
        absolute_error <= delta, error.square() / 2, delta * (absolute_error - delta / 2)
    )


def gumbel_softmax_topk(
    logits: Tensor, topk: int = 1, tau: float = 1, hard: bool = False, dim: int = -1
) -> Tensor:
    """Sample a differentiable categorical distribution or a straight-through top-k mask.

    Args:
        logits (Tensor): Unnormalized log probabilities.
        topk (int): Selected entries along ``dim`` when ``hard=True``. Defaults to ``1``.
        tau (float): Positive softmax temperature. Defaults to ``1``.
        hard (bool): Return a binary top-k mask with soft-sample gradients.
        dim (int): Categorical dimension. Defaults to the last axis.

    Returns:
        Tensor: A soft sample summing to one, or a hard mask summing to ``topk``
            along ``dim``, with the same shape, dtype, and device as ``logits``.
    """
    if not tau > 0:
        raise ValueError("tau must be positive")
    gumbels = -th.empty_like(logits).exponential_().log()
    y_soft = ((logits + gumbels) / tau).softmax(dim)
    if not hard:
        return y_soft
    index = y_soft.topk(k=topk, dim=dim)[1]
    y_hard = th.zeros_like(logits).scatter_(dim, index, 1.0)
    return y_hard - y_soft.detach() + y_soft
