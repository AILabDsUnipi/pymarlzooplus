from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Union

if TYPE_CHECKING:
    from torch import Tensor, device
    from torch.nn import Module


def to_cuda(module: Module, device: Optional[Union[str, device]] = None) -> Module:
    """Assume module in cpu

    Args:
        module (Module): Neural-network module participating in the operation; target
            modules provide detached learning targets where used.
        device (Optional[Union[str, device]]): Device on which tensors or model parameters
            are stored, for example cpu or cuda:0. Defaults to ``None``.

    Returns:
        Module: Assume module in cpu
    """
    if device is None:
        return module.cuda()
    elif device == "cpu":
        return module
    else:
        return module.to(device)


def init(
    module: Module,
    weight_init: Callable[..., Tensor],
    bias_init: Callable[..., Tensor],
    gain: float = 1,
) -> Module:
    """Apply weight and bias initialization functions with the supplied gain and return the module.

    Args:
        module (Module): Layer whose weight and bias tensors are initialized in place.
        weight_init (Callable[..., Tensor]): In-place initializer applied to the layer's
            weight or bias tensor.
        bias_init (Callable[..., Tensor]): In-place initializer applied to the layer's
            weight or bias tensor.
        gain (float): Multiplicative gain supplied to the weight initialization rule.
            Defaults to ``1``.

    Returns:
        Module: The same module instance, with its weight and bias tensors initialized in
            place.
    """
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module
