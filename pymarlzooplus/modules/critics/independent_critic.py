"""Registered per-agent networks with compatibility for legacy list checkpoints."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Mapping, Sequence, Union

from torch import nn

if TYPE_CHECKING:
    from torch.nn.modules.module import _IncompatibleKeys


class IndependentCritic(nn.Module):
    """Keep independent agent critics registered while accepting legacy checkpoints.

    Subclasses retain their existing constructors and forward methods and assign
    their per-agent networks to ``critics``. ModuleList registration makes normal
    PyTorch device/mode traversal and state export reach every agent network.

    Attributes:
        critics (nn.ModuleList): Independent critic modules in agent-index order.
            Subclasses create this list after initializing ``nn.Module``.
    """

    critics: nn.ModuleList

    def load_state_dict(
        self,
        state_dict: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
        strict: bool = True,
        **kwargs: Any,
    ) -> _IncompatibleKeys:
        """Restore current module mappings or legacy lists of per-agent states.

        Args:
            state_dict: Standard PyTorch state mapping, or the legacy list/tuple
                containing one mapping per agent in the same order as ``critics``.
            strict (bool): Require all expected keys and reject unexpected keys.
            **kwargs (Any): Additional loading options forwarded unchanged to the
                installed PyTorch implementation, such as supported ``assign`` flags.

        Returns:
            _IncompatibleKeys: PyTorch's missing/unexpected-key result. The supplied
            mapping/list is not modified; this instance's module state is restored.

        Raises:
            RuntimeError: Legacy agent count differs, tensor shapes mismatch, or
                strict loading rejects missing/unexpected keys.
        """
        if isinstance(state_dict, (list, tuple)):
            if len(state_dict) != len(self.critics):
                raise RuntimeError("Checkpoint agent count does not match the critic")
            # Rename only legacy keys; let PyTorch enforce the same strictness and
            # shape checks as a newly exported ModuleList checkpoint.
            state_dict = OrderedDict(
                ("critics.{}.{}".format(index, name), value)
                for index, state in enumerate(state_dict)
                for name, value in state.items()
            )
        return super().load_state_dict(state_dict, strict=strict, **kwargs)
