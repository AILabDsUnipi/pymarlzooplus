from __future__ import annotations

from torch import nn


class IndependentCritic(nn.Module):
    """Register independent agent critics as one PyTorch module.

    Subclasses retain their existing constructors and forward methods and assign
    their per-agent networks to ``critics``. ModuleList registration makes normal
    PyTorch device/mode traversal and state export reach every agent network.

    Attributes:
        critics (nn.ModuleList): Independent critic modules in agent-index order.
            Subclasses create this list after initializing ``nn.Module``.
    """

    critics: nn.ModuleList
