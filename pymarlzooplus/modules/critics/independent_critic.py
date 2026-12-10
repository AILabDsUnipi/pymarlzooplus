"""Registered per-agent networks with compatibility for legacy list checkpoints."""

from collections import OrderedDict

from torch import nn


class IndependentCritic(nn.Module):
    """Let ModuleList handle traversal, devices, modes, parameters, and state export."""

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Accept current PyTorch mappings and the older list of per-agent mappings."""
        if isinstance(state_dict, (list, tuple)):
            if len(state_dict) != len(self.critics):
                raise RuntimeError("Checkpoint agent count does not match the critic")
            state_dict = OrderedDict(
                ("critics.{}.{}".format(index, name), value)
                for index, state in enumerate(state_dict)
                for name, value in state.items()
            )
        return super().load_state_dict(state_dict, strict=strict, **kwargs)
