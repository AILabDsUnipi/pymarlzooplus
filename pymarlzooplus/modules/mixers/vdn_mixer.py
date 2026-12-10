from __future__ import annotations

from typing import TYPE_CHECKING, Union

import torch as th
import torch.nn as nn

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class vdnMixer(nn.Module):
    """Value-decomposition mixer summing the selected action values across agents."""

    def __init__(self) -> None:
        """Initialize the configured dimensions, networks, and component state.

        Value-decomposition mixer summing the selected action values across agents.

        Returns:
            None: Initializes the instance in place.
        """
        super(vdnMixer, self).__init__()

    def forward(self, agent_qs: Tensor, batch: Union[Tensor, EpisodeBatch]) -> Tensor:
        r"""Sum over the agent axis and retain a singleton joint-value dimension.

        The batch argument is accepted for mixer-interface compatibility and is not used.

        .. math::

            Q_{\mathrm{tot}}=\sum_a Q_a

        The agent axis is dimension two. keepdim=True preserves a singleton joint-value axis for
        the learner target and mask.

        Args:
            agent_qs (Tensor): Selected per-agent action values, usually shaped (batch, time,
                agents), before joint-value mixing.
            batch (Union[Tensor, EpisodeBatch]): State tensor or episode batch supplied through
                the common mixer interface; VDN does not use this argument. Accepted for
                interface compatibility; this implementation does not read it directly.

        Returns:
            Tensor: Mixed joint value of shape (batch, time, 1), or a flattened per-transition
                vector for the internal branch helpers. Weight heads retain a final agent axis.
        """
        # Add the N utilities without learned weights: (B, T, N) -> (B, T, 1).
        # Keeping the last axis matches shared rewards and terminal masks.
        return th.sum(agent_qs, dim=2, keepdim=True)
