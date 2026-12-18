from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Sequence, Tuple

import torch
import torch.nn.functional as F

from pymarlzooplus.modules.agents.rnn_agent import rnnAgent
from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageEncoder,
    encode_state_conditioned_images,
)


class icesRnnAgent(rnnAgent):
    """ICES intrinsic policy with separate local-observation and global-state CNNs.

    The intrinsic policy is centralized during exploration, just as in the vector
    implementation. The extrinsic execution policy remains the ordinary local RNN.

    Args:
        input_shape (Tuple[Any, ...]): Local image dimensions and appended vector width.
        args (SimpleNamespace): ICES settings and global-state dimensions.
    """

    def __init__(self, input_shape: Tuple[Any, ...], args: SimpleNamespace) -> None:
        """Build the ordinary RNN head and its two trainable image encoders.

        Args:
            input_shape (Tuple[Any, ...]): ``((C, H, W), auxiliary_width)``.
            args (SimpleNamespace): Policy widths, image feature width, and devices.

        Returns:
            None: Initializes the policy and encoders.
        """
        width = args.cnn_features_dim * (1 + args.state_shape[0]) + input_shape[1]
        super().__init__(width, args)
        self.is_image = True
        self.cnn = TrainableImageEncoder(input_shape, args)
        self.state_cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)

    def forward(
        self, inputs: Sequence[Any], hidden_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return intrinsic policy logits and recurrent features for each agent.

        Args:
            inputs (Sequence[Any]): Local images, global image state, and optional
                action/identity features, retaining batch and agent dimensions.
            hidden_state (torch.Tensor): Previous state with ``B * N * hidden_dim`` values.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Logits ``(B * N, n_actions)`` and
                recurrent states ``(B * N, hidden_dim)``.
        """
        features = encode_state_conditioned_images(self.cnn, self.state_cnn, inputs)
        features = features.reshape(-1, features.shape[-1])
        x = F.relu(self.fc1(features))
        if self.use_rnn:
            h = self.rnn(x, hidden_state.reshape(-1, self.args.hidden_dim))
        else:
            h = F.relu(self.rnn(x))
        return self.fc2(h), h
