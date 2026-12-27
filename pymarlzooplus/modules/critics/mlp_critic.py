from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames, TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor


class mlpCritic(nn.Module):
    """Reusable MLP value head supporting vectors or separately encoded image and auxiliary inputs.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        output_dim (int): Width of the output feature dimension.
    """

    def __init__(
        self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace, output_dim: int
    ) -> None:
        """Construct the layers and configuration for this network.

        Reusable MLP value head supporting vectors or separately encoded image and auxiliary
        inputs.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            output_dim (int): Width of the output feature dimension.

        Returns:
            None: Initializes the instance in place.
        """
        super(mlpCritic, self).__init__()

        self.n_agents = args.n_agents
        self.obs_individual_obs = args.obs_individual_obs
        self.input_shape = input_shape
        self.critic_type = args.critic_type
        hidden_dim = args.hidden_dim

        # Use CNN to encode image observations
        self.is_image = False
        if isinstance(self.input_shape, tuple):  # image input
            self.cnn = TrainableImageEncoder((self.input_shape[0][1:],), args)
            self.n_agents_for_state = self.input_shape[0][0]
            # state
            if self.critic_type == "ac_critic_ns":  # Individual observation
                mlp_input_shape = self.cnn.features_dim
            else:  # The entire state consists of the individual observations of all agents
                mlp_input_shape = self.cnn.features_dim * self.n_agents
            # observation
            if (
                self.obs_individual_obs is True
                and len(self.input_shape) > 1
                and len(self.input_shape[1]) == 3
            ):
                if self.critic_type == "cv_critic_ns":  # All individual observations
                    mlp_input_shape += self.cnn.features_dim * self.n_agents
                else:  # Single individual observation
                    mlp_input_shape += self.cnn.features_dim
            else:
                self.obs_individual_obs = False
            # action / last action / agent id
            if len(self.input_shape) > 2 and self.input_shape[2] > 0:
                mlp_input_shape += self.input_shape[2]
            input_shape = mlp_input_shape
            self.is_image = True

        self.fc1 = nn.Linear(input_shape, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def _encode_frames(self, pixels: Tensor) -> Tensor:
        """Encode critic images in episode, timestep, then agent order.

        Args:
            pixels: Raw frames with shape (B, T, A, C, H, W) or (frames, C, H, W).
                A local critic may see only one agent. Keep replay unchanged until
                backward so checkpointed CNN calls can read the original pixels.

        Returns:
            One feature row per frame on the learner device, in the same order as
            flattening the leading axes before convolution.

        Raises:
            NotImplementedError: The input has neither supported layout.
        """
        if pixels.ndim == 4:
            return self.cnn(pixels)
        if pixels.ndim != 6:
            raise NotImplementedError(f"Unsupported input shape for CNN: {pixels.shape}")
        if not self.cnn.microbatch or pixels.is_contiguous():
            return self.cnn(pixels.reshape(-1, *pixels.shape[-3:]))

        # Dropping the first or final timestep leaves gaps between episodes. A
        # reshape can copy the entire slice for each independent critic, and the
        # checkpoint for even one small chunk would then retain that full copy.
        # Flatten only coordinates. The encoder gathers pixels after splitting,
        # inside each checkpoint, and repeats that bounded gather during backward.
        axes = [th.arange(size, device=pixels.device) for size in pixels.shape[:3]]
        return self.cnn(IndexedFrames(pixels, th.cartesian_prod(*axes)))

    def forward(self, inputs: Union[Tensor, Sequence[Any]]) -> Tensor:
        """Encode optional images, concatenate auxiliary features, and apply the MLP value head.

        Assemble a fresh feature list so repeated critic evaluations can share the
        original pixels. Only encoded features are grouped or repeated across agents.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.

        Returns:
            Tensor: Predicted values or action values. The shared MADDPG image critic
                returns one row per (batch, time, agent), with the same joint visual
                state for every agent at a given batch and time index.
        """

        if self.is_image is True:
            x = [None]
            if self.obs_individual_obs:
                x.append(None)
            if len(self.input_shape) > 2 and self.input_shape[2] > 0:
                x.append(None)

            state = inputs[0]
            x[0] = self._encode_frames(state)
            joint_width = self.n_agents * self.cnn.features_dim
            # Joint critics group the team's features in environment order, even
            # when each agent has its own head. Local heads see a singleton axis.
            if state.ndim == 4 or state.shape[2] == self.n_agents:
                x[0] = x[0].reshape(-1, joint_width)
            else:
                assert state.shape[2] == self.n_agents_for_state == 1, (
                    "Expected one local frame or a full joint state per timestep"
                )
            if state.ndim == 6 and self.critic_type == "maddpg_critic":
                # Only shared MADDPG evaluates N focal agents in one head. Repeat
                # the whole joint row for each of them. Repeating features within
                # a row would discard every teammate's observation.
                x[0] = x[0].repeat_interleave(self.n_agents, dim=0)

            if self.obs_individual_obs:
                x[1] = self._encode_frames(inputs[1])
                if inputs[1].ndim == 4 or self.critic_type == "cv_critic_ns":
                    x[1] = x[1].reshape(-1, joint_width)

            # action / last action / agent id
            if len(self.input_shape) > 2 and self.input_shape[2] > 0:
                extra_feats_index = 2 if self.obs_individual_obs and len(inputs) > 1 else 1
                if len(inputs[extra_feats_index].shape) == 2:
                    # shape: (bs * max_t, n_agents * extra_feats_dim)
                    x[extra_feats_index] = inputs[extra_feats_index].clone()
                elif len(inputs[extra_feats_index].shape) == 4:
                    # shape: (bs, max_t, n_agents_for_state, extra_feats_dim)
                    extra_feats_dim = inputs[extra_feats_index].shape[3]
                    # shape: (bs, max_t, n_agents_for_state, extra_feats_dim) →
                    #        (bs * max_t * n_agents_for_state, extra_feats_dim)
                    x[extra_feats_index] = (
                        inputs[extra_feats_index].clone().reshape(-1, extra_feats_dim)
                    )
                else:
                    raise NotImplementedError(
                        "Unsupported input shape for MLP: {}".format(
                            inputs[extra_feats_index].shape
                        )
                    )

            if len(inputs) > 1:
                x = th.cat(x, dim=1)
            else:
                x = x[0]

        else:
            x = inputs.clone()

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q = self.fc3(x)
        return q
