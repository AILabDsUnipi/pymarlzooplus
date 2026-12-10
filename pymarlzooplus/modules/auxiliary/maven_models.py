# Code based on: https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/learners/noise_q_learner.py


from __future__ import annotations


from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch as th

from pymarlzooplus.modules.mixers.maven_mixer import mavenMixer as mavenMixer
from pymarlzooplus.utils.image_encoder_utils import TrainableImageEncoder

if TYPE_CHECKING:
    from torch import Tensor


class Discrim(th.nn.Module):
    """Trajectory-feature classifier predicting the episode's MAVEN latent variable.

    Args:
        input_size (int): Width of the input feature dimension.
        output_size (int): Width of the output feature dimension.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_size: int, output_size: int, args: SimpleNamespace) -> None:
        """Build the latent classifier with the configured hidden width and output categories.

        Args:
            input_size (int): Width of the input feature dimension.
            output_size (int): Width of the output feature dimension.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()

        self.args = args

        layers = [th.nn.Linear(input_size, self.args.discriminator_hidden_dim), th.nn.ReLU()]
        for _ in range(self.args.discriminator_num_layers - 1):
            layers.append(
                th.nn.Linear(self.args.discriminator_hidden_dim, self.args.discriminator_hidden_dim)
            )
            layers.append(th.nn.ReLU())
        layers.append(th.nn.Linear(self.args.discriminator_hidden_dim, output_size))

        self.model = th.nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Return latent-class logits for the supplied trajectory features.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.

        Returns:
            Tensor: Latent-class logits predicted from the aggregated trajectory features.
        """
        return self.model(x)


class RNNAggregator(th.nn.Module):
    """GRU feature aggregator used by the MAVEN trajectory discriminator.

    Args:
        input_size (int): Width of the input feature dimension.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_size: int, args: SimpleNamespace) -> None:
        """Construct the recurrent trajectory-feature aggregator.

        Args:
            input_size (int): Width of the input feature dimension.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()

        self.args = args
        self.input_size = input_size
        if isinstance(args.state_shape, tuple) and len(args.state_shape) == 4:
            self.cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)
        output_size = args.trajectory_encoder_hidden_dim

        self.rnn = th.nn.GRUCell(input_size, output_size)

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        """Advance the trajectory GRU cell and return its updated hidden state.

        Args:
            x (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.
            h (Tensor): Recurrent hidden state carried from the previous step.

        Returns:
            Tensor: Updated GRUCell hidden state of shape (batch,
                trajectory_encoder_hidden_dim).
        """
        return self.rnn(x, h)
