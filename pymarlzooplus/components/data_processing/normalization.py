"""Running moments and normalization used by value-learning objectives.

RunningMeanStd merges minibatch statistics. PopArt maintains debiased
exponentially weighted moments and normalizes or denormalizes tensors across
the configured leading axes. Neither helper selects replay samples.
"""

import numpy as np
import torch.nn as nn
import torch as th
from typing import Tuple


class RunningMeanStd(object):
    """Merge streaming feature moments for reward and return normalization.

    The final tensor axis is treated as the feature axis. Adapted from
    https://github.com/semitable/fast-marl.
    """

    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = (), device="cpu"):
        """Initialize zero means, unit variances, and an epsilon-sized sample count.

        Moment merging follows the parallel variance-update formulation:
        https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
        """
        self.mean = th.zeros(shape, dtype=th.float32, device=device)
        self.var = th.ones(shape, dtype=th.float32, device=device)
        self.count = epsilon

    def update(self, arr):
        """Flatten leading sample axes and merge the minibatch mean, variance, and sample count."""
        arr = arr.reshape(-1, arr.size(-1))
        batch_mean = th.mean(arr, dim=0)
        batch_var = th.var(arr, dim=0)
        batch_count = arr.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count: int):
        """Combine existing and batch moments using their counts and between-mean correction."""
        # The between-mean correction preserves the variance of the combined
        # samples instead of simply averaging two batch variances.
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + th.square(delta) * self.count * batch_count / (self.count + batch_count)
        new_var = m_2 / (self.count + batch_count)

        new_count = batch_count + self.count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count


class PopArt(nn.Module):
    """Normalize tensor features using debiased exponentially weighted moments across leading axes."""

    def __init__(
        self,
        input_shape,
        norm_axes=1,
        beta=0.99999,
        per_element_update=False,
        epsilon=1e-5,
        device=th.device("cpu"),
    ):
        """Create non-trainable moment tensors and configure normalization axes, decay, and device."""

        super(PopArt, self).__init__()

        self.input_shape = input_shape
        self.norm_axes = norm_axes
        self.epsilon = epsilon
        self.beta = beta
        self.per_element_update = per_element_update
        self.tpdv = dict(dtype=th.float32, device=device)

        self.running_mean = nn.Parameter(th.zeros(input_shape), requires_grad=False).to(**self.tpdv)
        self.running_mean_sq = nn.Parameter(th.zeros(input_shape), requires_grad=False).to(
            **self.tpdv
        )
        self.debiasing_term = nn.Parameter(th.tensor(0.0), requires_grad=False).to(**self.tpdv)

    def reset_parameters(self):
        """Clear accumulated first and second moments and their debiasing weight."""
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        """Return debiased feature means and variances, applying the configured numerical floors."""
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    def forward(self, input_vector, train=True):
        """Normalize input features and optionally update running moments.

        Moment updates use detached values, so later batches do not backpropagate
        through earlier statistics. ``norm_axes`` leading dimensions are reduced;
        the remaining dimensions retain independent normalization statistics.
        """
        # Make sure input is float32
        if isinstance(input_vector, np.ndarray):
            input_vector = th.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        if train:
            # Detach input before adding it to running means to avoid backpropagating through it on
            # subsequent batches.
            detached_input = input_vector.detach()
            batch_mean = detached_input.mean(dim=tuple(range(self.norm_axes)))
            batch_sq_mean = (detached_input**2).mean(dim=tuple(range(self.norm_axes)))

            if self.per_element_update:
                batch_size = np.prod(detached_input.size()[: self.norm_axes])
                weight = self.beta**batch_size
            else:
                weight = self.beta

            self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
            self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
            self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

        mean, var = self.running_mean_var()
        out = (input_vector - mean[(None,) * self.norm_axes]) / th.sqrt(var)[
            (None,) * self.norm_axes
        ]

        return out

    def denormalize(self, input_vector):
        """Restore the original feature scale using current moments without updating them."""
        if isinstance(input_vector, np.ndarray):
            input_vector = th.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        mean, var = self.running_mean_var()
        out = input_vector * th.sqrt(var)[(None,) * self.norm_axes] + mean[(None,) * self.norm_axes]

        return out
