from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple, TypedDict, Union

import numpy as np
import torch as th
import torch.nn as nn

from pymarlzooplus.utils.runtime.config_utils import validate_value_normalization

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device


class RunningMeanStdState(TypedDict):
    """Plain checkpoint values for one running normalizer, without a pickled class instance.

    Attributes:
        mean: Detached floating tensor retaining the normalizer's feature dimensions.
        var: Detached population variance with the same feature dimensions.
        count: Effective sample count, including the constructor's epsilon pseudo-count.
    """

    mean: Tensor
    var: Tensor
    count: float


class RunningMeanStd(object):
    """Merge streaming feature moments for reward and return normalization.

    The final tensor axis is treated as the feature axis. Adapted from
    https://github.com/semitable/fast-marl.

    Args:
        epsilon (float): Initial effective sample count for RunningMeanStd, or lower bound
            for PopArt bias-correction division. Defaults to ``0.0001``.
        shape (Tuple[int, ...]): Tensor dimensions excluding any batch/time axes added by
            the caller. Defaults to ``()``.
        device (Union[str, device]): Device on which tensors or model parameters are stored,
            for example cpu or cuda:0. Defaults to ``'cpu'``.
    """

    def __init__(
        self, epsilon: float = 1e-4, shape: Tuple[int, ...] = (), device: Union[str, device] = "cpu"
    ) -> None:
        """Initialize zero means, unit variances, and an epsilon-sized sample count.

        Moment merging follows the parallel variance-update formulation:
        https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm

        Args:
            epsilon (float): Initial effective sample count for RunningMeanStd, or lower bound
                for PopArt bias-correction division. Defaults to ``0.0001``.
            shape (Tuple[int, ...]): Tensor dimensions excluding any batch/time axes added by
                the caller. Defaults to ``()``.
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0. Defaults to ``'cpu'``.

        Returns:
            None: Initializes the instance in place.
        """
        self.mean: Tensor = th.zeros(shape, dtype=th.float32, device=device)
        self.var: Tensor = th.ones(shape, dtype=th.float32, device=device)
        self.count: float = epsilon

    def state_dict(self) -> RunningMeanStdState:
        """Snapshot the complete running history without sharing storage or gradient graphs.

        Returns:
            RunningMeanStdState: Mean, population variance and effective sample count.
            Tensor copies retain their current dtype/device and feature dimensions. The
            dictionary contains only tensors and a Python float, suitable for ``torch.save``.
            Subsequent updates cannot change this snapshot; the live normalizer is untouched.
        """
        return {
            "mean": self.mean.detach().clone(),
            "var": self.var.detach().clone(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: RunningMeanStdState) -> None:
        """Restore required running moments after validating their complete feature layout.

        Args:
            state: Dictionary containing exactly ``mean``, ``var`` and ``count``. Moments
                must be finite floating tensors matching this normalizer's feature shapes;
                variance and count must be nonnegative. Zero count supports an unused
                normalizer initialized with zero epsilon. No fields are inferred or reset.

        Returns:
            None: Replaces moments with detached independent copies on this normalizer's
            current device, retaining the checkpoint's floating precision and sample count.
            Validation and device transfers finish before any live state is replaced.

        Raises:
            ValueError: Required fields are missing, malformed, nonfinite or incompatible
                with the configured feature dimensions.
            RuntimeError: A tensor cannot be transferred to the destination device.
        """
        if not isinstance(state, dict) or set(state) != {"mean", "var", "count"}:
            raise ValueError("RunningMeanStd state must contain exactly mean, var and count")
        mean, var, count = state["mean"], state["var"], state["count"]
        if not isinstance(mean, th.Tensor) or not isinstance(var, th.Tensor):
            raise ValueError("RunningMeanStd mean and var must be floating tensors")
        if not mean.is_floating_point() or not var.is_floating_point():
            raise ValueError("RunningMeanStd mean and var must be floating tensors")
        if mean.shape != self.mean.shape or var.shape != self.var.shape:
            raise ValueError("RunningMeanStd checkpoint feature shapes do not match the learner")
        if not th.isfinite(mean).all() or not th.isfinite(var).all() or (var < 0).any():
            raise ValueError("RunningMeanStd moments must be finite with nonnegative variance")
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float))
            or not math.isfinite(count)
            or count < 0
        ):
            raise ValueError("RunningMeanStd count must be a finite nonnegative number")
        # Preserve feature precision while adapting checkpoint tensors to the live device.
        new_mean = mean.detach().to(device=self.mean.device).clone()
        new_var = var.detach().to(device=self.var.device).clone()
        self.mean = new_mean
        self.var = new_var
        self.count = float(count)

    def update(self, arr: Tensor) -> None:
        """Merge population moments over leading sample axes, ignoring empty minibatches.

        Args:
            arr (Tensor): Floating values with a final feature axis and arbitrary leading
                sample axes. Callers must remove invalid samples before this unmasked update.
                Nonempty inputs use the normalizer's device and compatible feature dimensions.

        Returns:
            None: Updates mean, variance and count in place; empty inputs preserve all three.
            This method does not detach inputs. Callers own any gradient boundary.

        Raises:
            ValueError: Trailing feature dimensions disagree with the configured shape.
        """
        if arr.numel() == 0:
            return
        shape = self.mean.shape
        if shape and arr.shape[-len(shape) :] != shape:
            raise ValueError(f"Expected trailing feature shape {shape}, got {arr.shape}")
        if not shape and arr.ndim > 1 and arr.size(-1) != 1:
            raise ValueError("Scalar statistics expect one value per sample")
        arr = arr.reshape(-1, *shape)
        batch_mean = th.mean(arr, dim=0)
        # Merging moments requires population variance, including singleton batches.
        batch_var = th.var(arr, dim=0, unbiased=False)
        batch_count = arr.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    @property
    def scale(self) -> Tensor:
        """Return the per-feature divisor used in both directions of normalization.

        Returns:
            Tensor: Standard deviations on the moments' device and dtype,
            with unit scale for constant features. Stored variances stay exact.
        """
        # A zero initial count or a restored zero variance is valid. For a
        # constant feature, centering already gives zero. Dividing by one
        # keeps its gradient finite and makes the inverse transform consistent.
        # Replace exact zeros before sqrt to avoid its singular derivative.
        # Preserve every positive variance, including very small ones.
        return self.var.masked_fill(self.var == 0, 1.0).sqrt()

    def update_and_normalize(self, arr: Tensor, mask: Tensor) -> Tensor:
        """Update moments from real sample rows and standardize them, zeroing invalid rows.

        Each sample contributes its entire final feature vector once. For example,
        ``[batch, time, agents]`` returns retain separate agent moments, while scalar
        rewards shaped ``[batch, time, agents, 1]`` pool valid agent samples. True-terminal
        transitions and real zero rewards are samples; final observations and padding are not.

        Args:
            arr (Tensor): Floating samples with a final feature axis matching these moments.
                Leading axes index samples; inputs and moments share a device. Invalid rows
                may contain nonfinite placeholders and are excluded before arithmetic.
            mask (Tensor): Binary validity with shape ``arr.shape[:-1] + (1,)``. One flag
                selects a complete feature vector, preserving its feature/agent dimensions.

        Returns:
            Tensor: Standardized values with the input shape and ordinary floating dtype
            promotion. Invalid rows are exactly zero. Empty valid selections leave statistics
            unchanged. Constant features use unit scale. Moment updates are detached
            and normalization retains gradients through valid input samples only.

        Raises:
            ValueError: The mask does not supply exactly one flag per sample row.
        """
        if mask.shape != arr.shape[:-1] + (1,):
            raise ValueError("Normalization mask must have one flag per feature vector")
        valid = mask.bool()
        samples = arr[valid.squeeze(-1)]
        if samples.shape[0] == 0:
            return th.where(valid, arr, 0.0)
        # Running moments are persistent state, not part of the learner's gradient graph.
        with th.no_grad():
            self.update(samples)
        # Select before centering so NaN/Inf padding cannot contaminate the transform.
        safe = th.where(valid, arr, self.mean)
        normalized = (safe - self.mean) / self.scale
        return th.where(valid, normalized, 0.0)

    def update_from_moments(self, batch_mean: Tensor, batch_var: Tensor, batch_count: int) -> None:
        r"""Combine existing and batch moments using their counts and between-mean correction.

        .. math::

            \Delta=\mu_b-\mu,\quad n_{new}=n+n_b,\quad \mu_{new}=\mu+\Delta n_b/n_{new}
            v_{new}=\frac{nv+n_bv_b+\Delta^2nn_b/n_{new}}{n_{new}}

        The stored count n may include the initial epsilon pseudo-count. Batch moments are
        supplied by the caller; update uses population variance (unbiased=False). A zero-count
        update leaves existing moments unchanged, even if the supplied moments are nonfinite.

        Args:
            batch_mean (Tensor): Tensor values or moments consumed by the transform or
                normalization operation.
            batch_var (Tensor): Tensor values or moments consumed by the transform or
                normalization operation.
            batch_count (int): Number of samples represented by the supplied batch mean and
                variance.

        Returns:
            None: Merges nonempty moments without detaching them; zero-count inputs do nothing.
        """
        if batch_count == 0:
            return
        if batch_mean.shape != self.mean.shape or batch_var.shape != self.var.shape:
            raise ValueError("Batch moments must match the configured feature shape")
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


class ValueNorm(nn.Module):
    """Normalize critic targets with running moments without rescaling the value head.

    Only the statistics change during normalization. The critic optimizer remains
    responsible for fitting the value head. The same buffers support PopArt, which
    additionally compensates the final linear layer when these statistics change.

    Statistics are persistent float32 buffers on the requested device. Module conversions
    move or cast them. Normalization and its inverse preserve input gradients while
    moment updates use detached inputs.

    Args:
        input_shape (Union[int, Tuple[int, ...]]): Feature dimensions retained after
            reducing the leading sample axes.
        norm_axes (int): Number of leading sample axes reduced when updating normalization
            moments. Defaults to ``1``.
        beta (float): Exponential decay of the running first and second moments; values near
            one adapt more slowly. Defaults to ``0.99999``.
        per_element_update (bool): Whether the exponential-moment decay is raised to the
            minibatch sample count. Defaults to ``False``.
        epsilon (float): Lower bound for bias-correction division. Defaults to ``1e-05``.
        device (Union[str, device]): Device on which tensors or model parameters are stored,
            for example cpu or cuda:0. Defaults to ``th.device('cpu')``.

    Attributes:
        running_mean (Tensor): Exponentially weighted first moments with input_shape.
        running_mean_sq (Tensor): Exponentially weighted second moments with input_shape.
        debiasing_term (Tensor): Scalar accumulated weight used to debias both moments.
    """

    running_mean: Tensor
    running_mean_sq: Tensor
    debiasing_term: Tensor

    def __init__(
        self,
        input_shape: Union[int, Tuple[int, ...]],
        norm_axes: int = 1,
        beta: float = 0.99999,
        per_element_update: bool = False,
        epsilon: float = 1e-5,
        device: Union[str, device] = th.device("cpu"),
    ) -> None:
        """Register float32 moment buffers and configure normalization axes and decay.

        Tensor factory defaults cannot change the statistics' initial dtype. Persistent
        buffers participate in state_dict and module conversions without optimizer ownership.

        Args:
            input_shape (Union[int, Tuple[int, ...]]): Feature dimensions retained after
                reducing the leading sample axes.
            norm_axes (int): Number of leading sample axes reduced when updating normalization
                moments. Defaults to ``1``.
            beta (float): Exponential decay of the running first and second moments; values near
                one adapt more slowly. Defaults to ``0.99999``.
            per_element_update (bool): Whether the exponential-moment decay is raised to the
                minibatch sample count. Defaults to ``False``.
            epsilon (float): Lower bound for bias-correction division. Defaults to ``1e-05``.
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0. Defaults to ``th.device('cpu')``.

        Returns:
            None: Initializes the instance in place.
        """

        super().__init__()

        self.input_shape: Union[int, Tuple[int, ...]] = input_shape
        self.norm_axes: int = norm_axes
        self.epsilon: float = epsilon
        self.beta: float = beta
        self.per_element_update: bool = per_element_update

        # Converting a Parameter before assignment can return an unregistered Tensor.
        # These running moments are module state, so register them directly as buffers.
        self.register_buffer(
            "running_mean",
            th.zeros(input_shape, dtype=th.float32, device=device),
        )
        self.register_buffer(
            "running_mean_sq",
            th.zeros(input_shape, dtype=th.float32, device=device),
        )
        self.register_buffer(
            "debiasing_term",
            th.zeros((), dtype=th.float32, device=device),
        )

    def reset_parameters(self) -> None:
        """Clear accumulated first and second moments and their debiasing weight.

        Returns:
            None: No value is returned.
        """
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self) -> Tuple[Tensor, Tensor]:
        """Return debiased feature means and variances, applying the configured numerical floors.

        Returns:
            Tuple[Tensor, Tensor]: Bias-corrected running mean and variance; variance is clamped
                to at least 0.01.
        """
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    def forward(self, input_vector: Union[Tensor, ndarray], train: bool = True) -> Tensor:
        r"""Normalize input features and optionally update running moments.

        Moment updates use detached values, so later batches do not backpropagate
        through earlier statistics. ``norm_axes`` leading dimensions are reduced;
        the remaining dimensions retain independent normalization statistics.
        Tensor and NumPy inputs are converted to the buffers' current dtype/device,
        including after module.to(), module.float() or module.double().

        .. math::

            m\leftarrow wm+(1-w)\bar{x},\quad s\leftarrow ws+(1-w)\overline{x^2},\quad d\leftarrow wd+(1-w)
            \mu=m/d,\quad v=\max(s/d-\mu^2,0.01),\quad y=(x-\mu)/\sqrt{v}

        w is beta, or beta raised to the reduced sample count when per_element_update is
        enabled. The bias correction d has a lower bound of epsilon. Only
        PopArt.update_and_rescale also changes the external value head.

        Args:
            input_vector (Union[Tensor, ndarray]): Input values with leading sample axes and
                trailing feature dimensions retained by the normalizer.
            train (bool): Whether to update running normalization moments before transforming
                this input. Defaults to ``True``.

        Returns:
            Tensor: Normalized features with the input shape and current buffer dtype/device.
                Tensor inputs retain gradients through conversion and normalization;
                accumulated statistics remain detached.
        """
        if isinstance(input_vector, np.ndarray):
            input_vector = th.from_numpy(input_vector)
        input_vector = input_vector.to(self.running_mean)

        if input_vector.shape[self.norm_axes :] != self.running_mean.shape:
            raise ValueError("Value feature shape does not match the running moments")
        if train and input_vector.numel() > 0:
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

    def denormalize(self, input_vector: Union[Tensor, ndarray]) -> Tensor:
        """Restore the original feature scale using current moments without updating them.

        Inputs follow the current buffer dtype/device, including after module conversion.
        Tensor input gradients pass through the inverse normalization; moments stay detached.

        Args:
            input_vector (Union[Tensor, ndarray]): Input values with leading sample axes and
                trailing feature dimensions retained by the normalizer.

        Returns:
            Tensor: Values in the original feature scale, retaining input shape with the
                current buffer dtype/device. No statistics are updated.
        """
        if isinstance(input_vector, np.ndarray):
            input_vector = th.from_numpy(input_vector)
        input_vector = input_vector.to(self.running_mean)

        mean, var = self.running_mean_var()
        out = input_vector * th.sqrt(var)[(None,) * self.norm_axes] + mean[(None,) * self.norm_axes]

        return out


class PopArt(ValueNorm):
    """Preserve decoded critic values when the return distribution changes.

    Constructor arguments and checkpoint buffers are inherited from ValueNorm.
    Call update_and_rescale once on valid rollout returns. During optimization,
    normalize minibatch targets with train=False to keep the new scale fixed.
    """

    @th.no_grad()
    def update_and_rescale(self, targets: Tensor, head: nn.Linear) -> Tuple[Tensor, Tensor]:
        """Update return statistics while preserving the critic's decoded predictions.

        Args:
            targets: Valid, unnormalized returns with one row per agent transition.
            head: Final affine value layer on the normalizer device. Update it in
                place before building the critic autograd graph, once per rollout.

        Returns:
            Tuple: Scale and offset mapping behavior values from the previous
            normalization to the new one. Use the same transform for PPO clipping.
        """
        old_mean, old_var = self.running_mean_var()
        self(targets, train=True)
        mean, var = self.running_mean_var()
        # sigma_new * (scale * z + shift) + mu_new = sigma_old * z + mu_old.
        scale = old_var.sqrt() / var.sqrt()
        shift = (old_mean - mean) / var.sqrt()
        head.weight.mul_(scale.unsqueeze(-1))
        head.bias.mul_(scale).add_(shift)
        return scale, shift


def make_value_normalizer(args: SimpleNamespace, device: Union[str, device]) -> Optional[ValueNorm]:
    """Build the scalar return normalizer for a single critic.

    Args:
        args: Merged settings containing the critic's value_normalization mode.
        device: Initial device for the three running-statistic buffers.

    Returns:
        An independent ValueNorm or PopArt instance, or None for raw returns.
        HAPPO calls this once per agent. MAT-Dec and CommFormer share one critic.

    Raises:
        AssertionError: The configured normalization mode is invalid.
    """
    validate_value_normalization(args)
    if args.value_normalization == "none":
        return None
    if args.value_normalization == "popart":
        return PopArt(1, device=device)
    return ValueNorm(1, device=device)
