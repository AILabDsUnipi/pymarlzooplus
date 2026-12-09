from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch as th

if TYPE_CHECKING:
    from torch import Tensor, dtype


class Transform:
    """Define the value-transform and shape-inference interface used by EpisodeBatch preprocessing."""

    def transform(self, tensor: Tensor) -> Tensor:
        """Transform field values; concrete transforms must implement this method.

        Args:
            tensor (Tensor): Tensor values or moments consumed by the transform or normalization
                operation. Accepted for interface compatibility; this implementation does not
                read it directly.

        Returns:
            Tensor: Transformed tensor supplied by a concrete subclass. The base method raises
                NotImplementedError.
        """
        raise NotImplementedError

    def infer_output_info(
        self, vshape_in: Tuple[int, ...], dtype_in: dtype
    ) -> Tuple[Tuple[int, ...], dtype]:
        """Return transformed value shape and dtype; concrete transforms must implement this
        method.

        Args:
            vshape_in (Tuple[int, ...]): Tensor dimensions excluding any batch/time axes added
                by the caller. Accepted for interface compatibility; this implementation does
                not read it directly.
            dtype_in (dtype): Input tensor dtype used to infer the transformed field's storage
                dtype. Accepted for interface compatibility; this implementation does not read
                it directly.

        Returns:
            Tuple[Tuple[int, ...], dtype]: Transformed feature shape and dtype supplied by a
                subclass. The base method raises NotImplementedError.
        """
        raise NotImplementedError


class OneHot(Transform):
    """Replace the final action-index axis with a float32 one-hot action vector.

    Args:
        out_dim (int): Number of categories in the resulting one-hot feature vector.
    """

    def __init__(self, out_dim: int) -> None:
        """Store the number of categories in the transformed final axis.

        Args:
            out_dim (int): Number of categories in the resulting one-hot feature vector.

        Returns:
            None: Initializes the instance in place.
        """
        self.out_dim = out_dim

    def transform(self, tensor: Tensor) -> Tensor:
        """Scatter integer indices into float32 one-hot vectors while preserving leading
        dimensions.

        Args:
            tensor (Tensor): Tensor values or moments consumed by the transform or normalization
                operation.

        Returns:
            Tensor: Scatter integer indices into float32 one-hot vectors while preserving
                leading dimensions.
        """
        y_onehot = tensor.new(*tensor.shape[:-1], self.out_dim).zero_()
        y_onehot.scatter_(-1, tensor.long(), 1)
        return y_onehot.float()

    def infer_output_info(
        self, vshape_in: Tuple[int, ...], dtype_in: dtype
    ) -> Tuple[Tuple[int, ...], dtype]:
        """Declare the one-hot value shape and float32 dtype for buffer allocation.

        Args:
            vshape_in (Tuple[int, ...]): Tensor dimensions excluding any batch/time axes added
                by the caller. Accepted for interface compatibility; this implementation does
                not read it directly.
            dtype_in (dtype): Input tensor dtype used to infer the transformed field's storage
                dtype. Accepted for interface compatibility; this implementation does not read
                it directly.

        Returns:
            Tuple[Tuple[int, ...], dtype]: One-hot feature shape (out_dim,) and floating-point
                tensor dtype.
        """
        return (self.out_dim,), th.float32
