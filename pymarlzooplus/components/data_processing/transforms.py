"""Shape-aware transforms applied while writing episode-batch fields.

``infer_output_info`` extends the storage scheme before allocation, and
``transform`` derives values when the source field is updated. The standard
configuration uses ``OneHot`` to create ``actions_onehot`` from action indices.
"""

import torch as th


class Transform:
    """Define the value-transform and shape-inference interface used by EpisodeBatch preprocessing."""

    def transform(self, tensor):
        """Transform field values; concrete transforms must implement this method."""
        raise NotImplementedError

    def infer_output_info(self, vshape_in, dtype_in):
        """Return transformed value shape and dtype; concrete transforms must implement this
        method.
        """
        raise NotImplementedError


class OneHot(Transform):
    """Replace the final action-index axis with a float32 one-hot action vector."""

    def __init__(self, out_dim):
        """Store the number of categories in the transformed final axis."""
        self.out_dim = out_dim

    def transform(self, tensor):
        """Scatter integer indices into float32 one-hot vectors while preserving leading
        dimensions.
        """
        y_onehot = tensor.new(*tensor.shape[:-1], self.out_dim).zero_()
        y_onehot.scatter_(-1, tensor.long(), 1)
        return y_onehot.float()

    def infer_output_info(self, vshape_in, dtype_in):
        """Declare the one-hot value shape and float32 dtype for buffer allocation."""
        return (self.out_dim,), th.float32
