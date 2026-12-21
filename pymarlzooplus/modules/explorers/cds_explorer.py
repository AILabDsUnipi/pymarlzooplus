# Code adapted from: https://github.com/lich14/CDS

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch as th
from torch import nn as nn
from torch.nn import functional as F

from pymarlzooplus.components.buffers.per_buffer import weight_episodes
from pymarlzooplus.components.optimizers import OptimizerSettings, build_optimizer
from pymarlzooplus.utils.learning.checkpoint_utils import (
    load_delayed_state,
    load_optimizer_state,
    save_delayed_state,
)
from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageDecoder,
    TrainableImageEncoder,
)
from pymarlzooplus.utils.torch_utils import preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor
    from torch.nn import Module


class cdsExplorer:
    """CDS observation predictors used by the learner to compute diversity rewards.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
    """

    def __init__(self, args: SimpleNamespace, scheme: Dict[str, Dict[str, Any]]) -> None:
        """Initialize the configured dimensions, networks, and component state.

        CDS observation predictors used by the learner to compute diversity rewards.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            None: Initializes the instance in place.
        """
        self.args = args
        self._device = "cuda" if args.use_cuda and th.cuda.is_available() else "cpu"

        obs_shape = scheme["obs"]["vshape"]
        image_shape = obs_shape if isinstance(obs_shape, tuple) else None
        self.obs_shape = int(np.prod(obs_shape))
        input_shape_without_id = args.hidden_dim + self.obs_shape + args.n_actions
        hidden_dim = args.observation_predictor_hidden_dim
        num_outputs = self.obs_shape

        input_shape_with_id = args.hidden_dim + self.obs_shape + args.n_actions + args.n_agents

        self.eval_predict_without_id = cdsObservationPredictor(
            input_shape_without_id,
            hidden_dim,
            num_outputs,
            image_shape=image_shape,
            args=args,
            optimizer=args.aux_optimizer,
        )
        self.target_predict_without_id = copy.deepcopy(self.eval_predict_without_id)

        self.eval_predict_with_id = cdsAgentIdObservationPredictor(
            input_shape_with_id,
            hidden_dim,
            num_outputs,
            args.n_agents,
            image_shape=image_shape,
            args=args,
            optimizer=args.aux_optimizer,
        )
        self.target_predict_with_id = copy.deepcopy(self.eval_predict_with_id)

    def cuda(self) -> None:
        """Move the explorer's networks to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.eval_predict_with_id, self.eval_predict_without_id],
            [self.eval_predict_with_id.optimizer, self.eval_predict_without_id.optimizer],
        ):
            if self.args.use_cuda:
                to_cuda(self.eval_predict_with_id, self._device)
                to_cuda(self.target_predict_with_id, self._device)

                to_cuda(self.eval_predict_without_id, self._device)
                to_cuda(self.target_predict_without_id, self._device)

    def save_models(self, path: str) -> None:
        """Persist the explorer's model state and any associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Saves the lagged predictors independently of the online predictors.
        """
        th.save(self.eval_predict_with_id.state_dict(), "{}/pid.th".format(path))
        th.save(self.eval_predict_without_id.state_dict(), "{}/poid.th".format(path))
        th.save(
            {
                "with_id": self.eval_predict_with_id.optimizer.state_dict(),
                "without_id": self.eval_predict_without_id.optimizer.state_dict(),
            },
            "{}/cds_predictor_optimizers.th".format(path),
        )
        save_delayed_state(
            path,
            {},
            filename="cds_targets.th",
            with_id=self.target_predict_with_id,
            without_id=self.target_predict_without_id,
        )

    def load_models(self, path: str) -> None:
        """Restore the explorer's saved model state and associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Restores both predictors and delayed state. The live predictors
            keep their own rates while receiving the saved optimizer history.

        Raises:
            FileNotFoundError: A required checkpoint component is missing.
            ValueError: The checkpoint layout or update counters are incompatible.
        """
        self.eval_predict_with_id.load_state_dict(
            th.load("{}/pid.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.eval_predict_without_id.load_state_dict(
            th.load("{}/poid.th".format(path), map_location=lambda storage, loc: storage)
        )
        optimizer_path = Path(path) / "cds_predictor_optimizers.th"
        optimizers = th.load(optimizer_path, map_location=self.args.device)
        load_optimizer_state(
            self.eval_predict_with_id.optimizer,
            optimizers["with_id"],
            "CDS predictor with identity",
        )
        load_optimizer_state(
            self.eval_predict_without_id.optimizer,
            optimizers["without_id"],
            "CDS predictor without identity",
        )
        load_delayed_state(
            path,
            counter_names=(),
            filename="cds_targets.th",
            with_id=self.target_predict_with_id,
            without_id=self.target_predict_without_id,
        )

    def update_targets(self) -> None:
        """Copy the live prediction networks into their target counterparts.

        Returns:
            None: No value is returned.
        """
        self.target_predict_with_id.load_state_dict(self.eval_predict_with_id.state_dict())
        self.target_predict_without_id.load_state_dict(self.eval_predict_without_id.state_dict())


LOG_SIG_MAX = 2
LOG_SIG_MIN = -20
epsilon = 1e-6


def weights_init_(m: Module) -> None:
    """Initialize Policy weights

    Args:
        m (Module): Neural-network module participating in the operation; target modules
            provide detached learning targets where used.

    Returns:
        None: No value is returned.
    """
    if isinstance(m, nn.Linear):
        th.nn.init.xavier_uniform_(m.weight, gain=1)
        th.nn.init.constant_(m.bias, 0)


class cdsObservationPredictor(nn.Module):
    """Observation predictor conditioned on agent history without explicit identity.

    Args:
        num_inputs (int): Width of concatenated recurrent, observation, action, and ID inputs.
        hidden_dim (int): Hidden width of the observation-prediction network.
        num_outputs (int): Flattened observation width, including all pixels in image mode.
        lr (float): Predictor learning rate. Defaults to 0.001.
        image_shape (Optional[Tuple[int, int, int]]): ``(C, H, W)`` for a pixel target;
            ``None`` retains the vector predictor.
        args (Optional[SimpleNamespace]): CNN/device settings and recurrent hidden width.
            Required when ``image_shape`` is supplied.
        optimizer: Registry key for this predictor, independent of the value learner.
    """

    def __init__(
        self,
        num_inputs: int,
        hidden_dim: int,
        num_outputs: int,
        lr: float = 0.001,
        image_shape: Optional[Tuple[int, int, int]] = None,
        args: Optional[SimpleNamespace] = None,
        optimizer: str = "adam",
    ) -> None:
        """Build the next-observation predictor with optional pixel reconstruction.

        Args:
            num_inputs (int): Width of concatenated recurrent, observation, action, and ID inputs.
            hidden_dim (int): Hidden width of the observation-prediction network.
            num_outputs (int): Flattened observation width, including all pixels in image mode.
            lr (float): Predictor learning rate. Defaults to 0.001.
            image_shape (Optional[Tuple[int, int, int]]): ``(C, H, W)`` for a pixel target;
                ``None`` retains the vector predictor.
            args (Optional[SimpleNamespace]): CNN/device settings and recurrent hidden width.
                Required when ``image_shape`` is supplied.
            optimizer: Registry key for this predictor, independent of the value learner.

        Returns:
            None: Initializes the predictor and an optimizer covering its encoder and decoder.
        """
        super().__init__()
        self.image_shape = image_shape
        self.obs_width = num_outputs
        if image_shape is not None:
            self.obs_offset = args.hidden_dim
            self.cnn = TrainableImageEncoder((image_shape, 0), args)
            num_inputs += args.cnn_features_dim - num_outputs
        self.linear1 = nn.Linear(num_inputs, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.last_fc = (
            TrainableImageDecoder(hidden_dim, image_shape, args)
            if image_shape is not None
            else nn.Linear(hidden_dim, num_outputs)
        )
        self.apply(weights_init_)
        self.lr = lr
        self.optimizer = build_optimizer(optimizer, self.parameters(), OptimizerSettings(lr=lr))

    def forward(self, inputs: Tensor) -> Tensor:
        """Predict the next observation in its original vector or pixel space.

        Args:
            inputs (Tensor): Concatenated history, current observation, and action with shape
                ``(..., hidden_dim + observation_width + n_actions)``. Image observations
                occupy the observation slice as flattened raw pixels; the CNN receives
                those pixels divided by 255.

        Returns:
            Tensor: Predicted next observation with shape ``(..., observation_width)``.
                Pixel outputs are unbounded estimates of normalized values in [0, 1].
        """
        if self.image_shape is not None:
            start = self.obs_offset
            stop = start + self.obs_width
            pixels = inputs[..., start:stop].reshape(*inputs.shape[:-1], *self.image_shape) / 255.0
            features = self.cnn(pixels)
            inputs = th.cat((inputs[..., :start], features, inputs[..., stop:]), dim=-1)
        h = F.relu(self.linear1(inputs))

        h = F.relu(self.linear2(h))
        x = self.last_fc(h).reshape(*h.shape[:-1], -1)
        return x

    def get_log_pi(self, own_variable: Tensor, other_variable: Tensor) -> Tensor:
        r"""Return negative summed squared prediction error as an unnormalized log-likelihood score.

        .. math::

            \log\tilde p(y\mid x)=-\sum_j(f_j(x)-y_j)^2

        For image targets, both prediction and target use the [0, 1] pixel scale.
        The sum includes every channel and spatial location, preserving pixel prediction.
        This is a negative squared-error score, without a Gaussian normalization constant. The
        agent-conditioned predictor appends the identity features before computing the
        prediction.

        Args:
            own_variable (Tensor): State, action, latent, or conditioning tensor consumed by the
                prediction model; leading dimensions identify samples.
            other_variable (Tensor): State, action, latent, or conditioning tensor consumed by
                the prediction model; leading dimensions identify samples.

        Returns:
            Tensor: Predicted features, intrinsic values/rewards, or latent samples with the
                sample axes retained; the final axis follows the corresponding model output.
        """
        if self.image_shape is not None:
            other_variable = other_variable / 255.0
        predict_variable = self.forward(own_variable)
        # Treat negative squared observation error as a log-likelihood score.
        # Sum feature/pixel errors from (M, O) to (M, 1), retaining the
        # sample axis for identity-conditioned versus unconditioned comparison.
        log_prob = -1 * F.mse_loss(predict_variable, other_variable, reduction="none")
        log_prob = th.sum(log_prob, -1, keepdim=True)
        return log_prob

    def update(
        self,
        own_variable: Tensor,
        other_variable: Tensor,
        mask: Tensor,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> None:
        """Fit next-observation predictions with a masked squared-error objective.

        Optional episode importance weights scale the loss; the valid mask determines its
        normalization.

        Args:
            own_variable (Tensor): State, action, latent, or conditioning tensor consumed by the
                prediction model; leading dimensions identify samples.
            other_variable (Tensor): State, action, latent, or conditioning tensor consumed by
                the prediction model; leading dimensions identify samples.
            mask (Tensor): Validity or recurrent-boundary indicators. Zero entries suppress
                padded transitions or reset the corresponding hidden state.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            None: No value is returned.
        """
        if self.image_shape is not None:
            other_variable = other_variable / 255.0
        predict_variable = self.forward(own_variable)
        loss = F.mse_loss(predict_variable, other_variable, reduction="none")
        # Sum reconstruction features first, then average only valid samples.
        # Optional importance weights are aligned with these sampled rows.
        loss = loss.sum(dim=-1, keepdim=True)
        loss = weight_episodes(loss * mask, per_weights).sum() / mask.sum().clamp_min(1)

        self.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()


class cdsAgentIdObservationPredictor(nn.Module):
    """Observation predictor additionally conditioned on an explicit agent identity.

    Args:
        num_inputs (int): Width of concatenated recurrent, observation, action, and ID inputs.
        hidden_dim (int): Hidden width of the observation-prediction network.
        num_outputs (int): Flattened observation width, including all pixels in image mode.
        n_agents (int): Width of the agent identity supplied to the second layer.
        lr (float): Predictor learning rate. Defaults to 0.001.
        image_shape (Optional[Tuple[int, int, int]]): ``(C, H, W)`` for a pixel target;
            ``None`` retains the vector predictor.
        args (Optional[SimpleNamespace]): CNN/device settings and recurrent hidden width.
            Required when ``image_shape`` is supplied.
        optimizer: Registry key for this predictor, independent of the value learner.
    """

    def __init__(
        self,
        num_inputs: int,
        hidden_dim: int,
        num_outputs: int,
        n_agents: int,
        lr: float = 0.001,
        image_shape: Optional[Tuple[int, int, int]] = None,
        args: Optional[SimpleNamespace] = None,
        optimizer: str = "adam",
    ) -> None:
        """Build the next-observation predictor with optional pixel reconstruction.

        Args:
            num_inputs (int): Width of concatenated recurrent, observation, action, and ID inputs.
            hidden_dim (int): Hidden width of the observation-prediction network.
            num_outputs (int): Flattened observation width, including all pixels in image mode.
            n_agents (int): Width of the agent identity supplied to the second layer.
            lr (float): Predictor learning rate. Defaults to 0.001.
            image_shape (Optional[Tuple[int, int, int]]): ``(C, H, W)`` for a pixel target;
                ``None`` retains the vector predictor.
            args (Optional[SimpleNamespace]): CNN/device settings and recurrent hidden width.
                Required when ``image_shape`` is supplied.
            optimizer: Registry key for this predictor, independent of the value learner.

        Returns:
            None: Initializes the predictor and an optimizer covering its encoder and decoder.
        """
        super().__init__()
        self.image_shape = image_shape
        self.obs_width = num_outputs
        if image_shape is not None:
            self.obs_offset = args.hidden_dim
            self.cnn = TrainableImageEncoder((image_shape, 0), args)
            num_inputs += args.cnn_features_dim - num_outputs
        self.linear1 = nn.Linear(num_inputs, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim + n_agents, hidden_dim)
        self.last_fc = (
            TrainableImageDecoder(hidden_dim, image_shape, args)
            if image_shape is not None
            else nn.Linear(hidden_dim, num_outputs)
        )
        self.apply(weights_init_)
        self.lr = lr
        self.optimizer = build_optimizer(optimizer, self.parameters(), OptimizerSettings(lr=lr))

    def forward(self, input: Tensor, add_id: Tensor) -> Tensor:
        """Predict the next observation conditioned additionally on the agent's identity.

        Args:
            input (Tensor): Concatenated history, flattened observation, action, and identity
                features with shape ``(..., num_inputs)``. Raw pixels are divided by 255
                before convolution; the other conditioning features keep their scale.
            add_id (Tensor): One-hot agent identities with shape ``(..., n_agents)``, also
                injected at the second hidden layer.

        Returns:
            Tensor: Predicted vector or flattened normalized image with shape
                ``(..., observation_width)``. The image decoder reconstructs every pixel.
        """
        if self.image_shape is not None:
            start = self.obs_offset
            stop = start + self.obs_width
            pixels = input[..., start:stop].reshape(*input.shape[:-1], *self.image_shape) / 255.0
            features = self.cnn(pixels)
            input = th.cat((input[..., :start], features, input[..., stop:]), dim=-1)
        h = F.relu(self.linear1(input))

        h = th.cat([h, add_id], dim=-1)
        h = F.relu(self.linear2(h))
        x = self.last_fc(h).reshape(*h.shape[:-1], -1)
        return x

    def get_log_pi(self, own_variable: Tensor, other_variable: Tensor, add_id: Tensor) -> Tensor:
        r"""Return negative summed squared prediction error as an unnormalized log-likelihood score.

        .. math::

            \log\tilde p(y\mid x)=-\sum_j(f_j(x)-y_j)^2

        For image targets, both prediction and target use the [0, 1] pixel scale.
        The sum includes every channel and spatial location, preserving pixel prediction.
        This is a negative squared-error score, without a Gaussian normalization constant. The
        agent-conditioned predictor appends the identity features before computing the
        prediction.

        Args:
            own_variable (Tensor): State, action, latent, or conditioning tensor consumed by the
                prediction model; leading dimensions identify samples.
            other_variable (Tensor): State, action, latent, or conditioning tensor consumed by
                the prediction model; leading dimensions identify samples.
            add_id (Tensor): State, action, latent, or conditioning tensor consumed by the
                prediction model; leading dimensions identify samples.

        Returns:
            Tensor: Predicted features, intrinsic values/rewards, or latent samples with the
                sample axes retained; the final axis follows the corresponding model output.
        """
        if self.image_shape is not None:
            other_variable = other_variable / 255.0
        predict_variable = self.forward(own_variable, add_id)
        # Treat negative squared observation error as a log-likelihood score.
        # Sum feature/pixel errors from (M, O) to (M, 1), retaining the
        # sample axis for identity-conditioned versus unconditioned comparison.
        log_prob = -1 * F.mse_loss(predict_variable, other_variable, reduction="none")
        log_prob = th.sum(log_prob, -1, keepdim=True)
        return log_prob

    def update(
        self,
        own_variable: Tensor,
        other_variable: Tensor,
        add_id: Tensor,
        mask: Tensor,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> None:
        """Fit next-observation predictions with a masked squared-error objective.

        Optional episode importance weights scale the loss; the valid mask determines its
        normalization.

        Args:
            own_variable (Tensor): State, action, latent, or conditioning tensor consumed by the
                prediction model; leading dimensions identify samples.
            other_variable (Tensor): State, action, latent, or conditioning tensor consumed by
                the prediction model; leading dimensions identify samples.
            add_id (Tensor): State, action, latent, or conditioning tensor consumed by the
                prediction model; leading dimensions identify samples.
            mask (Tensor): Validity or recurrent-boundary indicators. Zero entries suppress
                padded transitions or reset the corresponding hidden state.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            None: No value is returned.
        """
        if self.image_shape is not None:
            other_variable = other_variable / 255.0
        predict_variable = self.forward(own_variable, add_id)
        loss = F.mse_loss(predict_variable, other_variable, reduction="none")
        # Sum reconstruction features first, then average only valid samples.
        # Optional importance weights are aligned with these sampled rows.
        loss = loss.sum(dim=-1, keepdim=True)
        loss = weight_episodes(loss * mask, per_weights).sum() / mask.sum().clamp_min(1)

        self.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()
