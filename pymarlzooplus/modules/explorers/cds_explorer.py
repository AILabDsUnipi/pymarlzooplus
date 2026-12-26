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
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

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
    restore_image_border,
)
from pymarlzooplus.utils.torch_utils import clip_grad_norm, preserve_optimizer_bindings, to_cuda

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

    def prediction_rewards_and_update(
        self,
        observations: Tensor,
        actions: Tensor,
        history: Tensor,
        mask: Tensor,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]],
    ) -> Tensor:
        """Score the next observation with both targets, then fit both online predictors.

        Rows follow the policy GRU's (episode, agent, time) order. Shuffling *all*
        rows before filtering preserves which valid examples share a 256-row Adam
        or RMSprop update, including the final partial group. Importance weights
        scale the squared errors. The divisor is the number of valid rows.

        Args:
            observations: Learner-device (B, T+1, N, D) features or (B, T+1, N, C,
                H, W) pixels. Compact uint8 replay can omit a constant zero border.
            actions: Current one-hot actions (B, T, N, A) on the same device.
            history: Detached recurrent state before each observation (B*N, T, H).
            mask: Valid transitions (B, T, 1). A terminal or truncated transition
                still predicts its filled successor. Padding has no learning weight.
            per_weights: Optional detached importance weight per sampled episode.

        Returns:
            Detached identity-weighted log score minus the score without identity,
            shaped (B, N, T, 1). The learner adds policy divergence separately.
        """
        batch, steps, agents = actions.shape[:3]
        shape = (batch, agents, steps)
        valid = mask.transpose(1, 2).expand(shape).reshape(-1, 1)
        sampler = BatchSampler(SubsetRandomSampler(range(len(valid))), 256, False)
        ids = th.eye(agents, device=history.device, dtype=history.dtype)
        image_shape = self.eval_predict_without_id.image_shape
        if image_shape is None:
            # Vectors and frozen features retain the original dense scoring pass.
            with th.no_grad():
                inputs = th.cat(
                    (
                        history.reshape(*shape, -1),
                        observations[:, :-1].transpose(1, 2),
                        actions.transpose(1, 2),
                    ),
                    dim=-1,
                ).flatten(0, 2)
                identity = ids[None, :, None, :].expand(*shape, agents).reshape(-1, agents)
                conditioned = th.cat((inputs, identity), dim=-1)
                targets = observations[:, 1:].transpose(1, 2).flatten(0, 2)
                log_p = self.target_predict_without_id.get_log_pi(inputs, targets)
                log_q = self.target_predict_with_id.get_log_pi(conditioned, targets, identity)
                rewards = self.args.cds_identity_coef * log_q - log_p
            weights = None
            if per_weights is not None:
                weights = th.as_tensor(per_weights, dtype=mask.dtype, device=mask.device)
                weights = weights[:, None, None].expand(shape).reshape(-1)
            for index in sampler:
                sample_weights = None if weights is None else weights[index]
                self.eval_predict_without_id.update(
                    inputs[index], targets[index], valid[index], sample_weights
                )
                self.eval_predict_with_id.update(
                    conditioned[index],
                    targets[index],
                    identity[index],
                    valid[index],
                    sample_weights,
                )
            return rewards.reshape(*shape, 1)

        # ---------------- Pixel prediction inputs ---------------- #
        # The encoder validates the shared setting. As in ICES, zero gives pixel
        # reconstruction a finite default. Each CDS row represents a single agent.
        limit = self.eval_predict_without_id.cnn.microbatch or 32
        size = image_shape[-2:]

        @th.no_grad()
        def image_inputs(rows: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
            """Gather a bounded group of transitions without copying an image sequence.

            Args:
                rows: Flat valid indices (M,) in episode, agent, time order.

            Returns:
                Detached history/pixel/action/ID inputs, next pixels and one-hot IDs.
                Each predictor's encoder scales only the raw pixel slice. The ID
                predictor also consumes the identity again at its second layer.
            """
            sequences = rows // steps
            episodes, agent = sequences // agents, sequences % agents
            times = rows % steps
            current = observations[episodes, times, agent]
            following = observations[episodes, times + 1, agent]
            # Gather before padding, flattening or promoting bytes to floats.
            # Build the wider input once. Its prefix is a view for the predictor
            # without identity, so the two networks share the same pixel storage.
            identity = ids[agent]
            inputs = th.cat(
                (
                    history[sequences, times],
                    restore_image_border(current, size).flatten(1),
                    actions[episodes, times, agent],
                    identity,
                ),
                dim=-1,
            )
            return inputs, restore_image_border(following, size).flatten(1), identity

        # -------------- End pixel prediction inputs -------------- #

        # ---------------- Detached pixel rewards ---------------- #
        rewards = history.new_zeros((len(valid), 1))
        valid_rows = valid[:, 0].nonzero(as_tuple=True)[0]
        with th.no_grad():
            for start in range(0, len(valid_rows), limit):
                rows = valid_rows[start : start + limit]
                inputs, targets, identity = image_inputs(rows)
                log_p = self.target_predict_without_id.get_log_pi(inputs[:, :-agents], targets)
                log_q = self.target_predict_with_id.get_log_pi(inputs, targets, identity)
                rewards[rows] = self.args.cds_identity_coef * log_q - log_p
                # Release the full-resolution matrices before gathering the next pair.
                del inputs, targets
        # -------------- End detached pixel rewards -------------- #

        # ---------------- Online pixel prediction ---------------- #
        # get_log_pi is the negative *sum* of squared pixel errors for each
        # row. Backpropagate its negation immediately to release each decoder
        # graph. Every chunk uses the same denominator, even the short tail.
        weights = weight_episodes(mask, per_weights).transpose(1, 2).expand(shape).reshape(-1, 1)
        predictors = (self.eval_predict_without_id, self.eval_predict_with_id)
        for index in sampler:
            sampled = th.as_tensor(index, device=mask.device)
            selected = sampled[valid[sampled, 0].bool()]
            for predictor in predictors:
                predictor.optimizer.zero_grad()
            for start in range(0, len(selected), limit):
                rows = selected[start : start + limit]
                inputs, targets, identity = image_inputs(rows)
                row_weights = weights[rows]
                log_p = self.eval_predict_without_id.get_log_pi(inputs[:, :-agents], targets)
                (-(log_p * row_weights).sum() / len(selected)).backward()
                log_q = self.eval_predict_with_id.get_log_pi(inputs, targets, identity)
                (-(log_q * row_weights).sum() / len(selected)).backward()
                del inputs, targets

            for predictor in predictors:
                if len(selected) == 0:
                    # A fully padded group used to backpropagate a zero loss. A
                    # missing gradient would skip momentum decay and step counters.
                    for parameter in predictor.parameters():
                        if parameter.requires_grad:
                            parameter.grad = th.zeros_like(parameter)
                # Match the vector updates. The fixed predictor limit applies to
                # the accumulated group, independently of the Q learner's limit.
                clip_grad_norm(
                    predictor.parameters(),
                    1.0,
                    enabled=predictor.use_grad_norm_clip,
                    collect_stats=False,
                )
                predictor.optimizer.step()
        # -------------- End online pixel prediction -------------- #
        return rewards.reshape(*shape, 1)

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
        args: Shared clipping switch, CNN/device settings and recurrent width.
            Required for images. Standalone vector predictors clip by default.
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
            args: Shared clipping switch, CNN/device settings and recurrent width.
                Required for images. Standalone vector predictors clip by default.
            optimizer: Registry key for this predictor, independent of the value learner.

        Returns:
            None: Initializes the predictor and an optimizer covering its encoder and decoder.
        """
        super().__init__()
        self.image_shape = image_shape
        # Standalone vector predictors can be built without experiment settings.
        self.use_grad_norm_clip: bool = args.use_grad_norm_clip if args is not None else True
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
                occupy the observation slice as flattened raw pixels. The shared
                encoder divides them by 255 before convolution.

        Returns:
            Tensor: Predicted next observation with shape ``(..., observation_width)``.
                Pixel outputs are unbounded estimates of normalized values in [0, 1].
        """
        if self.image_shape is not None:
            start = self.obs_offset
            stop = start + self.obs_width
            pixels = inputs[..., start:stop].reshape(*inputs.shape[:-1], *self.image_shape)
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
        This score omits the Gaussian normalization constant. Targets evaluate it
        under no_grad. Online predictors backpropagate the negated score per chunk.

        Args:
            own_variable: History, current observation and action concatenated per row.
            other_variable: Next observation with the same leading axes, in replay units.

        Returns:
            Negative summed squared error with shape (..., 1) on the learner device.
        """
        if self.image_shape is not None:
            other_variable = other_variable / 255.0
        predict_variable = self.forward(own_variable)
        # Treat negative squared observation error as a log-likelihood score.
        # Sum feature/pixel errors from (M, O) to (M, 1), retaining the
        # sample axis for identity-conditioned versus unconditioned comparison.
        # Negate only the reduced scores to avoid a second full image of errors.
        errors = F.mse_loss(predict_variable, other_variable, reduction="none")
        return -errors.sum(dim=-1, keepdim=True)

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
        clip_grad_norm(self.parameters(), 1.0, enabled=self.use_grad_norm_clip, collect_stats=False)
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
        args: Shared clipping switch, CNN/device settings and recurrent width.
            Required for images. Standalone vector predictors clip by default.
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
            args: Shared clipping switch, CNN/device settings and recurrent width.
                Required for images. Standalone vector predictors clip by default.
            optimizer: Registry key for this predictor, independent of the value learner.

        Returns:
            None: Initializes the predictor and an optimizer covering its encoder and decoder.
        """
        super().__init__()
        self.image_shape = image_shape
        self.use_grad_norm_clip: bool = args.use_grad_norm_clip if args is not None else True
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
                features with shape ``(..., num_inputs)``. The shared encoder divides
                raw pixels by 255. The other conditioning features keep their scale.
            add_id (Tensor): One-hot agent identities with shape ``(..., n_agents)``, also
                injected at the second hidden layer.

        Returns:
            Tensor: Predicted vector or flattened normalized image with shape
                ``(..., observation_width)``. The image decoder reconstructs every pixel.
        """
        if self.image_shape is not None:
            start = self.obs_offset
            stop = start + self.obs_width
            pixels = input[..., start:stop].reshape(*input.shape[:-1], *self.image_shape)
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
        This score omits the Gaussian normalization constant. Targets evaluate it
        under no_grad. Online predictors backpropagate the negated score per chunk.

        Args:
            own_variable: History, current observation, action and identity per row.
            other_variable: Next observation with the same leading axes, in replay units.
            add_id: The same one-hot agent identities injected at the second layer.

        Returns:
            Negative summed squared error with shape (..., 1) on the learner device.
        """
        if self.image_shape is not None:
            other_variable = other_variable / 255.0
        predict_variable = self.forward(own_variable, add_id)
        # Treat negative squared observation error as a log-likelihood score.
        # Sum feature/pixel errors from (M, O) to (M, 1), retaining the
        # sample axis for identity-conditioned versus unconditioned comparison.
        # Negate only the reduced scores to avoid a second full image of errors.
        errors = F.mse_loss(predict_variable, other_variable, reduction="none")
        return -errors.sum(dim=-1, keepdim=True)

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
        clip_grad_norm(self.parameters(), 1.0, enabled=self.use_grad_norm_clip, collect_stats=False)
        self.optimizer.step()
