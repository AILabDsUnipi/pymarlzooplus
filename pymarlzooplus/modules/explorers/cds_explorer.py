# Code adapted from: https://github.com/lich14/CDS

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import torch as th
import torch.optim as optim
from torch import nn as nn
from torch.nn import functional as F

from pymarlzooplus.components.buffers.per_buffer import weight_episodes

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

        self.obs_shape = scheme["obs"]["vshape"]
        input_shape_without_id = args.hidden_dim + self.obs_shape + args.n_actions
        hidden_dim = args.observation_predictor_hidden_dim
        num_outputs = self.obs_shape

        input_shape_with_id = args.hidden_dim + self.obs_shape + args.n_actions + args.n_agents

        self.eval_predict_without_id = cdsObservationPredictor(
            input_shape_without_id, hidden_dim, num_outputs
        )
        self.target_predict_without_id = copy.deepcopy(self.eval_predict_without_id)

        self.eval_predict_with_id = cdsAgentIdObservationPredictor(
            input_shape_with_id, hidden_dim, num_outputs, args.n_agents
        )
        self.target_predict_with_id = copy.deepcopy(self.eval_predict_with_id)

    def cuda(self) -> None:
        """Move the explorer's networks to CUDA.

        Returns:
            None: No value is returned.
        """
        if self.args.use_cuda:
            self.eval_predict_with_id.to(self._device)
            self.target_predict_with_id.to(self._device)

            self.eval_predict_without_id.to(self._device)
            self.target_predict_without_id.to(self._device)

    def save_models(self, path: str) -> None:
        """Persist the explorer's model state and any associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        th.save(self.eval_predict_with_id.state_dict(), "{}/pid.th".format(path))
        th.save(self.eval_predict_without_id.state_dict(), "{}/poid.th".format(path))

    def load_models(self, path: str) -> None:
        """Restore the explorer's saved model state and associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.eval_predict_with_id.load_state_dict(
            th.load("{}/pid.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.target_predict_with_id.load_state_dict(
            th.load("{}/pid.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.eval_predict_without_id.load_state_dict(
            th.load("{}/poid.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.target_predict_without_id.load_state_dict(
            th.load("{}/poid.th".format(path), map_location=lambda storage, loc: storage)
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
        num_inputs (int): Width of the input feature dimension.
        hidden_dim (int): Width of the hidden or embedding feature dimension.
        num_outputs (int): Width of the output feature dimension.
        lr (float): Optimizer learning rate for the corresponding model parameters. Defaults
            to ``0.001``.
    """

    def __init__(
        self, num_inputs: int, hidden_dim: int, num_outputs: int, lr: float = 1e-3
    ) -> None:
        """Initialize the configured dimensions, networks, and component state.

        Observation predictor conditioned on agent history without explicit identity.

        Args:
            num_inputs (int): Width of the input feature dimension.
            hidden_dim (int): Width of the hidden or embedding feature dimension.
            num_outputs (int): Width of the output feature dimension.
            lr (float): Optimizer learning rate for the corresponding model parameters. Defaults
                to ``0.001``.

        Returns:
            None: Initializes the instance in place.
        """
        super(cdsObservationPredictor, self).__init__()

        self.linear1 = nn.Linear(num_inputs, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.last_fc = nn.Linear(hidden_dim, num_outputs)

        self.apply(weights_init_)
        self.lr = lr

        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)

    def forward(self, inputs: Union[Tensor, Sequence[Any]]) -> Tensor:
        """Predict observation features from the supplied conditioning variables.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.

        Returns:
            Tensor: Predicted features, intrinsic values/rewards, or latent samples with the
                sample axes retained; the final axis follows the corresponding model output.
        """
        h = F.relu(self.linear1(inputs))

        h = F.relu(self.linear2(h))
        x = self.last_fc(h)
        return x

    def get_log_pi(self, own_variable: Tensor, other_variable: Tensor) -> Tensor:
        r"""Return negative summed squared prediction error as an unnormalized log-likelihood score.

        .. math::

            \log\tilde p(y\mid x)=-\sum_j(f_j(x)-y_j)^2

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
        predict_variable = self.forward(own_variable)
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
        predict_variable = self.forward(own_variable)
        loss = F.mse_loss(predict_variable, other_variable, reduction="none")
        loss = loss.sum(dim=-1, keepdim=True)
        loss = weight_episodes(loss * mask, per_weights).sum() / mask.sum().clamp_min(1)

        self.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()


class cdsAgentIdObservationPredictor(nn.Module):
    """Observation predictor additionally conditioned on an explicit agent identity.

    Args:
        num_inputs (int): Width of the input feature dimension.
        hidden_dim (int): Width of the hidden or embedding feature dimension.
        num_outputs (int): Width of the output feature dimension.
        n_agents (int): Number of agents represented by the joint input or environment.
        lr (float): Optimizer learning rate for the corresponding model parameters. Defaults
            to ``0.001``.
    """

    def __init__(
        self, num_inputs: int, hidden_dim: int, num_outputs: int, n_agents: int, lr: float = 1e-3
    ) -> None:
        """Initialize the configured dimensions, networks, and component state.

        Observation predictor additionally conditioned on an explicit agent identity.

        Args:
            num_inputs (int): Width of the input feature dimension.
            hidden_dim (int): Width of the hidden or embedding feature dimension.
            num_outputs (int): Width of the output feature dimension.
            n_agents (int): Number of agents represented by the joint input or environment.
            lr (float): Optimizer learning rate for the corresponding model parameters. Defaults
                to ``0.001``.

        Returns:
            None: Initializes the instance in place.
        """
        super(cdsAgentIdObservationPredictor, self).__init__()

        self.linear1 = nn.Linear(num_inputs, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim + n_agents, hidden_dim)
        self.last_fc = nn.Linear(hidden_dim, num_outputs)

        self.apply(weights_init_)
        self.lr = lr
        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)

    def forward(self, input: Tensor, add_id: Tensor) -> Tensor:
        """Predict observation features from the supplied conditioning variables and appended agent
        identity.

        Args:
            input (Tensor): Input features on the model device. Image-capable paths accept image
                tensors plus appended scalar features.
            add_id (Tensor): State, action, latent, or conditioning tensor consumed by the
                prediction model; leading dimensions identify samples.

        Returns:
            Tensor: Predicted features, intrinsic values/rewards, or latent samples with the
                sample axes retained; the final axis follows the corresponding model output.
        """
        h = F.relu(self.linear1(input))

        h = th.cat([h, add_id], dim=-1)
        h = F.relu(self.linear2(h))
        x = self.last_fc(h)
        return x

    def get_log_pi(self, own_variable: Tensor, other_variable: Tensor, add_id: Tensor) -> Tensor:
        r"""Return negative summed squared prediction error as an unnormalized log-likelihood score.

        .. math::

            \log\tilde p(y\mid x)=-\sum_j(f_j(x)-y_j)^2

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
        predict_variable = self.forward(own_variable, add_id)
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
        predict_variable = self.forward(own_variable, add_id)
        loss = F.mse_loss(predict_variable, other_variable, reduction="none")
        loss = loss.sum(dim=-1, keepdim=True)
        loss = weight_episodes(loss * mask, per_weights).sum() / mask.sum().clamp_min(1)

        self.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()
