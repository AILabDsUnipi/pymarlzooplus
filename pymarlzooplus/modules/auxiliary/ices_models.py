from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn

from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageDecoder,
    TrainableImageEncoder,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


class _WorldImageEncoder(TrainableImageEncoder):
    """Encode the ICES world model's normalized states and signed pixel changes.

    ICES normalizes before forming prediction targets. The prior and recognition
    networks also encode changes in those same units, including model predictions.
    Keep the shared encoder's device placement, microbatching and parameter layout.

    Args:
        input_shape: Per-agent image shape and appended feature width.
        args: ICES settings for the trainable CNN.
    """

    def _normalize_pixels(self, images: Tensor) -> Tensor:
        """Preserve the units shared by the ICES encoders and decoders.

        Args:
            images: Float states in [0, 1] or changes in [-1, 1] with shape
                (frames, channels, height, width) on the CNN device.

        Returns:
            The input tensor unchanged, including any gradient history.
        """
        return images


class icesBaselineStatePredictor(nn.Module):
    """Deterministic next-state predictor conditioned on current state and joint actions.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Build a state-difference baseline for vectors or normalized image pixels.

        Args:
            args (SimpleNamespace): ICES state/action dimensions, hidden width, CNN feature
                width, and devices. Image states have shape ``(N, C, H, W)``.

        Returns:
            None: Creates action embeddings and the vector or convolutional predictor.
        """
        super().__init__()
        hidden_dim = args.hidden_dim
        embedding_dim = args.world_action_embed_dim
        n_actions = args.n_actions
        state_dim = int(np.prod(args.state_shape))
        self.n_agents = args.n_agents
        self.state_shape = args.state_shape
        self.is_image = isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        input_dim = state_dim
        if self.is_image:
            self.cnn = _WorldImageEncoder((args.state_shape[1:], 0), args)
            input_dim = args.state_shape[0] * args.cnn_features_dim
        self.embedding = nn.Embedding(n_actions + 1, embedding_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim + embedding_dim * self.n_agents, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            TrainableImageDecoder(hidden_dim, args.state_shape, args)
            if self.is_image
            else nn.Linear(hidden_dim, state_dim),
        )
        self.non_linear = nn.Tanh()

    def forward(self, s: Tensor, a: Tensor) -> Tensor:
        """Predict state differences from the current state and embedded joint actions.

        Args:
            s (Tensor): Current state with shape ``(B, state_dim)``. Image states contain
                flattened pixels normalized to [0, 1], restored to images before the CNN.
            a (Tensor): Integer joint actions with shape ``(B, n_agents)``. A masked action
                is -1 and maps to the embedding's padding index.

        Returns:
            Tensor: Predicted state difference of shape ``(B, state_dim)``. For image
                states, the decoder predicts every pixel change, bounded to [-1, 1].
        """
        assert len(a.shape) == 2
        bs, n_agents = a.shape
        assert n_agents == self.n_agents
        # avoid zeros, (bs, n_agents) range(1, n_actions)
        a = a + 1
        a_embedding = self.embedding(a).reshape((bs, -1))
        if self.is_image:
            s = self.cnn(s.reshape(bs, *self.state_shape)).reshape(bs, -1)
        x = torch.cat([s, a_embedding], dim=-1)

        out = self.mlp(x).reshape(bs, -1)
        # Normalized image differences lie in [-1, 1]; retain the original
        # vector model's bounded-mean parameterization as well.
        out = self.non_linear(out)

        return out


class icesCvaeEncoder(nn.Module):
    """Gaussian latent encoder conditioned on state, actions, and a state-difference estimate.

    Args:
        state_dim (int): Flattened state dimension, including every pixel for image states.
        embedding_dim (int): Width of each action embedding.
        n_agents (int): Number of agent actions in the joint action.
        n_actions (int): Discrete action count; an extra embedding represents masked actions.
        z_dim (int): Width of the Gaussian latent variable.
        hidden_dim (int): MLP hidden width. Defaults to 64.
        args (Optional[SimpleNamespace]): Image dimensions and encoder/device settings.
            ``None`` retains the original vector-only construction.
    """

    def __init__(
        self,
        state_dim: int,
        embedding_dim: int,
        n_agents: int,
        n_actions: int,
        z_dim: int,
        hidden_dim: int = 64,
        args: Optional[SimpleNamespace] = None,
    ) -> None:
        """Construct the Gaussian latent encoder of the pixel or vector world model.

        Args:
            state_dim (int): Flattened state dimension, including every pixel for image states.
            embedding_dim (int): Width of each action embedding.
            n_agents (int): Number of agent actions in the joint action.
            n_actions (int): Discrete action count; an extra embedding represents masked actions.
            z_dim (int): Width of the Gaussian latent variable.
            hidden_dim (int): MLP hidden width. Defaults to 64.
            args (Optional[SimpleNamespace]): Image dimensions and encoder/device settings.
                ``None`` retains the original vector-only construction.

        Returns:
            None: Initializes the conditional latent encoder.
        """
        super().__init__()
        self.n_agents = n_agents
        self.is_image = (
            args is not None and isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        )
        if self.is_image:
            self.state_shape = args.state_shape
            self.cnn = _WorldImageEncoder((args.state_shape[1:], 0), args)
            state_dim = args.state_shape[0] * args.cnn_features_dim
        self.embedding = nn.Embedding(n_actions + 1, embedding_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(2 * state_dim + embedding_dim * n_agents, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * z_dim),
        )

    def forward(self, x_s: Tensor, x_a: Tensor, y_s_prime: Tensor) -> Tuple[Tensor, Tensor]:
        """Return Gaussian latent parameters conditioned on a state transition.

        Args:
            x_s (Tensor): Current states with shape ``(B, state_dim)``. Image pixels are
                flattened and normalized to [0, 1].
            x_a (Tensor): Integer joint actions with shape ``(B, n_agents)``; -1 denotes
                an omitted action in the local model.
            y_s_prime (Tensor): Observed or baseline-predicted state differences with shape
                ``(B, state_dim)``. In image mode, these are normalized pixel changes,
                encoded by the same CNN used for the current state.

        Returns:
            Tuple[Tensor, Tensor]: Latent means and positive standard deviations, each
                with shape ``(B, z_dim)``. The caller applies the minimum scale of 0.01.
        """
        assert len(x_a.shape) == 2
        bs, n_agents = x_a.shape
        assert n_agents == self.n_agents
        # avoid zeros, (bs, (n_agents * n_agents + 1))
        x_a = x_a + 1
        x_a_embedding = self.embedding(x_a).reshape((bs, -1))

        if self.is_image:
            # Both conditions are encoded, but the reconstruction target remains pixels.
            x_s = self.cnn(x_s.reshape(bs, *self.state_shape)).reshape(bs, -1)
            y_s_prime = self.cnn(y_s_prime.reshape(bs, *self.state_shape)).reshape(bs, -1)
        xy = torch.cat([x_s, x_a_embedding, y_s_prime], dim=-1)
        z_param = self.mlp(xy)
        z_mu, z_sigma = torch.chunk(z_param, 2, dim=-1)
        # Bound log scales before exp so sampling and the Gaussian variance stay finite.
        z_sigma = torch.exp(z_sigma.clamp(min=-5.0, max=5.0))

        return z_mu, z_sigma


class icesCvaeDecoder(nn.Module):
    """Gaussian state-difference decoder mapping latent samples to vector or pixel predictions.

    Args:
        state_dim (int): Number of scalar state components or normalized image pixels.
        z_dim (int): Width of the latent sample.
        hidden_dim (int): Hidden width before the output decoder.
        args (Optional[SimpleNamespace]): Image shape and CNN device settings. Defaults
            to ``None`` for the vector decoder.
    """

    def __init__(
        self,
        state_dim: int,
        z_dim: int,
        hidden_dim: int,
        args: Optional[SimpleNamespace] = None,
    ) -> None:
        """Construct Gaussian state-difference predictions in the original observation space.

        Args:
            state_dim (int): Number of scalar state components or normalized image pixels.
            z_dim (int): Width of the latent sample.
            hidden_dim (int): Hidden width before the output decoder.
            args (Optional[SimpleNamespace]): Image shape and CNN device settings. Defaults
                to ``None`` for the vector decoder.

        Returns:
            None: Initializes mean and log-standard-deviation outputs.
        """
        super().__init__()
        self.is_image = (
            args is not None and isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        )
        self.mlp = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            TrainableImageDecoder(hidden_dim, (2, *args.state_shape), args)
            if self.is_image
            else nn.Linear(hidden_dim, 2 * state_dim),
        )
        self.non_linear = nn.Tanh()

    def forward(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Decode a Gaussian distribution over state differences in the original space.

        Args:
            z (Tensor): Latent samples with shape ``(B, z_dim)``.

        Returns:
            Tuple[Tensor, Tensor]: Means and standard deviations, each shaped
                ``(B, state_dim)``. Image outputs cover every normalized pixel change;
                tanh bounds the mean to [-1, 1], and exp makes the scale positive.
                The probabilistic model applies a minimum scale of 0.01.
        """
        y_param = self.mlp(z).reshape(z.shape[0], -1)
        y_mu, y_sigma = torch.chunk(y_param, 2, dim=-1)
        # Normalized image differences lie in [-1, 1]; retain the original
        # vector model's bounded-mean parameterization as well.
        y_mu = self.non_linear(y_mu)
        # The likelihood squares this scale. Clamping after exp cannot repair overflow.
        y_sigma = torch.exp(y_sigma.clamp(min=-5.0, max=5.0))

        return y_mu, y_sigma


class icesCvaeStatePredictor(nn.Module):
    """Conditional variational world model with global and action-masked local priors.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        baseline_net_global (Module): Neural-network module participating in the operation;
            target modules provide detached learning targets where used.
        baseline_net_local (Module): Neural-network module participating in the operation;
            target modules provide detached learning targets where used.
    """

    def __init__(
        self, args: SimpleNamespace, baseline_net_global: Module, baseline_net_local: Module
    ) -> None:
        """Initialize the configured dimensions, networks, and component state.

        Conditional variational world model with global and action-masked local priors.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            baseline_net_global (Module): Neural-network module participating in the operation;
                target modules provide detached learning targets where used.
            baseline_net_local (Module): Neural-network module participating in the operation;
                target modules provide detached learning targets where used.

        Returns:
            None: Initializes the instance in place.
        """
        super().__init__()

        z_dim = args.world_latent_dim
        hidden_dim = args.hidden_dim
        embedding_dim = args.world_action_embed_dim
        n_actions = args.n_actions
        n_agents = args.n_agents
        state_dim = int(np.prod(args.state_shape))

        self.baseline_net_global = baseline_net_global
        self.baseline_net_local = baseline_net_local

        self.x_dim = state_dim + embedding_dim * n_agents
        self.y_dim = state_dim

        self.prior_net_global = icesCvaeEncoder(
            state_dim=state_dim,
            embedding_dim=embedding_dim,
            n_agents=n_agents,
            n_actions=n_actions,
            z_dim=z_dim,
            hidden_dim=hidden_dim,
            args=args,
        )
        self.generation_net = icesCvaeDecoder(
            state_dim=state_dim, z_dim=z_dim, hidden_dim=hidden_dim, args=args
        )
        self.recognition_net_glboal = icesCvaeEncoder(
            state_dim=state_dim,
            embedding_dim=embedding_dim,
            n_agents=n_agents,
            n_actions=n_actions,
            z_dim=z_dim,
            hidden_dim=hidden_dim,
            args=args,
        )

        self.prior_net_local = icesCvaeEncoder(
            state_dim=state_dim,
            embedding_dim=embedding_dim,
            n_agents=n_agents,
            n_actions=n_actions,
            z_dim=z_dim,
            hidden_dim=hidden_dim,
            args=args,
        )
        self.recognition_net_local = icesCvaeEncoder(
            state_dim=state_dim,
            embedding_dim=embedding_dim,
            n_agents=n_agents,
            n_actions=n_actions,
            z_dim=z_dim,
            hidden_dim=hidden_dim,
            args=args,
        )

    @staticmethod
    def prior_parameters(
        s: Tensor, a: Tensor, baseline_net: Module, prior_net: Module
    ) -> Tuple[Tensor, Tensor]:
        """Compute the same latent prior for training and image reward inference.

        Args:
            s: Flattened current states, one row per transition.
            a: Joint actions, optionally hiding one agent with -1.
            baseline_net: Matching global or local baseline for the state change.
            prior_net: Encoder conditioned on that baseline estimate.

        Returns:
            Tuple[Tensor, Tensor]: Latent mean and positive standard deviation.
        """
        # The baseline has its own optimizer. Only the prior receives ELBO gradients.
        with torch.no_grad():
            prediction = baseline_net(s, a)
        mean, scale = prior_net(s, a, prediction)
        return mean, scale.clamp(min=0.01)

    def model(
        self,
        s: Tensor,
        a: Tensor,
        baseline_net: Module,
        prior_net: Module,
        latent_name: str,
        s_prime: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Define the conditional generative model and return prior and next-state Gaussian
        parameters.

        Args:
            s (Tensor): Current states [batch, state_dim].
            a (Tensor): Joint discrete actions [batch, agents]; masked local actions use the
                model's sentinel convention.
            baseline_net (Module): Deterministic next-state predictor evaluated without
                gradients here.
            prior_net (Module): Network predicting the latent Gaussian from state, actions, and
                the baseline estimate.
            latent_name (str): Pyro sample-site name distinguishing global and local latents.
            s_prime (Optional[Tensor]): Optional observed next states used for the training
                likelihood. The ELBO is scaled by batch size. Without observed next states, the
                decoder mean is recorded as a deterministic prediction. Defaults to ``None``.

        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor]: Latent prior mean/scale and decoded
                next-state mean/scale, preserving the input sample axis.
        """
        # register this pytorch module and all of its sub-modules with pyro
        pyro.module("generation_net", self)

        bs, _ = s.shape
        # normalize ELBO
        with pyro.poutine.scale(scale=1.0 / bs):
            with pyro.plate("data"):
                prior_mu, prior_sigma = self.prior_parameters(s, a, baseline_net, prior_net)
                zs = pyro.sample(latent_name, dist.Normal(prior_mu, prior_sigma).to_event(1))

                # the output y is generated from the distribution pθ(y|x, z)
                y_mu, y_sigma = self.generation_net(zs)
                # for numerical stability
                y_sigma = y_sigma.clamp(min=0.01)

                if s_prime is not None:
                    # Condition the next-state likelihood on observed training transitions.
                    pyro.sample("y", dist.Normal(y_mu, y_sigma).to_event(1), obs=s_prime)
                else:
                    # Without an observation, expose the predicted next-state mean.
                    # Intrinsic rewards use the prior parameters returned below.
                    pyro.deterministic("y", y_mu.detach())

            # return the y_mu and y_sigma so we can visualize it later
            return prior_mu, prior_sigma, y_mu, y_sigma

    def guide(
        self,
        s: Tensor,
        a: Tensor,
        baseline_net: Module,
        prior_net: Module,
        recognition_net: Module,
        latent_name: str,
        s_prime: Optional[Tensor] = None,
    ) -> None:
        """Define the variational latent distribution for Pyro inference.

        Use the recognition network when next states are observed; otherwise use the
        baseline-conditioned prior. Clamp Gaussian scales for numerical stability.

        Args:
            s (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            a (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            baseline_net (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            prior_net (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            recognition_net (Module): Neural-network module participating in the operation;
                target modules provide detached learning targets where used.
            latent_name (str): Pyro sample-site name identifying the latent random variable in
                the model and guide.
            s_prime (Optional[Tensor]): State, action, latent, or conditioning tensor consumed
                by the prediction model; leading dimensions identify samples. Defaults to
                ``None``.

        Returns:
            None: No value is returned.
        """
        bs, _ = s.shape
        # normalize ELBO
        with pyro.poutine.scale(scale=1.0 / bs):
            with pyro.plate("data"):
                if s_prime is not None:
                    # at training time, uses the variational distribution
                    # q(z|x,y) = normal(loc(x,y),scale(x,y))
                    mu, sigma = recognition_net(s, a, s_prime)
                else:
                    # at inference time, ys is not provided. In that case,
                    # the model uses the prior network
                    y_s_prime_hat = baseline_net(s, a)
                    mu, sigma = prior_net(s, a, y_s_prime_hat)

                # for numerical stability
                sigma = sigma.clamp(min=0.01)
                pyro.sample(latent_name, dist.Normal(mu, sigma).to_event(1))

    def model_global(
        self, s: Tensor, a: Tensor, s_prime: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Evaluate the global generative model with its own baseline, prior, and latent
        sample-site name.

        Args:
            s (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            a (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            s_prime (Optional[Tensor]): State, action, latent, or conditioning tensor consumed
                by the prediction model; leading dimensions identify samples. Defaults to
                ``None``.

        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor]: Latent prior mean/scale and decoded
                next-state mean/scale, preserving the input sample axis.
        """
        return self.model(
            s,
            a,
            baseline_net=self.baseline_net_global,
            prior_net=self.prior_net_global,
            latent_name="z_global",
            s_prime=s_prime,
        )

    def model_local(
        self, s: Tensor, a: Tensor, s_prime: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Evaluate the local generative model with its own baseline, prior, and latent sample-site
        name.

        Args:
            s (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            a (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            s_prime (Optional[Tensor]): State, action, latent, or conditioning tensor consumed
                by the prediction model; leading dimensions identify samples. Defaults to
                ``None``.

        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor]: Latent prior mean/scale and decoded
                next-state mean/scale, preserving the input sample axis.
        """
        return self.model(
            s,
            a,
            baseline_net=self.baseline_net_local,
            prior_net=self.prior_net_local,
            latent_name="z_local",
            s_prime=s_prime,
        )

    def guide_global(self, s: Tensor, a: Tensor, s_prime: Optional[Tensor] = None) -> None:
        """Evaluate the global variational guide with its matching prior and recognition networks.

        Args:
            s (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            a (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            s_prime (Optional[Tensor]): State, action, latent, or conditioning tensor consumed
                by the prediction model; leading dimensions identify samples. Defaults to
                ``None``.

        Returns:
            None: No value is returned.
        """
        self.guide(
            s,
            a,
            baseline_net=self.baseline_net_global,
            prior_net=self.prior_net_global,
            recognition_net=self.recognition_net_glboal,
            latent_name="z_global",
            s_prime=s_prime,
        )

    def guide_local(self, s: Tensor, a: Tensor, s_prime: Optional[Tensor] = None) -> None:
        """Evaluate the local variational guide with its matching prior and recognition networks.

        Args:
            s (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            a (Tensor): State, action, latent, or conditioning tensor consumed by the prediction
                model; leading dimensions identify samples.
            s_prime (Optional[Tensor]): State, action, latent, or conditioning tensor consumed
                by the prediction model; leading dimensions identify samples. Defaults to
                ``None``.

        Returns:
            None: No value is returned.
        """
        self.guide(
            s,
            a,
            baseline_net=self.baseline_net_local,
            prior_net=self.prior_net_local,
            recognition_net=self.recognition_net_local,
            latent_name="z_local",
            s_prime=s_prime,
        )
