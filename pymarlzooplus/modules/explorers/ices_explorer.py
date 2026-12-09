from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyro.infer import SVI, Trace_ELBO

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.utils.image_encoder_utils import (
    TrainableImageDecoder,
    TrainableImageEncoder,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer
    from pymarlzooplus.components.buffers.regular_buffer import ReplayBuffer
    from pymarlzooplus.utils.logger_utils import Logger


class icesExplorer:
    """ICES world-model trainer and intrinsic-reward provider shared by the runner and learner.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode. Accepted for interface compatibility; this implementation does not read
            it directly.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents. Accepted for interface compatibility; this
            implementation does not read it directly.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        episode_limit (int): Maximum number of environment transitions before the episode is
            truncated.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
    """

    def __init__(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        args: SimpleNamespace,
        episode_limit: int,
        logger: Logger,
    ) -> None:
        """Initialize the configured dimensions, networks, and component state.

        ICES world-model trainer and intrinsic-reward provider shared by the runner and learner.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode. Accepted for interface compatibility; this implementation does not read
                it directly.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents. Accepted for interface compatibility; this
                implementation does not read it directly.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            episode_limit (int): Maximum number of environment transitions before the episode is
                truncated.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.

        Returns:
            None: Initializes the instance in place.
        """
        self.args = args
        self.logger = logger
        self.episode_limit = episode_limit
        self.pred_s_len = args.world_prediction_horizon
        self._param_store_state = {"params": {}, "constraints": {}}

        self.world_bl_global = icesBaselineStatePredictor(args)
        self.world_bl_local = icesBaselineStatePredictor(args)
        self.world_model = icesCvaeStatePredictor(
            args,
            baseline_net_global=self.world_bl_global,
            baseline_net_local=self.world_bl_local,
        ).to(args.device)

        # Keep the optional CNN device separate from the MLP/learner device.
        for module in self.world_model.modules():
            if isinstance(module, (TrainableImageEncoder, TrainableImageDecoder)):
                module.to(self.args.device_cnn_modules)
        self._setup_optimizers()
        self.world_log_stats_t = -args.learner_log_interval - 1
        self.world_flag = True

    def _setup_optimizers(self) -> None:
        """Create deterministic-predictor optimizers and variational-inference optimizers for both
        world models.

        Returns:
            None: No value is returned.
        """
        args = self.args
        self.world_bl_optimizer_global = torch.optim.Adam(
            self.world_model.baseline_net_global.parameters(),
            lr=args.world_baseline_lr,
            eps=args.optim_eps,
            weight_decay=args.weight_decay,
        )
        self.world_bl_optimizer_local = torch.optim.Adam(
            self.world_model.baseline_net_local.parameters(),
            lr=args.world_baseline_lr,
            eps=args.optim_eps,
            weight_decay=args.weight_decay,
        )
        num_steps = args.t_max // self.episode_limit * self.pred_s_len
        lrd = args.world_lr_decay_factor ** (1 / num_steps)

        self.world_optimizer_global = pyro.optim.ClippedAdam(
            {
                "lr": args.world_lr,
                "betas": (0.95, 0.999),
                "lrd": lrd,
                "clip_norm": args.world_grad_clip,
            }
        )
        self.world_optimizer_local = pyro.optim.ClippedAdam(
            {
                "lr": args.world_lr,
                "betas": (0.95, 0.999),
                "lrd": lrd,
                "clip_norm": args.world_grad_clip,
            }
        )

        self.world_svi_global = SVI(
            self.world_model.model_global,
            self.world_model.guide_global,
            self.world_optimizer_global,
            loss=Trace_ELBO(),
        )
        self.world_svi_local = SVI(
            self.world_model.model_local,
            self.world_model.guide_local,
            self.world_optimizer_local,
            loss=Trace_ELBO(),
        )

    def train(self, buffer: Union[ReplayBuffer, PrioritizedReplayBuffer], t_env: int) -> None:
        """Sample replay to update the world models for the configured number of iterations.

        Prioritized buffers can supply episodes, but this auxiliary training does not update
        replay priorities; those belong to the policy learner.

        Args:
            buffer (Union[ReplayBuffer, PrioritizedReplayBuffer]): Episode replay store used to
                sample batches for the explorer's own training updates.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.

        Returns:
            None: No value is returned.
        """
        with pyro.get_param_store().scope(self._param_store_state):
            for _ in range(self.args.world_train_steps):
                episode_sample = buffer.sample(self.args.batch_size)
                if self.args.prioritized_buffer is True:
                    # Only policy training updates replay priorities.
                    _, episode_sample = episode_sample
                # Truncate batch to only filled timesteps
                max_ep_t = episode_sample.max_t_filled()
                episode_sample = episode_sample[:, :max_ep_t]
                if episode_sample.device != self.args.device:
                    episode_sample.to(self.args.device)
                self._train_world(episode_sample, t_env)

    def _train_world(self, batch: EpisodeBatch, t_env: int) -> None:
        """Fit global and action-masked local next-state models using valid replay transitions.

        Scope Pyro parameters to this explorer so multiple instances do not share variational
        state.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.

        Returns:
            None: No value is returned.
        """
        # update two model iteratively
        n_mini = self.pred_s_len
        idxes = np.arange(1, n_mini + 1)
        # ranom order of [1,2,...,n_mini]
        np.random.shuffle(idxes)

        # (bs, seq_len, s_dim)
        states = batch["state"]
        if states.ndim == 6:
            # Pixel states are represented in [0, 1], so their differences fit [-1, 1].
            states = states.flatten(start_dim=2) / 255.0
        s = states[:, :-1, :]
        # (bs, seq_len, n_agents)
        a = batch["actions"][:, :-1, :, 0].long()
        n_agents = a.shape[-1]

        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        if self.world_flag:
            (
                pred_bl_loss_global_log,
                world_bl_grad_norm_global_log,
                pred_loss_global_log,
                world_grad_norm_log,
            ) = (0, 0, 0, 0)

            for idx in idxes:
                s_prime = states[:, idx:, :]
                bs, seq_len_cut, _ = s_prime.shape
                s_ori = s[:, :seq_len_cut, :]
                s_diff = (s_prime - s_ori).reshape(bs * seq_len_cut, -1)
                s_ori = s_ori.reshape(bs * seq_len_cut, -1)
                a_all = a[:, :seq_len_cut, :].reshape(bs * seq_len_cut, -1)
                mask_sample = mask[:, :seq_len_cut, :].reshape(bs * seq_len_cut, -1)

                s_diff_pred = self.world_model.baseline_net_global(s_ori, a_all)
                pred_bl_loss_global = F.mse_loss(
                    s_diff.detach() * mask_sample, s_diff_pred * mask_sample
                )
                self.world_bl_optimizer_global.zero_grad()
                pred_bl_loss_global.backward()
                world_bl_grad_norm_global = nn.utils.clip_grad_norm_(
                    self.world_model.baseline_net_global.parameters(),
                    self.args.grad_norm_clip,
                )
                self.world_bl_optimizer_global.step()

                # learn prediction network
                world_grad_norm = self._get_grad_norm(self.world_model.parameters())
                pred_loss_global = self.world_svi_global.step(
                    s_ori * mask_sample,
                    (a_all * mask_sample).long(),
                    s_prime=s_diff.detach() * mask_sample,
                )

                pred_bl_loss_global_log += pred_bl_loss_global.item()
                world_bl_grad_norm_global_log += world_bl_grad_norm_global.item()
                pred_loss_global_log += pred_loss_global
                world_grad_norm_log += world_grad_norm

            if t_env - self.world_log_stats_t >= self.args.learner_log_interval:
                pred_bl_loss_global_log /= n_mini
                world_bl_grad_norm_global_log /= n_mini
                pred_loss_global_log /= n_mini
                world_grad_norm_log /= n_mini
                self.logger.log_stat("pred_bl_loss_global", pred_bl_loss_global_log, t_env)
                self.logger.log_stat(
                    "world_bl_grad_norm_global", world_bl_grad_norm_global_log, t_env
                )
                self.logger.log_stat("pred_loss_global", pred_loss_global_log, t_env)
                self.logger.log_stat("world_grad_norm", world_grad_norm_log, t_env)
                self.world_log_stats_t = t_env
        else:
            (
                pred_bl_loss_local_log,
                world_bl_grad_norm_local_log,
                pred_loss_local_log,
                world_grad_norm_log,
            ) = (0, 0, 0, 0)

            for idx in idxes:
                s_prime = states[:, idx:, :]
                bs, seq_len_cut, _ = s_prime.shape
                s_ori = s[:, :seq_len_cut, :]
                s_diff = (s_prime - s_ori).reshape(bs * seq_len_cut, -1)
                s_ori = s_ori.reshape(bs * seq_len_cut, -1)
                a_all = a[:, :seq_len_cut, :].reshape(bs * seq_len_cut, -1)
                mask_sample = mask[:, :seq_len_cut, :].reshape(bs * seq_len_cut, -1)
                a_masked = a_all.clone()
                a_mask = torch.ones_like(a_masked)
                one_pos = torch.randint(n_agents, (bs * seq_len_cut, 1)).to(self.args.device)
                a_mask.scatter_(1, index=one_pos, src=torch.zeros_like(a_mask))
                a_masked = ((a_masked + 1) * a_mask - 1).long()

                s_diff_pred = self.world_model.baseline_net_local(s_ori, a_masked)
                pred_bl_loss_local = F.mse_loss(
                    s_diff.detach() * mask_sample, s_diff_pred * mask_sample
                )
                self.world_bl_optimizer_local.zero_grad()
                pred_bl_loss_local.backward()
                world_bl_grad_norm_local = nn.utils.clip_grad_norm_(
                    self.world_model.baseline_net_local.parameters(),
                    self.args.grad_norm_clip,
                )
                self.world_bl_optimizer_local.step()

                # learn prediction network
                world_grad_norm = self._get_grad_norm(self.world_model.parameters())
                pred_loss_local = self.world_svi_local.step(
                    s_ori * mask_sample,
                    (a_masked * mask_sample).long(),
                    s_prime=s_diff.detach() * mask_sample,
                )

                pred_bl_loss_local_log += pred_bl_loss_local.item()
                world_bl_grad_norm_local_log += world_bl_grad_norm_local.item()
                pred_loss_local_log += pred_loss_local
                world_grad_norm_log += world_grad_norm

            if t_env - self.world_log_stats_t >= self.args.learner_log_interval:
                pred_bl_loss_local_log /= n_mini
                world_bl_grad_norm_local_log /= n_mini
                pred_loss_local_log /= n_mini
                world_grad_norm_log /= n_mini
                self.logger.log_stat("pred_bl_loss_local", pred_bl_loss_local_log, t_env)
                self.logger.log_stat(
                    "world_bl_grad_norm_local", world_bl_grad_norm_local_log, t_env
                )
                self.logger.log_stat("pred_loss_local", pred_loss_local_log, t_env)
                self.logger.log_stat("world_grad_norm", world_grad_norm_log, t_env)
                self.world_log_stats_t = t_env

        self.world_flag = not self.world_flag

    def get_intrinsic_rewards(self, batch: EpisodeBatch) -> Tensor:
        """Return [batch, transitions, agents] intrinsic rewards without updating world-model
        parameters.

        Compare the global latent prior with a local prior that hides the focal agent's action.
        Transform their Gaussian KL divergence with 1 - exp(-KL).

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.

        Returns:
            Tensor: Predicted features, intrinsic values/rewards, or latent samples with the
                sample axes retained; the final axis follows the corresponding model output.
        """
        actions = batch["actions"][:, :-1]
        bs, seq_len, n_agents, _ = actions.shape
        # (bs, seq_len, s_dim) -> (bs * seq_len, s_dim)
        states = batch["state"]
        if states.ndim == 6:
            states = states.flatten(start_dim=2) / 255.0
        s = states[:, :-1, :].reshape(bs * seq_len, -1)
        # (bs, seq_len, n_agents, 1) -> (bs * seq_len, n_agents)
        a_all = actions.reshape(bs * seq_len, n_agents).long()
        s_expand = (
            states[:, :-1, None, :]
            .expand(-1, -1, n_agents, -1)
            .reshape(bs * seq_len * n_agents, -1)
        )
        # (bs, seq_len, n_agents, n_agents)
        a_masked = actions[:, :, None, :, 0].expand(-1, -1, n_agents, -1)
        # Shift action IDs before masking, then shift back: the hidden focal action
        # becomes -1 while all other agents retain their original action IDs.
        a_masked = (a_masked + 1) * (1.0 - torch.eye(n_agents).to(self.args.device))[
            None, None, :, :
        ]
        a_masked = (a_masked - 1).long().reshape(bs * seq_len * n_agents, -1)

        with pyro.get_param_store().scope(self._param_store_state), torch.no_grad():
            global_mu, global_sigma, _, _ = self.world_model.model_global(s, a_all)
            local_mu, local_sigma, _, _ = self.world_model.model_local(s_expand, a_masked)
            global_mu = global_mu.reshape(bs * seq_len, 1, -1)
            global_sigma = global_sigma.reshape(bs * seq_len, 1, -1)
            local_mu = local_mu.reshape(bs * seq_len, n_agents, -1)
            local_sigma = local_sigma.reshape(bs * seq_len, n_agents, -1)
            div = self._kl_div(global_mu, global_sigma, local_mu, local_sigma)
            # Map nonnegative divergence to a bounded intrinsic-reward scale.
            div = 1.0 - torch.exp(-div)

            int_rewards = div.reshape(
                bs,
                seq_len,
                n_agents,
            )

        return int_rewards

    def _kl_div(self, p_mu: Tensor, p_sigma: Tensor, q_mu: Tensor, q_sigma: Tensor) -> Tensor:
        r"""Compute diagonal-Gaussian KL divergence from means and standard deviations, summed over
        latent features.

        .. math::

            D=\frac1d\sum_j\left[\log_2\frac{\sigma_{q,j}}{\sigma_{p,j}}+\frac{\sigma_{p,j}^2+(\mu_{p,j}-\mu_{q,j})^2}{2\sigma_{q,j}^2}-\frac12\right]

        This documents the implemented divergence score exactly: the logarithm uses base two and
        the feature reduction is a mean. It is not the standard natural-log Gaussian KL
        expression. Intrinsic reward subsequently applies 1 - exp(-D).

        Args:
            p_mu (Tensor): Mean or positive scale of the corresponding diagonal Gaussian latent
                distribution.
            p_sigma (Tensor): Mean or positive scale of the corresponding diagonal Gaussian
                latent distribution.
            q_mu (Tensor): Mean or positive scale of the corresponding diagonal Gaussian latent
                distribution.
            q_sigma (Tensor): Mean or positive scale of the corresponding diagonal Gaussian
                latent distribution.

        Returns:
            Tensor: Predicted features, intrinsic values/rewards, or latent samples with the
                sample axes retained; the final axis follows the corresponding model output.
        """

        div = (
            torch.log2(q_sigma)
            - torch.log2(p_sigma)
            + (p_sigma**2 + (p_mu - q_mu) ** 2) / (2 * q_sigma**2)
            - 0.5
        )
        div = div.mean(dim=-1)
        return div

    def _get_grad_norm(self, it: Iterable[Tensor]) -> float:
        """Return the Euclidean norm of gradients that are present in the parameter iterable.

        Args:
            it (Iterable[Tensor]): Model parameters whose gradients or target values are
                inspected or updated.

        Returns:
            float: the Euclidean norm of gradients that are present in the parameter iterable.
        """
        sum_grad = 0
        for x in it:
            if x.grad is None:
                continue
            sum_grad += x.grad.norm() ** 2
        return math.sqrt(sum_grad)

    def save_models(self, path: str) -> None:
        """Persist the explorer's model state and any associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        with pyro.get_param_store().scope(self._param_store_state):
            torch.save(
                {
                    "world_model": self.world_model.state_dict(),
                    "world_bl_optimizer_global": self.world_bl_optimizer_global.state_dict(),
                    "world_bl_optimizer_local": self.world_bl_optimizer_local.state_dict(),
                    "world_optimizer_global": self.world_optimizer_global.get_state(),
                    "world_optimizer_local": self.world_optimizer_local.get_state(),
                    "world_flag": self.world_flag,
                    "world_log_stats_t": self.world_log_stats_t,
                },
                f"{path}/ices_explorer.th",
            )

    def load_models(self, path: str) -> None:
        """Restore the explorer's saved model state and associated checkpoint data.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        checkpoint = torch.load(f"{path}/ices_explorer.th", map_location=self.args.device)
        self.world_model.load_state_dict(checkpoint["world_model"])
        self._param_store_state = {"params": {}, "constraints": {}}
        # Keep the optional CNN device separate from the MLP/learner device.
        for module in self.world_model.modules():
            if isinstance(module, (TrainableImageEncoder, TrainableImageDecoder)):
                module.to(self.args.device_cnn_modules)
        self._setup_optimizers()
        self.world_bl_optimizer_global.load_state_dict(checkpoint["world_bl_optimizer_global"])
        self.world_bl_optimizer_local.load_state_dict(checkpoint["world_bl_optimizer_local"])
        self.world_optimizer_global.set_state(checkpoint["world_optimizer_global"])
        self.world_optimizer_local.set_state(checkpoint["world_optimizer_local"])
        self.world_flag = checkpoint["world_flag"]
        self.world_log_stats_t = checkpoint["world_log_stats_t"]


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
            self.cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)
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
            self.cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)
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
        z_sigma = torch.exp(z_sigma)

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
        y_sigma = torch.exp(y_sigma)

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
                # Prior network uses the baseline predictions as initial guess.
                # This is the generative process with recurrent connection

                with torch.no_grad():
                    # this ensures the training process does not change the
                    # baseline network
                    y_s_prime_hat = baseline_net(s, a)

                # Sample the transition latent from the state/action-conditioned prior.
                prior_mu, prior_sigma = prior_net(s, a, y_s_prime_hat)
                # for numerical stability
                prior_sigma = prior_sigma.clamp(min=0.01)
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
