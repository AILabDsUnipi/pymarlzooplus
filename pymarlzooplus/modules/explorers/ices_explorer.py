from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Union

import numpy as np
import pyro
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyro.infer import SVI, Trace_ELBO

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.modules.auxiliary.ices_models import (
    icesBaselineStatePredictor as icesBaselineStatePredictor,
)
from pymarlzooplus.modules.auxiliary.ices_models import (
    icesCvaeDecoder as icesCvaeDecoder,
)
from pymarlzooplus.modules.auxiliary.ices_models import (
    icesCvaeEncoder as icesCvaeEncoder,
)
from pymarlzooplus.modules.auxiliary.ices_models import (
    icesCvaeStatePredictor as icesCvaeStatePredictor,
)
from pymarlzooplus.utils.image_encoder_utils import (
    TrainableImageDecoder,
    TrainableImageEncoder,
)
from pymarlzooplus.utils.torch_utils import get_grad_norm, to_cuda

if TYPE_CHECKING:
    from torch import Tensor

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
        self.world_model = to_cuda(
            icesCvaeStatePredictor(
                args,
                baseline_net_global=self.world_bl_global,
                baseline_net_local=self.world_bl_local,
            ),
            args.device,
        )

        # Keep the optional CNN device separate from the MLP/learner device.
        for module in self.world_model.modules():
            if isinstance(module, (TrainableImageEncoder, TrainableImageDecoder)):
                to_cuda(module, self.args.device_cnn_modules)
        self._setup_optimizers()
        self.world_log_stats_t = -args.learner_log_interval - 1
        self.world_flag = True

    def _setup_optimizers(self) -> None:
        """Create deterministic-predictor optimizers and variational-inference optimizers for both
        world models.

        The per-update decay reaches ``world_lr_decay_factor`` over the planned
        episode count times the prediction horizon. Collection completes at least
        one episode even when ``t_max`` is shorter than its limit, so the count is
        floored at one before taking the reciprocal. Longer runs retain their
        original schedule. Baseline optimizers use their separate fixed rate.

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
        # Collection completes at least one episode, including when t_max is shorter
        # than the environment's limit. Keep the existing schedule for longer runs.
        num_steps = max(1, args.t_max // self.episode_limit) * self.pred_s_len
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
                    to_cuda(episode_sample, self.args.device)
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
                # The horizon idx pairs s_t with s_(t+idx); state differences are
                # (B*T_cut, S) and the mask broadcasts from (B*T_cut, 1). MSE
                # retains its default mean over all entries, including zeroed padding.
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
                world_grad_norm = get_grad_norm(self.world_model.parameters()).item()
                # SVI optimizes the CVAE negative ELBO (reconstruction and latent
                # regularization); the deterministic baseline has its own optimizer.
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
                one_pos = to_cuda(torch.randint(n_agents, (bs * seq_len_cut, 1)), self.args.device)
                a_mask.scatter_(1, index=one_pos, src=torch.zeros_like(a_mask))
                # Hide one randomly selected action per transition using sentinel -1.
                # The local model must predict the state change without that action;
                # the global model above conditions on the full joint action.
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
                world_grad_norm = get_grad_norm(self.world_model.parameters()).item()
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
        a_masked = (a_masked + 1) * (1.0 - to_cuda(torch.eye(n_agents), self.args.device))[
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
            # Broadcast the full-action Gaussian (B*T, 1, Z) against N
            # leave-one-action-out Gaussians (B*T, N, Z). Reducing Z produces
            # one influence score per transition and focal agent, (B*T, N).
            div = self._kl_div(global_mu, global_sigma, local_mu, local_sigma)
            # Preserve the implemented 1-exp(-score) reward transform. The
            # base-two score below is not guaranteed nonnegative like a KL.
            div = 1.0 - torch.exp(-div)

            int_rewards = div.reshape(
                bs,
                seq_len,
                n_agents,
            )

        return int_rewards

    def _kl_div(self, p_mu: Tensor, p_sigma: Tensor, q_mu: Tensor, q_sigma: Tensor) -> Tensor:
        r"""Compute the ICES Gaussian influence score, averaged over latent features.

        .. math::

            D=\frac1d\sum_j\left[\log_2\frac{\sigma_{q,j}}{\sigma_{p,j}}+\frac{\sigma_{p,j}^2+(\mu_{p,j}-\mu_{q,j})^2}{2\sigma_{q,j}^2}-\frac12\right]

        This documents the implemented divergence score exactly: the logarithm uses base two and
        the feature reduction is a mean. It is not the standard natural-log Gaussian KL
        expression. Intrinsic reward subsequently applies 1 - exp(-D).

        Args:
            p_mu (Tensor): Full-action latent means, shape ``(B*T, 1, Z)``.
            p_sigma (Tensor): Positive full-action standard deviations, same shape.
            q_mu (Tensor): Leave-one-action-out means, shape ``(B*T, N, Z)``.
            q_sigma (Tensor): Positive local standard deviations, same shape as q_mu.

        Returns:
            Tensor: Influence scores of shape ``(B*T, N)``. The logarithm
            convention differs from a standard KL, so scores can be negative.
        """

        div = (
            torch.log2(q_sigma)
            - torch.log2(p_sigma)
            + (p_sigma**2 + (p_mu - q_mu) ** 2) / (2 * q_sigma**2)
            - 0.5
        )
        # Average the Z latent contributions rather than summing them, keeping
        # the score scale independent of the number of latent features.
        div = div.mean(dim=-1)
        return div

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
                to_cuda(module, self.args.device_cnn_modules)
        self._setup_optimizers()
        self.world_bl_optimizer_global.load_state_dict(checkpoint["world_bl_optimizer_global"])
        self.world_bl_optimizer_local.load_state_dict(checkpoint["world_bl_optimizer_local"])
        self.world_optimizer_global.set_state(checkpoint["world_optimizer_global"])
        self.world_optimizer_local.set_state(checkpoint["world_optimizer_local"])
        self.world_flag = checkpoint["world_flag"]
        self.world_log_stats_t = checkpoint["world_log_stats_t"]
