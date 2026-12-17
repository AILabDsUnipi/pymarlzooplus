from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Union

import numpy as np
import pyro
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyro.infer import SVI, Trace_ELBO

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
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
    restore_image_border,
)
from pymarlzooplus.utils.torch_utils import to_cuda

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
        self.world_log_stats_t: Dict[str, int] = {
            "global": -args.learner_log_interval - 1,
            "local": -args.learner_log_interval - 1,
        }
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
        """Fit one alternating global or local model inside the caller's Pyro scope.

        Args:
            batch: Replay observations [batch, time, ...] and joint actions. A final
                observation can be a destination, including after a time limit.
            t_env: Collection step for independent global and local metric intervals.

        Returns:
            None: Update the baseline and conditional VAE once per nonempty horizon.
        """
        states = batch["state"].detach()
        if states.ndim == 6:
            # The auxiliary target predicts the full padded frame.
            states = restore_image_border(states, self.args.state_shape[-2:])
            states = states.flatten(start_dim=2) / 255.0
        actions = batch["actions"][:, :-1, :, 0].long()
        valid = transition_mask(batch).squeeze(-1).bool()
        if self.world_flag:
            name = "global"
            baseline = self.world_model.baseline_net_global
            optimizer = self.world_bl_optimizer_global
            svi = self.world_svi_global
        else:
            name = "local"
            baseline = self.world_model.baseline_net_local
            optimizer = self.world_bl_optimizer_local
            svi = self.world_svi_local
        log_now = t_env - self.world_log_stats_t[name] >= self.args.learner_log_interval
        totals = np.zeros(4)
        updates = 0

        squared: List[Tensor] = []

        def record_norm(gradient: Tensor) -> None:
            """Accumulate the squared L2 norm without retaining the autograd graph.

            Args:
                gradient: One world-model parameter gradient, on its own device.

            Returns:
                None: Leave the optimizer gradient unchanged.
            """
            squared.append(gradient.detach().double().square().sum())

        horizons = np.arange(1, min(self.pred_s_len, valid.size(1)) + 1)
        np.random.shuffle(horizons)
        for offset in horizons:
            horizon = int(offset)
            # Zero-filled rows still contribute a Gaussian likelihood. Select actual
            # transitions before either forward pass and never cross an episode end.
            pairs = valid.unfold(1, horizon, 1).all(dim=-1)
            if not pairs.any():
                continue
            source = states[:, :-horizon][pairs]
            change = states[:, horizon:][pairs] - source
            joint = actions[:, : pairs.size(1)][pairs]
            if not self.world_flag:
                # The local predictor hides exactly one agent using the -1 embedding.
                hidden = torch.randint(joint.size(1), (len(joint), 1), device=joint.device)
                joint.scatter_(1, hidden, -1)

            loss = F.mse_loss(baseline(source, joint), change)
            optimizer.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(baseline.parameters(), self.args.grad_norm_clip)
            optimizer.step()
            optimizer.zero_grad()

            # SVI clears its gradients before returning. Measure only this backward pass
            # and release temporary hooks even if Pyro raises during optimization.
            squared.clear()
            handles = []
            if log_now:
                for parameter in self.world_model.parameters():
                    if parameter.requires_grad:
                        handles.append(parameter.register_hook(record_norm))
            try:
                variational_loss = svi.step(source, joint, s_prime=change)
            finally:
                for handle in handles:
                    handle.remove()
            if log_now:
                grad_norm = sum(value.item() for value in squared) ** 0.5
                totals += [loss.item(), norm.item(), variational_loss, grad_norm]
            updates += 1

        if log_now and updates:
            metrics = ("pred_bl_loss", "world_bl_grad_norm", "pred_loss", "world_grad_norm")
            for metric, value in zip(metrics, totals / updates):
                self.logger.log_stat(f"{metric}_{name}", float(value), t_env)
            self.world_log_stats_t[name] = t_env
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
            # The auxiliary target predicts the full padded frame.
            states = restore_image_border(states, self.args.state_shape[-2:])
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
