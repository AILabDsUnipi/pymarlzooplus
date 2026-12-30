from __future__ import annotations

import logging
import math
import sys
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pyro
import torch
import torch.nn.functional as F
from pyro.infer import SVI, Trace_ELBO

from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_actions,
    transition_mask,
)
from pymarlzooplus.components.optimizers import (
    OptimizerSettings,
    build_optimizer,
    validate_gradient_clipping,
)
from pymarlzooplus.modules.auxiliary import ices_models
from pymarlzooplus.utils.learning.checkpoint_utils import (
    apply_optimizer_settings,
    load_optimizer_state,
)
from pymarlzooplus.utils.media.image_encoder_utils import (
    TrainableImageDecoder,
    TrainableImageEncoder,
    restore_image_border,
)
from pymarlzooplus.utils.runtime.config_utils import (
    validate_ices_kl_mode,
    validate_ices_world_dimensions,
    validate_ices_world_schedule,
)
from pymarlzooplus.utils.torch_utils import clip_grad_norm, to_cuda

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

        The intrinsic KL mode affects only the reward calculation. Both modes use
        the same world models and checkpoint layout.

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

        Raises:
            AssertionError: Invalid KL mode, world-model dimensions or training schedule.
            ValueError: The clipping switch or an active gradient limit is invalid.
        """
        validate_gradient_clipping(args)
        validate_ices_kl_mode(args.intrinsic_kl_mode)
        validate_ices_world_dimensions(args)
        validate_ices_world_schedule(args)
        self._use_original_kl: bool = args.intrinsic_kl_mode == "original"
        self.args = args
        self.logger = logger
        self.episode_limit = episode_limit
        self.pred_s_len = args.world_prediction_horizon
        self._param_store_state = {"params": {}, "constraints": {}}

        self.world_bl_global = ices_models.icesBaselineStatePredictor(args)
        self.world_bl_local = ices_models.icesBaselineStatePredictor(args)
        self.world_model = to_cuda(
            ices_models.icesCvaeStatePredictor(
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
        # Record actual training times even in original mode so a resumed run
        # can switch schedules. Logging intervals can skip many optimizer steps.
        self._world_start_t: Optional[int] = None
        self._world_last_t: Dict[str, int] = {}
        # A checkpoint can precede both fits or fall between the first two.
        # An untrained branch has no reporting step. A negative step based on
        # the old interval could suppress its first report after a restart.
        self.world_log_stats_t: Dict[str, Optional[int]] = {"global": None, "local": None}
        self.world_flag = True

    def _setup_optimizers(self) -> None:
        """Create deterministic-predictor optimizers and variational-inference optimizers for both
        world models.

        In original mode, each ClippedAdam step multiplies the branch's learning
        rate by a constant before applying gradients. In env_steps mode we set
        the absolute rate at collection time and disable that multiplication.
        Baseline optimizers always use their separate fixed rate.
        Recreating optimizers clears any deferred state from a previous checkpoint.

        Returns:
            None: No value is returned.
        """
        args = self.args
        # Pyro creates a separate optimizer the first time each parameter is used.
        # Its public get_state() only exposes live optimizers, so retain deferred
        # entries by parameter name until the corresponding SVI step consumes them.
        self._pending_optimizers: Dict[str, Dict[str, Any]] = {"global": {}, "local": {}}
        baseline_settings = OptimizerSettings(
            lr=args.world_baseline_lr,
            eps=args.optim_eps,
            weight_decay=args.weight_decay,
        )
        self.world_bl_optimizer_global = build_optimizer(
            args.aux_optimizer,
            self.world_model.baseline_net_global.parameters(),
            baseline_settings,
        )
        self.world_bl_optimizer_local = build_optimizer(
            args.aux_optimizer,
            self.world_model.baseline_net_local.parameters(),
            baseline_settings,
        )
        lrd = 1.0
        if args.world_lr_decay_mode == "original":
            # LXXXXR/ICES estimates one update per horizon per full-length episode.
            # Each branch actually steps once per nonempty horizon on its own turn.
            # Parallel collection, replay warm-up and multiple learner calls can
            # therefore change how much the rate decays by t_max. The one-episode
            # floor also handles budgets shorter than the environment time limit.
            num_steps = max(1, args.t_max // self.episode_limit) * self.pred_s_len
            lrd = args.world_lr_decay_factor ** (1 / num_steps)

        # Pyro ClippedAdam clamps each gradient element to +/- clip_norm.
        # Infinite bounds leave gradients unchanged while retaining the same
        # optimizer, moment buffers and learning-rate decay. The restore path
        # also applies these settings to deferred slots before the first step.
        self._world_settings: Dict[str, Any] = {
            "lr": args.world_lr,
            "betas": (0.95, 0.999),
            "lrd": lrd,
            "clip_norm": args.world_grad_clip if args.use_grad_norm_clip else math.inf,
        }
        self.world_optimizer_global = pyro.optim.ClippedAdam(self._world_settings.copy())
        self.world_optimizer_local = pyro.optim.ClippedAdam(self._world_settings.copy())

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

    def _world_env_lr(self, t_env: int) -> float:
        """Evaluate the shared exponential schedule after replay warm-up.

        Args:
            t_env: Total training transitions collected across all environments.

        Returns:
            Absolute variational learning rate. The first valid update starts at
            world_lr. A collection reaching or crossing t_max always uses the
            final rate, even if warm-up consumed the entire budget.

        Raises:
            ValueError: A saved update time has no corresponding schedule origin.
        """
        start = self._world_start_t
        if start is None:
            raise ValueError("ICES world-model update lacks a schedule start time")
        if t_env >= self.args.t_max:
            progress = 1.0
        elif t_env <= start:
            progress = 0.0
        else:
            progress = (t_env - start) / (self.args.t_max - start)
        return self.args.world_lr * self.args.world_lr_decay_factor**progress

    def _set_world_env_lr(self, name: str, svi: SVI, t_env: int) -> None:
        """Set one branch's rate before its first valid horizon at this step.

        Args:
            name: Global or local branch selected for this replay sample.
            svi: Pyro inference object owning the branch's per-parameter optimizers.
            t_env: Collection time shared by all horizons and repeated learner calls.

        Returns:
            None. Changes only learning rates, preserving moments and step counts.
        """
        lr = self._world_env_lr(t_env)
        # Pyro creates an optimizer on first use of each parameter. A restored
        # group overrides its constructor defaults when SVI consumes the state,
        # so both the defaults and any still-pending groups need the current rate.
        svi.optim.pt_optim_args["lr"] = lr
        for optimizer in svi.optim.optim_objs.values():
            for group in optimizer.param_groups:
                group["lr"] = lr
        for state in self._pending_optimizers[name].values():
            for group in state["param_groups"]:
                group["lr"] = lr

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
                if self.args.prioritized_buffer:
                    # Only policy training updates replay priorities.
                    _, episode_sample = episode_sample
                # Truncate batch to only filled timesteps
                max_ep_t = episode_sample.max_t_filled()
                episode_sample = episode_sample[:, :max_ep_t]
                # Keep raw replay on its storage device. Moving an entire second
                # pixel batch to CUDA here would bypass the world-model frame limit.
                if episode_sample.device != self.args.device and episode_sample["state"].ndim != 6:
                    to_cuda(episode_sample, self.args.device)
                self._train_world(episode_sample, t_env)
                del episode_sample

    def _image_batch_rows(self, n_agents: int) -> int:
        """Convert the shared CNN frame budget to complete joint states per call.

        Args:
            n_agents: Number of image views in each joint state.

        Returns:
            Row limit for both world training and reward inference. The encoder
            validates cnn_microbatch_size. Zero leaves ordinary encoder calls
            unrestricted, so ICES supplies its own 32-frame limit for pixel decoding.
            A single joint state is indivisible even if its views exceed the budget.
        """
        frames = self.world_model.baseline_net_global.cnn.microbatch or 32
        return max(1, frames // n_agents)

    def _world_pair_inputs(
        self, states: Tensor, positions: Tensor, horizon: int
    ) -> Tuple[Tensor, Tensor]:
        """Gather the source and prediction target for one group of valid pairs.

        Args:
            states: Detached states on the replay device, shaped (B, T+1, D)
                for features or (B, T+1, agents, channels, height, width) for pixels.
            positions: Valid (episode, source time) indices of shape (rows, 2).
            horizon: Positive offset to the destination observation.

        Returns:
            Two floating-point matrices (rows, state_dim) on the learner device for
            the source and the destination minus source. Transfer compact bytes first,
            then restore padding and normalize only the selected frames. Subtracting
            before conversion would wrap negative uint8 changes.
        """
        episodes, times = positions.unbind(1)
        source = states[episodes, times]
        destination = states[episodes, times + horizon]
        if states.ndim == 6:
            source = to_cuda(source, self.args.device)
            destination = to_cuda(destination, self.args.device)
            size = self.args.state_shape[-2:]
            source = restore_image_border(source, size).flatten(start_dim=1) / 255.0
            destination = restore_image_border(destination, size).flatten(start_dim=1) / 255.0
        # Advanced indexing gave us a private destination. Reuse it for the
        # difference without allocating a third pixel matrix or changing replay.
        return source, destination.sub_(source)

    def _finish_world_svi(
        self,
        svi: SVI,
        source: Tensor,
        joint: Tensor,
        change: Tensor,
        log_now: bool,
    ) -> Tuple[float, float]:
        """Backpropagate the last chunk and step Pyro once for the whole horizon.

        Args:
            svi: Active global or local optimizer and variational objective.
            source: Final chunk of flattened source states (rows, state_dim).
            joint: Corresponding joint actions (rows, agents), with local masks applied.
            change: Observed state changes matching source.
            log_now: Measure the aggregate gradient before ClippedAdam runs.

        Returns:
            Weighted loss of the final chunk and the pre-clipping norm over the
            entire horizon (zero when logging is disabled). SVI clears its gradients.
        """
        squared: List[Tensor] = []

        def record_norm(parameter: Tensor, gradient: Tensor) -> None:
            """Record a parameter's squared norm before leaf gradient accumulation.

            Args:
                parameter: Leaf whose grad still contains the preceding microbatches.
                gradient: Incoming contribution of the final microbatch.

            Returns:
                None. Sum the contributions before squaring to retain cross terms.
            """
            total = gradient.detach()
            if parameter.grad is not None:
                total = total + parameter.grad.detach()
            squared.append(total.double().square().sum())

        handles = []
        try:
            if log_now:
                for parameter in self.world_model.parameters():
                    if parameter.requires_grad:
                        hook = partial(record_norm, parameter)
                        handles.append(parameter.register_hook(hook))
            loss = svi.step(source, joint, s_prime=change)
        finally:
            for handle in handles:
                handle.remove()
        return loss, sum(value.item() for value in squared) ** 0.5

    def _train_world(self, batch: EpisodeBatch, t_env: int) -> None:
        """Fit one alternating global or local model inside the caller's Pyro scope.

        Each horizon has two passes. Fit the deterministic baseline first, then
        condition the variational prior on that updated baseline. Both passes use
        the same valid pairs and masked joint actions. Only the compact indices
        and actions span a full image horizon. Vectors use one batch as before.

        Args:
            batch: Replay observations [batch, time, ...] and joint actions. A final
                observation can be a destination, including after a time limit.
            t_env: Collection step for the optional shared schedule and branch metrics.

        Returns:
            None. Update the baseline and conditional VAE once per nonempty horizon.
            Each branch reports its first valid fit and then uses its own last
            report step. Empty samples advance neither clock.
        """
        states = batch["state"].detach()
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
        last_report = self.world_log_stats_t[name]
        log_now = last_report is None or t_env - last_report >= self.args.learner_log_interval
        totals = np.zeros(4)
        updates = 0

        horizons = np.arange(1, min(self.pred_s_len, valid.size(1)) + 1)
        np.random.shuffle(horizons)
        for offset in horizons:
            horizon = int(offset)
            # Zero-filled rows still contribute a Gaussian likelihood. Select actual
            # transitions before either forward pass and never cross an episode end.
            positions = valid.unfold(1, horizon, 1).all(dim=-1).nonzero()
            count = len(positions)
            if not count:
                continue
            if updates == 0:
                # Empty samples cannot start decay. Global and local use the same
                # origin even when an odd world_train_steps separates their turns.
                if self._world_start_t is None:
                    self._world_start_t = t_env
                if self.args.world_lr_decay_mode == "env_steps":
                    self._set_world_env_lr(name, svi, t_env)
            joint = to_cuda(actions[positions[:, 0], positions[:, 1]], self.args.device)
            if not self.world_flag:
                # Sample the hidden agent once per pair, shared by both training passes.
                hidden = torch.randint(joint.size(1), (len(joint), 1), device=joint.device)
                joint.scatter_(1, hidden, -1)

            rows = self._image_batch_rows(joint.size(1)) if states.ndim == 6 else count
            starts = range(0, count, rows)

            # ----------------------- Deterministic baseline ----------------------- #
            # Each row contains the same number of pixels. Weight each mean by its
            # fraction of valid rows, including a short tail. Backpropagate immediately
            # so only gradients survive between chunks. Apply any limit once per horizon.
            optimizer.zero_grad()
            baseline_loss = 0.0
            for start in starts:
                part = slice(start, start + rows)
                source, change = self._world_pair_inputs(states, positions[part], horizon)
                loss = F.mse_loss(baseline(source, joint[part]), change) * (len(source) / count)
                loss.backward()
                if log_now:
                    baseline_loss += loss.item()
            norm = clip_grad_norm(
                baseline.parameters(),
                self.args.grad_norm_clip,
                enabled=self.args.use_grad_norm_clip,
                collect_stats=log_now,
            )
            optimizer.step()
            optimizer.zero_grad()
            # --------------------- End Deterministic baseline --------------------- #

            # ------------------------ Variational world model ------------------------ #
            # Both model and guide scale their log probabilities by 1 / chunk_size.
            # The outer scale makes every pair contribute 1 / count to the ELBO.
            # Splitting the guide's sampling calls can change the random draws
            # for a given seed. The distribution and objective stay the same.
            # All chunks visit the same Pyro parameters. Accumulate their gradients
            # with Trace_ELBO, leaving SVI.step to add the final contribution, apply
            # ClippedAdam and advance the original schedule once per horizon.
            variational_loss = 0.0
            try:
                for start in starts:
                    part = slice(start, start + rows)
                    # A single batch can reuse the baseline inputs. For larger batches,
                    # gather the pairs again instead of caching normalized images.
                    if count > rows:
                        source, change = self._world_pair_inputs(states, positions[part], horizon)
                    with pyro.poutine.scale(scale=len(source) / count):
                        if start + rows < count:
                            variational_loss += svi.loss_and_grads(
                                svi.model, svi.guide, source, joint[part], s_prime=change
                            )
                            continue
                        last_loss, grad_norm = self._finish_world_svi(
                            svi, source, joint[part], change, log_now
                        )
                        variational_loss += last_loss
            except Exception:
                # A failed partial update must not leak gradients into the next call.
                self.world_model.zero_grad(set_to_none=True)
                raise
            # ---------------------- End Variational world model ---------------------- #
            pending = self._pending_optimizers[name]
            if pending:
                # Only release entries that this branch can now export itself.
                for parameter_name in svi.optim.get_state():
                    pending.pop(parameter_name, None)
            if log_now:
                totals += [baseline_loss, norm.item(), variational_loss, grad_norm]
            updates += 1

        if updates:
            self._world_last_t[name] = t_env
        if log_now and updates:
            metrics = ("pred_bl_loss", "world_bl_grad_norm", "pred_loss", "world_grad_norm")
            for metric, value in zip(metrics, totals / updates):
                self.logger.log_stat(f"{metric}_{name}", float(value), t_env)
            # All parameters of this branch step together. Read the actual rate
            # after the final horizon, including ClippedAdam's own multiplication.
            if svi.optim.optim_objs:
                active = next(iter(svi.optim.optim_objs.values()))
                self.logger.log_stat(f"world_lr_{name}", active.param_groups[0]["lr"], t_env)
            self.world_log_stats_t[name] = t_env
        self.world_flag = not self.world_flag

    def get_intrinsic_rewards(self, batch: EpisodeBatch) -> Tensor:
        """Compare full and masked action priors without updating world-model parameters.

        Hide the focal agent's action in the local prior. Average the configured
        score over latent features before applying the bounded exponential transform.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.

        Returns:
            Tensor: Detached rewards shaped (batch, transitions, agents). The original
                formula can produce negative rewards. Standard KL gives rewards in [0, 1].
                Observation-only and padded positions are zero for either input layout.
        """
        states = batch["state"]
        mask = transition_mask(batch)
        if states.ndim == 6:
            # The image path selects real rows before it embeds any action.
            return self._image_intrinsic_rewards(states, batch["actions"][:, :-1], mask)
        # Vector priors embed every row, including unused observation-only slots.
        # The -1 below is reserved for hiding one focal action in the local prior.
        actions = transition_actions(batch, mask)
        bs, seq_len, n_agents, _ = actions.shape
        s = states[:, :-1, :].reshape(bs * seq_len, -1)
        # (bs, seq_len, n_agents, 1) -> (bs * seq_len, n_agents)
        a_all = actions.reshape(bs * seq_len, n_agents).long()
        s_expand = (
            states[:, :-1, None, :]
            .expand(-1, -1, n_agents, -1)
            .reshape(bs * seq_len * n_agents, -1)
        )
        # Each local prior sees a copy of the joint action with only its focal
        # agent hidden. Clone the expanded rows before writing the diagonal so
        # neither other local priors nor the global actions share those writes.
        a_masked = a_all[:, None, :].expand(-1, n_agents, -1).clone()
        a_masked.diagonal(dim1=1, dim2=2).fill_(-1)
        a_masked = a_masked.reshape(bs * seq_len * n_agents, n_agents)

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
            score = self._kl_div(global_mu, global_sigma, local_mu, local_sigma)
        rewards = self._reward_from_score(score).reshape(bs, seq_len, n_agents)
        return rewards.masked_fill(mask == 0, 0.0)

    @torch.no_grad()
    def _image_intrinsic_rewards(self, states: Tensor, actions: Tensor, mask: Tensor) -> Tensor:
        """Score valid image transitions using bounded batches of latent priors.

        Args:
            states: Pixel frames shaped (batch, time, agents, channels, height, width).
            actions: Joint action IDs excluding the final bootstrap observation.
            mask: Valid transitions shaped (batch, transitions, 1).

        Returns:
            Tensor: One reward per transition and agent, zero on padding.
        """
        model = self.world_model
        n_agents = actions.size(2)
        rewards = states.new_zeros(actions.shape[:3], dtype=torch.float32)
        rows = self._image_batch_rows(n_agents)
        positions = mask.squeeze(-1).nonzero()
        for start in range(0, len(positions), rows):
            episodes, times = positions[start : start + rows].unbind(1)
            pixels = restore_image_border(states[episodes, times], self.args.state_shape[-2:])
            source = pixels.flatten(start_dim=1) / 255.0
            joint = actions[episodes, times, :, 0].long()
            full = model.prior_parameters(
                source, joint, model.baseline_net_global, model.prior_net_global
            )
            # Reuse the joint images for each focal agent. The KL needs neither
            # sampled latents nor decoded next-state distributions.
            for agent in range(n_agents):
                masked = joint.clone()
                masked[:, agent] = -1
                local = model.prior_parameters(
                    source, masked, model.baseline_net_local, model.prior_net_local
                )
                rewards[episodes, times, agent] = self._reward_from_score(
                    self._kl_div(*full, *local)
                )
        return rewards

    def _reward_from_score(self, score: Tensor) -> Tensor:
        """Apply the configured influence reward transformation.

        Args:
            score: Latent divergence for each transition and focal agent.

        Returns:
            Tensor: Intrinsic rewards with the input shape.
        """
        if self._use_original_kl:
            # Preserve the authors' operation order, including negative scores.
            return 1.0 - torch.exp(-score)
        # Avoid cancellation when the two priors are nearly identical.
        return -torch.expm1(-score)

    def _kl_div(self, p_mu: Tensor, p_sigma: Tensor, q_mu: Tensor, q_sigma: Tensor) -> Tensor:
        """Average the configured full-to-local influence score over latent features.

        Args:
            p_mu: Full-action prior means with the latent features last.
            p_sigma: Positive standard deviations aligned with p_mu.
            q_mu: Local means for one or more focal agents, broadcastable with p_mu.
            q_sigma: Positive standard deviations aligned with q_mu.

        Returns:
            Tensor: Mean score over the last axis for each transition and focal agent.
                Only the standard mode is a nonnegative Gaussian KL in nats.
        """
        if self._use_original_kl:
            # LXXXXR/ICES uses log2 only for the scale term in both SMAC and GRF
            # (src/utils/helper_func.py). Clamping would change the published code's rewards.
            div = (
                torch.log2(q_sigma)
                - torch.log2(p_sigma)
                + (p_sigma.square() + (p_mu - q_mu).square()) / (2 * q_sigma.square())
                - 0.5
            )
            return div.mean(dim=-1)

        # Standard Gaussian KL in nats, with a roundoff guard at zero.
        log_ratio = p_sigma.log() - q_sigma.log()
        mean_offset = (p_mu - q_mu) / q_sigma
        div = 0.5 * (torch.expm1(2 * log_ratio) - 2 * log_ratio + mean_offset.square())
        return div.mean(dim=-1).clamp_min(0.0)

    def save_models(self, path: str) -> None:
        """Save world models, schedule timestamps and live or deferred Pyro states.

        Args:
            path: Directory for the explorer checkpoint.

        Returns:
            None. Saving before the first resumed update preserves every parameter's
            optimizer moments without forcing a training step. The two report
            steps remain independent of the decay origin and latest update steps.
        """
        with pyro.get_param_store().scope(self._param_store_state):
            torch.save(
                {
                    "world_model": self.world_model.state_dict(),
                    "world_bl_optimizer_global": self.world_bl_optimizer_global.state_dict(),
                    "world_bl_optimizer_local": self.world_bl_optimizer_local.state_dict(),
                    "world_optimizer_global": {
                        **self._pending_optimizers["global"],
                        **self.world_optimizer_global.get_state(),
                    },
                    "world_optimizer_local": {
                        **self._pending_optimizers["local"],
                        **self.world_optimizer_local.get_state(),
                    },
                    "world_flag": self.world_flag,
                    "world_log_stats_t": self.world_log_stats_t,
                    "world_start_t": self._world_start_t,
                    "world_last_t": self._world_last_t,
                },
                f"{path}/ices_explorer.th",
            )

    def _restore_world_optimizers(
        self,
        branch: str,
        baseline: torch.optim.Optimizer,
        checkpoint: Dict[str, Any],
    ) -> None:
        """Resume one baseline and prepare its deferred Pyro optimizer groups.

        Args:
            branch: Global or local branch selected by the alternating training loop.
            baseline: Live fixed-rate optimizer for this branch.
            checkpoint: Loaded world-model file containing the two baseline state
                dictionaries and the per-parameter ClippedAdam states.

        Returns:
            None. Restores baseline history and updates the pending groups in memory
            before either a resave or the first variational step.
        """
        load_optimizer_state(
            baseline,
            checkpoint["world_bl_optimizer_" + branch],
            f"ICES {branch} baseline",
        )
        pending = checkpoint["world_optimizer_" + branch]
        # Each valid horizon pairs one baseline fit with one SVI step. ClippedAdam
        # decays even when a particular parameter has no gradient, so individual
        # Pyro moment counters can be absent or smaller than the branch's count.
        steps = max((int(slot["step"]) for slot in baseline.state.values()), default=0)
        settings = self._world_settings.copy()
        if self.args.world_lr_decay_mode == "original":
            settings["lr"] *= settings["lrd"] ** steps
        elif branch in self._world_last_t:
            # Recompute at the last actual update for an immediate resave, using
            # the current budget and factor. On first use the next collection's
            # rate replaces this one before Pyro consumes the saved moments.
            settings["lr"] = self._world_env_lr(self._world_last_t[branch])
        changes = set()
        for state in pending.values():
            for group in state["param_groups"]:
                # Preserve the exact saved rate on an unchanged schedule. Repeated
                # multiplication can differ from exponentiation by rounding alone.
                active = settings.copy()
                if math.isclose(group["lr"], active["lr"], rel_tol=steps * sys.float_info.epsilon):
                    active["lr"] = group["lr"]
                changes.update(apply_optimizer_settings(group, active))
        if changes:
            logging.getLogger(__name__).warning(
                "Restored ICES %s world optimizers after %d updates (%s)",
                branch,
                steps,
                ", ".join(sorted(changes)),
            )
        self._pending_optimizers[branch] = pending

    @staticmethod
    def _validate_world_clocks(checkpoint: Dict[str, Any]) -> None:
        """Check world-model timing before installing weights or optimizer states.

        Args:
            checkpoint: ICES explorer state containing the shared first update,
                per-branch fit and report steps, and deferred Pyro optimizers.

        Returns:
            None. An unused branch has no optimizer history or update timestamp,
            and an explicit None for its last report. Repeated fits at a single
            environment step are valid.

        Raises:
            ValueError: Saved clocks are missing or disagree with the fitted branches.
        """
        required = {
            "world_start_t",
            "world_last_t",
            "world_log_stats_t",
            "world_flag",
            "world_optimizer_global",
            "world_optimizer_local",
        }
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError("Missing ICES world-model clocks")
        start = checkpoint["world_start_t"]
        updates = checkpoint["world_last_t"]
        reports = checkpoint["world_log_stats_t"]
        branches = {"global", "local"}
        if (
            type(checkpoint["world_flag"]) is not bool
            or not isinstance(updates, dict)
            or not branches.issuperset(updates)
            or not isinstance(reports, dict)
            or reports.keys() != branches
            or (start is not None) != bool(updates)
            or (start is not None and (type(start) is not int or start < 0))
        ):
            raise ValueError("Invalid ICES world-model clocks")

        # The first valid fit starts decay and always logs. Later updates may
        # outnumber reports, so neither optimizer counts nor the last log can
        # reconstruct a missing environment timestamp when switching decay modes.
        for branch in branches:
            report = reports[branch]
            if bool(checkpoint["world_optimizer_" + branch]) != (branch in updates):
                raise ValueError(f"Inconsistent ICES {branch} world-model update clock")
            if branch not in updates:
                if report is not None:
                    raise ValueError(f"Unexpected ICES {branch} world-model report")
                continue
            last = updates[branch]
            if type(last) is not int or type(report) is not int or not start <= report <= last:
                raise ValueError(f"Invalid ICES {branch} world-model reporting clock")

    def load_models(self, path: str) -> None:
        """Restore both world models and their alternating update schedule.

        Args:
            path: Directory containing the explorer checkpoint.

        Returns:
            None. Baselines use current fixed settings. The global and local Pyro
            optimizers use their completed horizon counts in original mode or
            the shared warm-up origin and their last update times in env_steps mode.
            Both consume the restored moments on first use. Untrained branches
            still report on their first fit if the logging interval changes.

        Raises:
            ValueError: World-model update or reporting times are missing or inconsistent.
        """
        checkpoint = torch.load(f"{path}/ices_explorer.th", map_location=self.args.device)
        self._validate_world_clocks(checkpoint)
        self.world_model.load_state_dict(checkpoint["world_model"])
        self._param_store_state = {"params": {}, "constraints": {}}
        # Keep the optional CNN device separate from the MLP/learner device.
        for module in self.world_model.modules():
            if isinstance(module, (TrainableImageEncoder, TrainableImageDecoder)):
                to_cuda(module, self.args.device_cnn_modules)
        self._setup_optimizers()
        self._world_start_t = checkpoint["world_start_t"]
        self._world_last_t = checkpoint["world_last_t"]
        self._restore_world_optimizers("global", self.world_bl_optimizer_global, checkpoint)
        self._restore_world_optimizers("local", self.world_bl_optimizer_local, checkpoint)
        self.world_optimizer_global.set_state(self._pending_optimizers["global"])
        self.world_optimizer_local.set_state(self._pending_optimizers["local"])
        self.world_flag = checkpoint["world_flag"]
        self.world_log_stats_t = checkpoint["world_log_stats_t"]
