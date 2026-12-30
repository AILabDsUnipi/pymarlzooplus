from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch as th

from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_mask,
)
from pymarlzooplus.components.data_processing.normalization import PopArt, make_value_normalizer
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import load_states
from pymarlzooplus.utils.learning.learner_utils import log_minibatch_stats
from pymarlzooplus.utils.learning.rl_utils import gae_returns, standardize_advantages
from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames
from pymarlzooplus.utils.runtime.config_utils import (
    validate_policy_loss_weights,
    validate_ppo_epochs,
    validate_ppo_minibatches,
    validate_ppo_value_loss,
)
from pymarlzooplus.utils.torch_utils import (
    clip_grad_norm,
    huber_loss,
    preserve_optimizer_bindings,
    to_cuda,
)

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


def _ppo_rows(
    field: Tensor,
    episodes: Tensor,
    times: Tensor,
    cnn_microbatch_size: int,
) -> Union[Tensor, IndexedFrames]:
    """Select whole teams for PPO without copying a rollout of raw images.

    Args:
        field: Observation or state tensor with episode and time axes. Raw
            image fields have shape (episodes, time, agents, C, H, W).
        episodes: One episode index per valid decision on the rollout device.
        times: Matching time indices in the order used for actions and returns.
        cnn_microbatch_size: Existing CNN frame limit. Zero keeps dense selection.

    Returns:
        Dense rows or replay coordinates with leading axes (rows, 1, agents).
        Indexed pixels must remain unchanged through the last PPO backward pass.
    """
    if not cnn_microbatch_size or field.ndim != 6:
        return field[episodes, times].unsqueeze(1)

    # Advanced indexing here would keep every valid frame alive across epochs.
    # Shuffling would allocate another pixel batch. Only reorder coordinates,
    # keeping agents together until each CNN splits its own frame requests.
    agents = th.arange(field.shape[2], device=field.device)
    coords = th.broadcast_tensors(episodes[:, None], times[:, None], agents)
    return IndexedFrames(field, th.stack(coords, dim=-1).unsqueeze(1))


class matLearner:
    """MAT PPO training using recorded behavior log probabilities, values, and generalized
    advantages.

    Args:
        mac (Union[basicController, nonSharedController, maddpgController]): Controller
            providing the policy network and recurrent-state/action-selection interface.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    supports_per = False

    def __init__(
        self,
        mac: Union[basicController, nonSharedController, maddpgController],
        scheme: Dict[str, Dict[str, Any]],
        logger: Logger,
        args: SimpleNamespace,
    ) -> None:
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        The runner and learner share the live controller. MAT-Dec and CommFormer
        each use one critic and, when enabled, one set of running return statistics.

        Args:
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Invalid normalization, loss or minibatch settings.
            ValueError: The PPO epoch count or optimizer settings are invalid.
        """
        validate_ppo_epochs(args.ppo_epochs)
        validate_ppo_minibatches(args)
        validate_ppo_value_loss(args)
        validate_policy_loss_weights(args)
        self.args = args
        self.logger = logger
        self.num_agents = args.n_agents

        self.training_steps = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        # Actor-Critic
        self.mac = mac
        self.critic = critic_registry[args.critic_type](scheme, args)
        self.mac.agent.critic = self.critic
        # CommFormer reserves graph scores for its separate edge optimizer.
        # Both MAT and CommFormer expose their policy/value optimization group.
        self.actor_critic_params = list(self.mac.agent.model_parameters())
        self.optimizer = learner_optimizer(args, self.actor_critic_params)
        self.lr = self.optimizer.defaults["lr"]
        self.weight_decay = self.optimizer.defaults["weight_decay"]
        self.optim_eps = self.optimizer.defaults["eps"]
        self.prep_rollout()

        # Hyperparameters
        self.eps_clip = args.ppo_clip_epsilon
        self.epochs = args.ppo_epochs
        self.num_mini_batch = args.ppo_num_minibatches
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.grad_norm_clip = args.grad_norm_clip
        self.huber_delta = args.huber_delta
        self.use_max_grad_norm = args.use_grad_norm_clip
        self.use_clipped_value_loss = args.use_clipped_value_loss
        self.use_huber_loss = args.use_huber_loss
        self.gamma = args.gamma
        self.gae_lambda = args.gae_lambda

        self.device = "cuda" if args.use_cuda else "cpu"
        self.mac.agent.device = self.device

        self.value_normalizer = make_value_normalizer(args, self.device)

        assert args.standardise_rewards is False, (
            f"'args.standardise_rewards': {args.standardise_rewards}"
        )
        assert args.standardise_returns is False, (
            f"'args.standardise_rewards': {args.standardise_returns}"
        )
        assert args.obs_last_action is False, f"'args.obs_last_action': {args.obs_last_action}"

    def cal_value_loss(
        self,
        values: Tensor,
        value_preds_batch: Tensor,
        return_batch: Tensor,
        *,
        update_normalizer: bool = True,
    ) -> Tensor:
        """Fit raw or normalized targets with optional value clipping.

        The original MAT and CommFormer trainers update ValueNorm once per valid
        minibatch, before computing both residuals. This leaves the value head
        and clipping reference unchanged. PopArt sets the scale once in
        _rescale_popart before any PPO epoch runs.

        Args:
            values: Current critic predictions of shape (valid transitions * agents, 1).
            value_preds_batch: Corresponding behavior values used for PPO clipping.
            return_batch: Matching targets in reward units, excluding padding and
                bootstrap-only observations.
            update_normalizer: Allow ValueNorm to learn from this minibatch. CommFormer
                disables this for held-out graph episodes. The targets still use the
                model's current scale and the loss still backpropagates through values.

        Returns:
            Scalar mean critic loss on the input device.
        """

        # Clip changes relative to the stored behavior value, not around zero.
        # Both residuals have shape (M*N, 1); the larger loss discourages a
        # value update from benefiting only because its prediction was clipped.
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(
            -self.eps_clip, self.eps_clip
        )

        targets = return_batch
        if self.value_normalizer is not None:
            targets = self.value_normalizer(
                return_batch,
                train=update_normalizer and not isinstance(self.value_normalizer, PopArt),
            )
        error_clipped = targets - value_pred_clipped
        error_original = targets - values

        if self.use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = error_clipped.square() / 2
            value_loss_original = error_original.square() / 2

        if self.use_clipped_value_loss:
            value_loss = th.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        value_loss = value_loss.mean()

        return value_loss

    def ppo_update(
        self,
        sample: Dict[str, Any],
        train_stats: Optional[Dict[str, List[Tensor]]],
        collect_stats: bool = True,
    ) -> Dict[str, List[Tensor]]:
        r"""Apply one clipped policy/value minibatch update and append its diagnostics to
        train_stats.

        Stored behavior log probabilities define the policy ratio; stored behavior values anchor
        optional value clipping.

        .. math::

            \rho=\exp(\log\pi_\theta(a)-\log\pi_{\mathrm{old}}(a)),\quad L_\pi=-\mathbb{E}[\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A)]

        A is the fixed behavior-policy advantage and epsilon is the PPO clipping range. The
        implementation applies its validity mask, entropy coefficient, and agent/minibatch
        reductions around this surrogate. HAPPO additionally weights the surrogate by the
        accumulated ratios of already-updated agents.

        Args:
            sample (Dict[str, Any]): Prepared minibatch fields and batch metadata. Tensor values
                keep their agent and feature axes.
            train_stats: Detached scalar diagnostics from earlier minibatches, or None
                on the first update.
            collect_stats: Whether this rollout is due for logging. Gradient clipping
                and optimization always follow the configured schedule.

        Returns:
            Diagnostic lists on the training device, empty when logging is skipped.
        """

        # Flatten sampled transitions and agents to (M*N, 1), preserving the
        # same order for behavior values, returns, log probabilities, and advantages.
        value_preds_batch = sample["values"].view(-1, 1)
        return_batch = sample["returns"].view(-1, 1)
        old_action_log_probs_batch = sample["log_probs"].view(-1, 1)
        adv_targ = sample["advantages"].view(-1, 1)

        values, action_log_probs, dist_entropy = self.mac.evaluate_actions(sample, t=0)

        # actor loss
        imp_weights = th.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = imp_weights * adv_targ
        surr2 = th.clamp(imp_weights, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * adv_targ

        # The smaller surrogate clips optimistic likelihood-ratio changes.
        # Negating its mean converts policy maximization into a minimization loss.
        policy_loss = -th.sum(th.min(surr1, surr2), dim=-1, keepdim=True).mean()

        # critic loss
        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch)

        # both losses
        loss = policy_loss - dist_entropy * self.entropy_coef + value_loss * self.value_loss_coef

        # update both actor and critic at once
        self.optimizer.zero_grad()
        loss.backward()

        grad_norm = clip_grad_norm(
            self.actor_critic_params,
            self.grad_norm_clip,
            enabled=self.use_max_grad_norm,
            collect_stats=collect_stats,
        )

        self.optimizer.step()

        if not collect_stats:
            return {}
        if not train_stats:
            train_stats = {
                "value_loss": [],
                "grad_norm": [],
                "policy_loss": [],
                "entropy": [],
                "ratio": [],
            }

        # Do not keep a graph alive across PPO epochs for the sake of logging.
        train_stats["value_loss"].append(value_loss.detach())
        train_stats["grad_norm"].append(grad_norm.detach())
        train_stats["policy_loss"].append(policy_loss.detach())
        train_stats["entropy"].append(dist_entropy.detach())
        train_stats["ratio"].append(imp_weights.detach().mean())

        return train_stats

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Compute generalized advantages, run PPO minibatch epochs, and restore rollout mode.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Number of completed episodes, used for episode-based progress or
                target-update schedules. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            None: No value is returned.
        """

        returns = self.compute_returns(batch)
        advantages = self.compute_advantages(batch, returns)
        prepared_data = self.prepare_training_data(batch, returns, advantages)
        # Actions always have one row per valid decision, even when observations
        # are a pair of replay pixels and indices. Reading their length stays local.
        rows = prepared_data["actions"]
        if len(rows) == 0:
            return

        collect_stats = t_env - self.log_stats_t >= self.args.learner_log_interval
        train_stats = {}
        self.prep_training()

        for _ in range(self.epochs):
            for indices in self.minibatch_indices(len(rows), rows.device):
                mini_batch = self.create_mini_batch(
                    prepared_data, indices, len(indices), 1, batch["device"]
                )
                train_stats = self.ppo_update(mini_batch, train_stats, collect_stats=collect_stats)
                del mini_batch

        if collect_stats:
            log_minibatch_stats(self.logger, t_env, train_stats)
            self.log_stats_t = t_env

        # Prepare the networks for rollouts
        self.prep_rollout()

    def prep_training(self) -> None:
        """Put actor and critic modules in training mode before minibatch optimization.

        Returns:
            None: No value is returned.
        """
        self.mac.agent.train()

    def prep_rollout(self) -> None:
        """Put actor and critic modules in evaluation mode before collecting new trajectories.

        Returns:
            None: No value is returned.
        """
        self.mac.agent.eval()

    def compute_returns(self, batch: EpisodeBatch) -> Tensor:
        r"""Compute GAE return targets from stored rewards and denormalized rollout values.

        .. math::

            \delta_t=r_t+\gamma c_t V_{t+1}-V_t,\quad A_t=m_t(\delta_t+\gamma\lambda c_t A_{t+1}),\quad R_t=m_t(A_t+V_t)

        c_t is one minus the true-terminal flag and m_t is the valid-transition mask. Values are
        denormalized before the recursion when value normalization is used. Padding contributes
        neither a target nor a propagated advantage; time-limit truncations can retain their
        bootstrap value.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.

        Returns:
            Tensor: Return or advantage targets aligned with valid episode transitions.
        """
        values = batch["values"]
        if self.value_normalizer is not None:
            values = self.value_normalizer.denormalize(values)
        return gae_returns(
            batch["reward"][:, :-1, :, None].repeat(1, 1, self.num_agents, 1),
            values,
            1 - batch["terminated"][:, :-1].float().unsqueeze(-1),
            transition_mask(batch).unsqueeze(-1),
            self.gamma,
            self.gae_lambda,
        )

    def compute_advantages(
        self,
        batch: EpisodeBatch,
        returns: Tensor,
        *,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Standardize advantages using only the selected valid transitions.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.
            mask: Optional (episodes, time, 1) validity mask restricted to one
                episode group. By default all valid transitions contribute.

        Returns:
            Standardized advantages of shape (episodes, time, agents, 1). Only
            selected decisions contribute to the mean and variance.
        """
        if mask is None:
            mask = transition_mask(batch)
        mask = mask[..., None].repeat(1, 1, self.num_agents, 1)
        values = batch["values"]

        if self.value_normalizer is not None:
            value_baseline = self.value_normalizer.denormalize(values[:, :-1])
        else:
            value_baseline = values[:, :-1]

        advantages = returns - value_baseline

        return standardize_advantages(advantages, mask)

    def prepare_training_data(
        self, batch: EpisodeBatch, returns: Tensor, advantages: Tensor
    ) -> Dict[str, Any]:
        """Collect valid transitions and, for PopArt, change the critic's output scale.

        Compute returns and advantages in reward units first. Only PopArt rescales
        the last linear layer and the old values used for PPO clipping. ValueNorm
        updates its statistics later, when the critic sees each minibatch.

        Args:
            batch: Collected rollout with behavior values in the critic's output units.
            returns: Targets in reward units with one value per agent and transition.
            advantages: Standardized advantages computed with the behavior moments.

        Returns:
            Dict: Valid rows for minibatch selection. Clipping anchors follow the
            rescaled critic. Stored rollout values remain in their original units.
        """
        data = self.prepare_data(
            batch,
            returns,
            advantages,
            cnn_microbatch_size=self.args.cnn_microbatch_size,
        )
        self._rescale_popart(data)
        return data

    def _rescale_popart(
        self,
        data: Dict[str, Any],
        *other_batches: Dict[str, Any],
    ) -> None:
        """Fit PopArt to the model's returns and transform all PPO clipping anchors.

        Args:
            data: Valid model rows with returns in reward units and stored behavior
                values in the old normalized units.
            *other_batches: Additional prepared rows scored with the same value head.
                Their targets must never influence the model's running moments.

        Returns:
            None. After changing the output layer once, apply its affine change of
            coordinates to each batch's stored predictions. The original episode
            tensors remain untouched. Other normalization modes require no rescaling.
        """
        # A rollout with only bootstrap or padding rows must leave the value
        # scale and the critic head untouched.
        if isinstance(self.value_normalizer, PopArt) and data["returns"].numel():
            scale, shift = self.value_normalizer.update_and_rescale(
                data["returns"].reshape(-1, 1), self.critic.encoder.head[-1]
            )
            for rows in (data, *other_batches):
                rows["values"] = rows["values"] * scale + shift

    @staticmethod
    def prepare_data(
        batch: EpisodeBatch,
        returns: Tensor,
        advantages: Tensor,
        *,
        mask: Optional[Tensor] = None,
        cnn_microbatch_size: int = 0,
    ) -> Dict[str, Any]:
        """Gather valid transitions once in time-major order, preserving shared image storage.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.
            advantages (Tensor): Advantage estimates aligned with the sampled actions; learners
                normalize these over valid transitions when configured.
            mask: Optional (episodes, time, 1) valid rows for a subset of episodes.
                Select these directly from the source batch to avoid copying padded
                images. If omitted, use all valid transitions.
            cnn_microbatch_size: A positive limit keeps raw images in replay
                through both valid-row selection and PPO minibatch shuffling.

        Returns:
            Fields with leading axes (valid rows, 1), including dense or indexed
            observations and state. A declared pixel layout shares both the
            source and the coordinates between these fields.
        """
        if mask is None:
            mask = transition_mask(batch)
        # Select only valid rows directly from the original rollout. Flattening
        # a transposed pixel tensor first would copy the entire padded batch.
        times, episodes = mask.squeeze(-1).transpose(0, 1).nonzero(as_tuple=True)
        fields = (
            "actions",
            "actions_onehot",
            "avail_actions",
            "reward",
            "terminated",
            "filled",
            "log_probs",
            "values",
        )
        data: Dict[str, Any] = {key: batch[key][episodes, times].unsqueeze(1) for key in fields}
        data["obs"] = _ppo_rows(batch["obs"], episodes, times, cnn_microbatch_size)
        data["terminated"] = data["terminated"].float()
        data["filled"] = data["filled"].float()
        data["mask"] = mask[episodes, times].unsqueeze(1)
        data["returns"] = returns[episodes, times].unsqueeze(1)
        data["advantages"] = advantages[episodes, times].unsqueeze(1)
        if batch.image_layout == "pixels":
            # The state is the same team, including its exact coordinate table.
            data["state"] = data["obs"]
        elif batch.image_layout == "features":
            data["state"] = batch._state_view(data["obs"])
        else:
            data["state"] = _ppo_rows(batch["state"], episodes, times, cnn_microbatch_size)
        return {**data, "image_layout": batch.image_layout}

    def minibatch_indices(
        self, batch_size: int, device: Union[str, device] = "cpu"
    ) -> List[Union[range, Tensor]]:
        """Partition valid rows while preserving the original CPU shuffle sequence.

        Args:
            batch_size: Number of valid transitions after removing replay padding.
            device: Device of the prepared rollout fields.

        Returns:
            A full range without a shuffle, or views into one permutation on
            the rollout device. The earliest partitions receive any extra rows.

        Raises:
            ValueError: The requested number of minibatches is not positive.
        """
        if self.num_mini_batch < 1:
            raise ValueError("ppo_num_minibatches must be positive")
        if batch_size == 0:
            return []
        if self.num_mini_batch == 1:
            return [range(batch_size)]

        # Drawing on CUDA would change the RNG stream used by graph sampling.
        # Move the CPU permutation once per epoch, before splitting it into views.
        order = th.randperm(batch_size, device="cpu").to(device, non_blocking=True)
        return list(th.tensor_split(order, min(self.num_mini_batch, batch_size)))

    @staticmethod
    def create_mini_batch(
        prepared_data: Dict[str, Any],
        indices: Union[Sequence[int], ndarray, Tensor],
        mini_batch_size: int,
        max_seq_length: int,
        device: Union[str, device],
    ) -> Dict[str, Any]:
        """Index the prepared rollout fields and attach batch metadata expected by controller and
        critic APIs.

        Args:
            prepared_data: Valid PPO rows, including dense inputs or indexed
                images. Actions supply the row count and shuffle device.
            indices (Union[Sequence[int], ndarray, Tensor]): Selected entry indices in the
                ordering used by the buffer or minibatch sampler.
            mini_batch_size (int): Number of episodes, samples, or recurrent chunks in the
                selected batch.
            max_seq_length (int): Number of stored time positions. Complete episode batches
                include one additional bootstrap observation.
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0.

        Returns:
            A minibatch with a singleton time dimension. Indexed fields retain
            their source pixels and select only the requested coordinate rows.
            Declared image layouts preserve observation and state sharing.
        """
        layout = prepared_data["image_layout"]
        rows = prepared_data["actions"]
        if (isinstance(indices, range) and indices == range(len(rows))) or (
            isinstance(indices, np.ndarray)
            and np.array_equal(indices, np.arange(len(rows)))
        ):
            # One full minibatch is the default. Keep the existing zero-copy views.
            indices = slice(None)
        else:
            # Also convert explicit list/NumPy selections just once for all fields.
            indices = th.as_tensor(indices, dtype=th.long, device=rows.device)
        mini_batch: Dict[str, Any] = {}
        for key, value in prepared_data.items():
            if key == "image_layout" or (key == "state" and layout):
                continue
            if isinstance(value, IndexedFrames):
                mini_batch[key] = IndexedFrames(value.pixels, value.indices[indices])
            else:
                mini_batch[key] = value[indices]
        if layout:
            obs = mini_batch["obs"]
            mini_batch["state"] = obs.flatten(start_dim=2) if layout == "features" else obs
        mini_batch.update(max_seq_length=max_seq_length, batch_size=mini_batch_size, device=device)
        return mini_batch

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent],
            [self.optimizer],
            [self.actor_critic_params],
        ):
            to_cuda(self.mac.agent)

    def save_models(self, path: str) -> None:
        """Save model settings, actor/critic weights, optimizer and optional value statistics.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        checkpoint_metadata.save(path, self.args)
        self.mac.save_models(path)
        th.save(self.optimizer.state_dict(), str(Path(path) / "opt.th"))
        if self.value_normalizer is not None:
            th.save(self.value_normalizer.state_dict(), str(Path(path) / "value_normalizer.th"))

    def load_models(self, path: str) -> None:
        """Restore actor/critic weights and optimizer history with current optimizer settings.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.

        Raises:
            FileNotFoundError: A required checkpoint file is absent, including
                value_normalizer.th when ValueNorm or PopArt is enabled.
            RuntimeError: Saved model or normalizer keys/shapes do not match this learner.
            ValueError: Checkpoint metadata is invalid or conflicts with the model.
        """
        checkpoint_metadata.validate(path, self.args)
        self._load_online_state(path)

    def _load_online_state(self, path: str) -> None:
        """Install the online policy after the learner validates its checkpoint.

        Args:
            path: Directory checked against the current model and task settings.

        Returns:
            None. MAT-Dec and CommFormer share these weights, optimizer loading
            rules and optional value statistics. CommFormer also checks its graph
            schedule before replacing the online policy.

        Raises:
            FileNotFoundError: A required online state file is missing.
            RuntimeError: Model or normalization tensors do not match.
            ValueError: Saved optimizer settings are incompatible.
        """
        self.mac.load_models(path)
        load_states(path, {"opt.th": self.optimizer})
        normalizer_path = Path(path) / "value_normalizer.th"
        if self.value_normalizer is not None:
            self.value_normalizer.load_state_dict(
                th.load(str(normalizer_path), map_location=self.device),
                strict=True,
            )
