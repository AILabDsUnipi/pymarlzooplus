from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Sequence, Union

import numpy as np
import torch as th
import torch.nn as nn

from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_mask,
)
from pymarlzooplus.components.data_processing.normalization import PopArt
from pymarlzooplus.modules.critics import REGISTRY as critic_registry

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor, device

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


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

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.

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
        """

        self.args = args
        self.logger = logger
        self.num_agents = args.n_agents

        self.training_steps = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        # Actor-Critic
        self.mac = mac
        self.critic = critic_registry[args.critic_type](scheme, args)
        self.mac.agent.critic = self.critic
        self.lr = float(args.lr)
        self.optim_eps = float(args.optim_eps)
        self.weight_decay = float(args.weight_decay)
        # CommFormer reserves graph scores for its separate edge optimizer.
        # Both MAT and CommFormer expose their policy/value optimization group.
        self.actor_critic_params = list(self.mac.agent.model_parameters())
        self.optimizer = th.optim.Adam(
            params=self.actor_critic_params,
            lr=self.lr,
            eps=self.optim_eps,
            weight_decay=self.weight_decay,
        )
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
        self.use_popart = args.use_popart
        self.gamma = args.gamma
        self.gae_lambda = args.gae_lambda

        self.device = "cuda" if args.use_cuda else "cpu"
        self.mac.agent.device = self.device

        if self.use_popart:
            self.value_normalizer = PopArt(1, device=self.device)
        else:
            self.value_normalizer = None

        assert args.standardise_rewards is False, (
            f"'args.standardise_rewards': {args.standardise_rewards}"
        )
        assert args.standardise_returns is False, (
            f"'args.standardise_rewards': {args.standardise_returns}"
        )
        assert args.obs_last_action is False, f"'args.obs_last_action': {args.obs_last_action}"

    def cal_value_loss(
        self, values: Tensor, value_preds_batch: Tensor, return_batch: Tensor
    ) -> Tensor:
        """Compute normalized return regression with configured value clipping and Huber or squared
        error.

        Args:
            values (Tensor): Value estimates aligned with the batch transitions; stored behavior
                values anchor clipped value updates.
            value_preds_batch (Tensor): Value estimates aligned with the batch transitions;
                stored behavior values anchor clipped value updates.
            return_batch (Tensor): Return targets aligned with the value predictions.
                Bootstrap-only observations and padding are excluded from the training
                objective.

        Returns:
            Tensor: Elementwise loss values, or a scalar after the reduction performed here, on
                the input device.
        """

        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(
            -self.eps_clip, self.eps_clip
        )

        if self.use_popart:
            self.value_normalizer.forward(return_batch, train=True)
            error_clipped = (
                self.value_normalizer.forward(return_batch, train=False) - value_pred_clipped
            )
            error_original = self.value_normalizer.forward(return_batch, train=False) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self.use_huber_loss:
            value_loss_clipped = self.huber_loss(error_clipped, self.huber_delta)
            value_loss_original = self.huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = self.mse_loss(error_clipped)
            value_loss_original = self.mse_loss(error_original)

        if self.use_clipped_value_loss:
            value_loss = th.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        value_loss = value_loss.mean()

        return value_loss

    def ppo_update(
        self, sample: Dict[str, Any], train_stats: Dict[str, List[float]]
    ) -> Dict[str, List[float]]:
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
            train_stats (Dict[str, List[float]]): Per-update diagnostic lists accumulated for
                later averaging and logging.

        Returns:
            Dict[str, List[float]]: Diagnostic lists updated with the current optimization step
                and returned for subsequent averaging.
        """

        if train_stats is None:
            train_stats = {
                "value_loss": [],
                "grad_norm": [],
                "policy_loss": [],
                "entropy": [],
                "ratio": [],
            }

        value_preds_batch = sample["values"].view(-1, 1)
        return_batch = sample["returns"].view(-1, 1)
        old_action_log_probs_batch = sample["log_probs"].view(-1, 1)
        adv_targ = sample["advantages"].view(-1, 1)

        values, action_log_probs, dist_entropy = self.mac.evaluate_actions(sample, t=0)

        # actor loss
        imp_weights = th.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = imp_weights * adv_targ
        surr2 = th.clamp(imp_weights, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * adv_targ

        policy_loss = -th.sum(th.min(surr1, surr2), dim=-1, keepdim=True).mean()

        # critic loss
        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch)

        # both losses
        loss = (
            policy_loss - dist_entropy * self.entropy_coef + value_loss * self.value_loss_coef
        )

        # update both actor and critic at once
        self.optimizer.zero_grad()
        loss.backward()

        if self.use_max_grad_norm:
            grad_norm = nn.utils.clip_grad_norm_(self.actor_critic_params, self.grad_norm_clip)
        else:
            grad_norm = self.get_grad_norm(self.actor_critic_params)

        self.optimizer.step()

        train_stats["value_loss"].append(value_loss.item())
        train_stats["grad_norm"].append(grad_norm.item())
        train_stats["policy_loss"].append(policy_loss.item())
        train_stats["entropy"].append(dist_entropy.item())
        train_stats["ratio"].append(imp_weights.mean().item())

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

        if not transition_mask(batch).any():
            return

        # Calculate GAE returns
        returns = self.compute_returns(batch)

        # Calculate advantages based on the GAE returns
        advantages = self.compute_advantages(batch, returns)

        # Initialize stats
        train_stats = None

        # Prepare the networks for training
        self.prep_training()

        prepared_data = self.prepare_data(batch, returns, advantages)
        for _ in range(self.epochs):
            for indices in self.minibatch_indices(len(prepared_data["obs"])):
                mini_batch = self.create_mini_batch(
                    prepared_data, indices, len(indices), 1, batch["device"]
                )
                train_stats = self.ppo_update(mini_batch, train_stats)

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            ts_logged = len(train_stats["value_loss"])
            for key in train_stats.keys():
                self.logger.log_stat(key, sum(train_stats[key]) / ts_logged, t_env)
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

    @staticmethod
    def get_grad_norm(it: Iterable[Tensor]) -> Tensor:
        """Compute the Euclidean norm of available parameter gradients.

        Args:
            it (Iterable[Tensor]): Model parameters whose gradients or target values are
                inspected or updated.

        Returns:
            Tensor: Elementwise loss values, or a scalar after the reduction performed here, on
                the input device.
        """
        norms = [
            parameter.grad.detach().norm() for parameter in it if parameter.grad is not None
        ]
        return th.stack(norms).norm() if norms else th.tensor(0.0)

    @staticmethod
    def huber_loss(e: Tensor, d: float) -> Tensor:
        r"""Return elementwise Huber loss using the configured quadratic-to-linear threshold.

        .. math::

            \ell_\delta(e)=\begin{cases}\tfrac12 e^2,&|e|\leq\delta\\\delta(|e|-\tfrac12\delta),&|e|>\delta\end{cases}

        The threshold is d or the configured huber_delta. The expression is symmetric in
        positive and negative errors and leaves reduction to the caller.

        Args:
            e (Tensor): Prediction error tensor; the loss is computed independently for every
                element.
            d (float): Positive error threshold separating the quadratic and linear Huber
                regions.

        Returns:
            Tensor: Elementwise loss values, or a scalar after the reduction performed here, on
                the input device.
        """
        a = (abs(e) <= d).float()
        b = (abs(e) > d).float()
        return a * e**2 / 2 + b * d * (abs(e) - d / 2)

    @staticmethod
    def mse_loss(e: Tensor) -> Tensor:
        r"""Return half the elementwise squared error.

        .. math::

            \ell(e)=\tfrac12 e^2

        The result retains the shape of the error tensor; valid-transition masking and averaging
        are performed by the caller.

        Args:
            e (Tensor): Prediction error tensor; the loss is computed independently for every
                element.

        Returns:
            Tensor: Elementwise loss values, or a scalar after the reduction performed here, on
                the input device.
        """
        return e**2 / 2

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
        bs = batch.batch_size
        max_t = batch.max_seq_length - 1
        returns = th.zeros(
            (bs, max_t, self.num_agents, 1), dtype=th.float32, device=self.device
        )
        gae = 0

        rewards = batch["reward"][:, :-1, :, None].repeat(1, 1, self.num_agents, 1)
        mask = transition_mask(batch).unsqueeze(-1)
        continuation = 1 - batch["terminated"][:, :-1].float().unsqueeze(-1)
        values = batch["values"]

        for step in reversed(range(rewards.shape[1])):
            if self.use_popart:
                next_value = self.value_normalizer.denormalize(values[:, step + 1])
                current_value = self.value_normalizer.denormalize(values[:, step])
            else:
                next_value = values[:, step + 1]
                current_value = values[:, step]

            # True terminals do not bootstrap. Time-limit truncations do, but neither
            # padding nor the bootstrap-only observation contributes another TD residual.
            delta = (
                rewards[:, step]
                + self.gamma * next_value * continuation[:, step]
                - current_value
            )
            gae = (delta + self.gamma * self.gae_lambda * continuation[:, step] * gae) * mask[
                :, step
            ]
            returns[:, step] = (gae + current_value) * mask[:, step]

        return returns

    def compute_advantages(self, batch: EpisodeBatch, returns: Tensor) -> Tensor:
        """Compute return-minus-value advantages and normalize them using valid transition
        statistics.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.

        Returns:
            Tensor: Return or advantage targets aligned with valid episode transitions.
        """
        mask = transition_mask(batch)
        mask = mask[..., None].repeat(1, 1, self.num_agents, 1)
        values = batch["values"]

        if self.use_popart:
            value_baseline = self.value_normalizer.denormalize(values[:, :-1])
        else:
            value_baseline = values[:, :-1]

        advantages = returns - value_baseline

        advantages_copy = advantages.clone().detach().cpu().numpy()
        advantages_copy[mask.detach().cpu().numpy() == 0.0] = np.nan
        mean_advantages = th.from_numpy(np.nanmean(advantages_copy, keepdims=True)).to(
            self.device
        )
        std_advantages = th.from_numpy(np.nanstd(advantages_copy, keepdims=True)).to(
            self.device
        )
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        return advantages

    @staticmethod
    def prepare_data(
        batch: EpisodeBatch, returns: Tensor, advantages: Tensor
    ) -> Dict[str, Any]:
        """Flatten episode/time data for minibatch sampling while retaining the agent and feature
        dimensions.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.
            advantages (Tensor): Advantage estimates aligned with the sampled actions; learners
                normalize these over valid transitions when configured.

        Returns:
            Dict[str, Any]: Named minibatch tensors and metadata. Recurrent batches preserve
                chunk ordering and the hidden state at each chunk boundary.
        """
        max_ts = batch["max_seq_length"] - 1

        # [batch, timesteps, n_agents, dim] -->
        # [timesteps, batch, n_agents, dim] -->
        # [timesteps*batch, 1, n_agents, dim] (1 as a dummy timestep)
        obs = batch["obs"][:, :max_ts]
        obs = obs.transpose(1, 0).reshape(-1, 1, *obs.shape[2:])
        state = batch["state"][:, :max_ts]
        state = state.transpose(1, 0).reshape(-1, 1, *state.shape[2:])
        actions = batch["actions"][:, :max_ts]
        actions = actions.transpose(1, 0).reshape(-1, 1, *actions.shape[2:])
        actions_onehot = batch["actions_onehot"][:, :max_ts]
        actions_onehot = actions_onehot.transpose(1, 0).reshape(
            -1, 1, *actions_onehot.shape[2:]
        )
        avail_actions = batch["avail_actions"][:, :max_ts]
        avail_actions = avail_actions.transpose(1, 0).reshape(-1, 1, *avail_actions.shape[2:])
        reward = batch["reward"][:, :max_ts]
        reward = reward.transpose(1, 0).reshape(-1, 1, *reward.shape[2:])
        terminated = batch["terminated"][:, :max_ts].float()
        terminated = terminated.transpose(1, 0).reshape(-1, 1, *terminated.shape[2:])
        filled = batch["filled"][:, :max_ts].float()
        filled = filled.transpose(1, 0).reshape(-1, 1, *filled.shape[2:])
        mask = transition_mask(batch)
        mask = mask.transpose(1, 0).reshape(-1, 1, *mask.shape[2:])
        log_probs = batch["log_probs"][:, :max_ts]
        log_probs = log_probs.transpose(1, 0).reshape(-1, 1, *log_probs.shape[2:])
        values = batch["values"][:, :max_ts]
        values = values.transpose(1, 0).reshape(-1, 1, *values.shape[2:])
        returns = returns.transpose(1, 0).reshape(-1, 1, *returns.shape[2:])
        advantages = advantages.transpose(1, 0).reshape(-1, 1, *advantages.shape[2:])

        prepared_data = {
            "obs": obs,
            "state": state,
            "actions": actions,
            "actions_onehot": actions_onehot,
            "avail_actions": avail_actions,
            "reward": reward,
            "terminated": terminated,
            "filled": filled,
            "mask": mask,
            "log_probs": log_probs,
            "values": values,
            "returns": returns,
            "advantages": advantages,
        }
        # Sampling only valid transitions also prevents padded returns from changing
        # value-normalization statistics or contributing an entropy bonus.
        valid = mask.reshape(-1).bool()
        return {key: value[valid] for key, value in prepared_data.items()}

    def minibatch_indices(self, batch_size: int) -> List[ndarray]:
        """Partition a shuffled valid batch without dropping leftovers or creating empty batches.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            List[ndarray]: Shuffled index partitions, including the final remainder; an empty
                valid population returns an empty list.
        """
        if self.num_mini_batch < 1:
            raise ValueError("ppo_num_minibatches must be positive")
        if batch_size == 0:
            return []
        return np.array_split(
            th.randperm(batch_size).numpy(), min(self.num_mini_batch, batch_size)
        )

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
            prepared_data (Dict[str, Any]): Prepared minibatch fields and batch metadata. Tensor
                values keep their agent and feature axes.
            indices (Union[Sequence[int], ndarray, Tensor]): Selected entry indices in the
                ordering used by the buffer or minibatch sampler.
            mini_batch_size (int): Number of episodes, samples, or recurrent chunks in the
                selected batch.
            max_seq_length (int): Number of stored time positions. Complete episode batches
                include one additional bootstrap observation.
            device (Union[str, device]): Device on which tensors or model parameters are stored,
                for example cpu or cuda:0.

        Returns:
            Dict[str, Any]: Named minibatch tensors and metadata. Recurrent batches preserve
                chunk ordering and the hidden state at each chunk boundary.
        """

        mini_batch = {
            "obs": prepared_data["obs"][indices],
            "state": prepared_data["state"][indices],
            "actions": prepared_data["actions"][indices],
            "actions_onehot": prepared_data["actions_onehot"][indices],
            "avail_actions": prepared_data["avail_actions"][indices],
            "reward": prepared_data["reward"][indices],
            "terminated": prepared_data["terminated"][indices],
            "filled": prepared_data["filled"][indices],
            "mask": prepared_data["mask"][indices],
            "log_probs": prepared_data["log_probs"][indices],
            "values": prepared_data["values"][indices],
            "returns": prepared_data["returns"][indices],
            "advantages": prepared_data["advantages"][indices],
            "max_seq_length": max_seq_length,
            "batch_size": mini_batch_size,
            "device": device,
        }
        return mini_batch

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: No value is returned.
        """
        self.mac.agent.cuda()

    def save_models(self, path: str) -> None:
        """Save the attached actor/critic, optimizer, and optional value-normalization state.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.save_models(path)
        th.save(self.optimizer.state_dict(), str(Path(path) / "opt.th"))
        if self.value_normalizer is not None:
            th.save(self.value_normalizer.state_dict(), str(Path(path) / "value_normalizer.th"))

    def load_models(self, path: str) -> None:
        """Restore actor/critic and optimizer state, including available normalization moments.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.load_models(path)
        self.optimizer.load_state_dict(
            th.load(str(Path(path) / "opt.th"), map_location=self.device)
        )
        normalizer_path = Path(path) / "value_normalizer.th"
        if self.value_normalizer is not None and normalizer_path.exists():
            self.value_normalizer.load_state_dict(
                th.load(str(normalizer_path), map_location=self.device)
            )
