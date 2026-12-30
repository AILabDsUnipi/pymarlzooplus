from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Tuple

import torch as th

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import load_states, save_states
from pymarlzooplus.utils.runtime.config_utils import validate_policy_loss_weights
from pymarlzooplus.utils.torch_utils import clip_grad_norm, preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.controllers.magic_controller import magicController
    from pymarlzooplus.utils.logger_utils import Logger


class magicLearner:
    """Joint optimization of MAGIC communication policies and their value baseline.

    Args:
        mac: MAGIC controller shared with the runner. The learner owns its value head.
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
        mac: magicController,
        scheme: Dict[str, Dict[str, Any]],
        logger: Logger,
        args: SimpleNamespace,
    ) -> None:
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Share the learner's value head with the controller so original-mode rollouts
        can compute values with the same messages as the sampled action.

        Args:
            mac: MAGIC controller providing the recurrent policy and communication graphs.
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
            AssertionError: The entropy or value regression weight is invalid.
        """
        validate_policy_loss_weights(args)
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.logger = logger

        self.mac = mac
        self.critic = critic_registry[args.critic_type](scheme, args)
        self.mac.critic = self.critic

        self.params = list(mac.parameters()) + list(self.critic.parameters())
        self.optimiser = learner_optimizer(args, self.params)

        self.log_stats_t = -self.args.learner_log_interval - 1
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

    def _policy_and_values(self, batch: EpisodeBatch, mask: Tensor) -> Tuple[Tensor, Tensor]:
        """Recover the policy and baseline for the communication links used at rollout.

        The authors' trainer keeps action distributions and values attached to the
        rollout computation. In ``original`` mode the learner consumes those tensors
        once, so gradients follow the actual messages without a second network pass.

        In ``replay_noise`` mode, collection runs without gradients. Rebuild the LSTM
        history with the same detach_gap boundaries and replay one draw per learned
        scheduler. With unchanged weights this recovers the binary links and their
        straight-through derivatives. Complete graphs use no draws. The same path
        recovers batches restored without live autograd state. Drawing fresh noise
        could score a recorded action under different messages.

        Args:
            batch: Episodes on the model device, including a final observation.
            mask: Valid transitions of shape (batch, time, 1).

        Returns:
            Differentiable action probabilities (batch, time, agents, actions) and
            values (batch, time, agents) for the joint actor and critic loss.
        """
        retained = self.mac.take_rollout_outputs(batch, mask)
        if retained is not None:
            return retained

        self.mac.init_hidden(batch.batch_size)
        policies = []
        values = []
        for t in range(batch.max_seq_length - 1):
            policy, features = self.mac.forward(batch, t=t, return_critic_inputs=True)
            policies.append(policy)
            values.append(self.critic(*features))
        return th.stack(policies, dim=1), th.stack(values, dim=1).squeeze(-1)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Optimize the communication policy and critic using discounted returns and entropy
        regularization.

        Losses require filled current and next observations. The final observation-only
        slot contributes no actor, critic, or entropy loss, including at a time limit.
        The existing discounted Monte Carlo return objective is unchanged; it does not
        add a critic bootstrap. t_env drives logging and episode_num is unused.

        Reward/return statistics use real transitions only. Invalid rewards stay zero before
        accumulating returns so centering cannot introduce fictitious rewards after a cutoff.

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
        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        mask = transition_mask(batch)

        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, mask)

        # No experiences to train on in this minibatch
        if mask.sum() == 0:
            self.mac.clear_rollout_outputs()
            self.logger.log_stat("Mask_Sum_Zero", 1, t_env)
            self.logger.console_logger.error(
                "magicLearner: mask.sum() == 0 at t_env {}".format(t_env)
            )
            return

        mac_out, values = self._policy_and_values(batch, mask)

        # Raw invalid rewards must also stay zero when only return normalization is enabled.
        returns = self._build_returns(th.where(mask.bool(), rewards, 0.0), terminated)
        if self.args.standardise_returns:
            returns = self.ret_ms.update_and_normalize(returns, mask)

        # Returns broadcast from (B, T, 1) to per-agent values (B, T, N).
        # Normalize using valid advantages only, so episode padding cannot affect
        # the actor scale; the value regression below keeps the original returns.
        advantages = returns - values.detach()
        active_advantages = advantages[mask.expand_as(advantages) > 0]
        if active_advantages.numel() > 1:
            advantages = (advantages - active_advantages.mean()) / (active_advantages.std() + 1e-8)

        pi = mac_out
        agent_mask = mask.repeat(1, 1, self.n_agents)
        pi = pi.masked_fill(mask.unsqueeze(-1) == 0, 1.0)
        pi_taken = th.gather(pi, dim=3, index=actions).squeeze(3)
        log_pi_taken = th.log(pi_taken + 1e-10)
        entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)

        # The original MAGIC implementation sums losses over agents and divides
        # gradients by environment steps, not by agent-time entries.
        normalizer = mask.sum().clamp_min(1.0)
        action_loss = -((advantages.detach() * log_pi_taken) * agent_mask).sum() / normalizer
        value_loss = (((values - returns.detach()) ** 2) * agent_mask).sum() / normalizer
        entropy_loss = (entropy * agent_mask).sum() / normalizer
        loss = action_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_loss

        self.optimiser.zero_grad()
        loss.backward()
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        grad_norm = clip_grad_norm(
            self.params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.optimiser.step()

        if log_now:
            active = agent_mask.sum().clamp_min(1.0)
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("action_loss", action_loss.item(), t_env)
            self.logger.log_stat("value_loss", value_loss.item(), t_env)
            self.logger.log_stat("entropy", entropy_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat(
                "advantage_mean", (advantages * agent_mask).sum().item() / active.item(), t_env
            )
            self.logger.log_stat(
                "value_mean", (values * agent_mask).sum().item() / active.item(), t_env
            )
            self.logger.log_stat(
                "magic_target_return_mean",
                (returns * agent_mask).sum().item() / active.item(),
                t_env,
            )
            self.logger.log_stat(
                "pi_max", (pi.max(dim=-1)[0] * agent_mask).sum().item() / active.item(), t_env
            )
            self.log_stats_t = t_env

    def _build_returns(self, rewards: Tensor, terminated: Tensor) -> Tensor:
        r"""Accumulate discounted rewards backward, cutting continuation after true terminal
        transitions.

        .. math::

            G_t=r_t+\gamma(1-d_t)G_{t+1},\quad G_T=0

        Team rewards and terminal indicators are broadcast over the agent axis. This computes
        discounted Monte Carlo returns over the stored reward sequence; it does not add a critic
        bootstrap at the last observation.

        Args:
            rewards (Tensor): Rewards aligned with the sampled transitions; singleton trailing
                axes support broadcasting across agents.
            terminated (Tensor): True-terminal indicators. Time-limit truncations retain
                bootstrap values when the runner distinguishes them from terminals.

        Returns:
            Tensor: Return or advantage targets aligned with valid episode transitions.
        """
        batch_size, episode_len, _ = rewards.shape
        rewards = rewards.expand(batch_size, episode_len, self.n_agents)
        not_done = (1 - terminated).expand(batch_size, episode_len, self.n_agents)

        returns = th.zeros_like(rewards)
        prev_return = th.zeros(batch_size, self.n_agents, device=rewards.device)

        for t in reversed(range(episode_len)):
            returns[:, t] = rewards[:, t] + self.args.gamma * prev_return * not_done[:, t]
            prev_return = returns[:, t].clone()
        return returns

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent, self.critic],
            [self.optimiser],
            [self.params],
        ):
            to_cuda(self.mac)
            to_cuda(self.critic)

    def save_models(self, path: str) -> None:
        """Save model settings, weights, optimizers and enabled normalization histories.

        Args:
            path: Existing checkpoint directory created and owned by the caller.

        Returns:
            None: Writes model/optimizer files and required normalization state without
            changing live weights or statistics. Reward moments use ``reward_normalization.th``;
            return moments use ``return_normalization.th`` when enabled.

        Raises:
            OSError: A checkpoint file cannot be created or written.
        """
        checkpoint_metadata.save(path, self.args)
        self.mac.save_models(path)
        save_states(path, {"critic.th": self.critic, "opt.th": self.optimiser})
        if self.args.standardise_rewards:
            save_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            save_states(path, {"return_normalization.th": self.ret_ms})

    def load_models(self, path: str) -> None:
        """Check settings before dropping rollout graphs and restoring learner state.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Model metadata or normalization state is invalid or incompatible.
            RuntimeError: Model or optimizer state is incompatible with the learner.
        """
        checkpoint_metadata.validate(path, self.args)
        self.mac.clear_rollout_outputs()
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            load_states(path, {"return_normalization.th": self.ret_ms})
        self.mac.load_models(path)
        load_states(path, {"critic.th": self.critic, "opt.th": self.optimiser})
