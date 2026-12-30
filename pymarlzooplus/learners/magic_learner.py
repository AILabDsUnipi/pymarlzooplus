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
from pymarlzooplus.utils.runtime.config_utils import (
    validate_magic_normalization,
    validate_policy_loss_weights,
)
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
            AssertionError: A loss weight or normalization switch is invalid.
        """
        validate_policy_loss_weights(args)
        validate_magic_normalization(args)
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
        Discounted Monte Carlo returns have no critic bootstrap. The joint optimizer
        updates the policy, value head and shared communication layers once per
        nonempty batch. Logging follows t_env and episode_num is unused.

        The default uses raw rewards, Monte Carlo returns and advantages.
        Optional running moments scale rewards before discounting or returns
        after discounting. Both exclude padding and affect both losses. Optional
        advantage standardization affects only the policy term for this batch.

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

        # Find the (episode, time) pairs once for all agents and losses.
        # This also supplies the step count without a second CUDA scalar read.
        valid = mask.squeeze(-1).nonzero(as_tuple=True)
        steps = valid[0].numel()
        if steps == 0:
            self.mac.clear_rollout_outputs()
            self.logger.log_stat("Mask_Sum_Zero", 1, t_env)
            self.logger.console_logger.error(
                "magicLearner: mask.sum() == 0 at t_env {}".format(t_env)
            )
            return

        # A team reward is one sample per transition. Standardizing it here
        # changes each term in the discounted sum, including the contribution
        # of the episode length. Return normalization instead sees the finished
        # sum, with one feature per agent. Both use persistent running moments.
        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, mask)
        mac_out, values = self._policy_and_values(batch, mask)

        # Raw invalid rewards must also stay zero when only return normalization is enabled.
        returns = self._build_returns(th.where(mask.bool(), rewards, 0.0), terminated)
        if self.args.standardise_returns:
            returns = self.ret_ms.update_and_normalize(returns, mask)

        # Keep the episode layout through recurrence and backward return
        # accumulation. From here on, use (steps, agents) for the value and
        # advantage terms, with a final action axis on the policy. A final
        # observation has no required action index. Multiplication by a mask
        # after gather or squaring cannot undo an invalid index or NaN.
        returns = returns[valid]
        values = values[valid]

        # MAGIC Equation 10 weights log pi by the unscaled R - V. In the
        # authors' trainer.py (CORE-Robotics-Lab/MAGIC at 0ad3a61), the optional
        # --normalize_rewards flag actually standardizes this residual after
        # computing returns. None of the six released training scripts sets it.
        # Match the trainer's sample standard deviation over all agent-step
        # pairs, keeping the critic target and the shared value head out of
        # the policy gradient. This transform has no checkpoint statistics.
        # A singleton has no sample variance. Leave it raw, and use epsilon
        # so a constant multi-entry batch yields finite zero advantages.
        advantages = returns - values.detach()
        if self.args.standardise_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        pi = mac_out[valid]
        pi_taken = pi.gather(-1, actions[valid]).squeeze(-1)
        log_pi_taken = th.log(pi_taken + 1e-10)
        entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)

        # Equation 10 sums across agents and divides by environment steps.
        action_loss = -(advantages.detach() * log_pi_taken).sum() / steps
        value_loss = (values - returns.detach()).square().sum() / steps
        entropy_loss = entropy.sum() / steps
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
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("action_loss", action_loss.item(), t_env)
            self.logger.log_stat("value_loss", value_loss.item(), t_env)
            self.logger.log_stat("entropy", entropy_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat("advantage_mean", advantages.mean().item(), t_env)
            self.logger.log_stat("value_mean", values.detach().mean().item(), t_env)
            self.logger.log_stat("magic_target_return_mean", returns.mean().item(), t_env)
            self.logger.log_stat("pi_max", pi.detach().amax(dim=-1).mean().item(), t_env)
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
            terminated (Tensor): True-terminal indicators. Time limits end
                with zero continuation because the remaining rewards are zero.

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
