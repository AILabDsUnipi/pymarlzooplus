# code heavily adapted from https://github.com/AnujMahajanOxf/MAVEN

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple, Union

import torch as th

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.learning.learner_utils import log_actor_critic_stats, optimize_value_critic
from pymarlzooplus.utils.learning.rl_utils import gae_returns, nstep_returns, standardize_advantages
from pymarlzooplus.utils.runtime.config_utils import (
    validate_critic_type,
    validate_policy_loss_weights,
    validate_ppo_advantages,
    validate_ppo_epochs,
    validate_ppo_value_loss,
    validate_running_normalization,
    validate_target_interval_or_tau,
)
from pymarlzooplus.utils.torch_utils import (
    clip_grad_norm,
    preserve_optimizer_bindings,
    soft_update,
    to_cuda,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


# Yu et al. (MAPPO) and Schroeder de Witt et al. (IPPO, Eq. 4) use this trace decay.
_GAE_LAMBDA = 0.95


class _Estimates(NamedTuple):
    """Detached targets for one IPPO/MAPPO rollout or optimization epoch.

    Attributes:
        returns: Critic targets in its output units, shaped (batch, time, agents).
        advantages: Actor weights of the same shape, zero on padded transitions.
    """

    returns: Tensor
    advantages: Tensor


class ppoLearner:
    """Clipped PPO policy updates with a separately trained value baseline.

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

        Raises:
            ValueError: The number of PPO optimization epochs is not a positive integer.
            AssertionError: Invalid critic, advantage, loss, normalization or target setting.
        """
        validate_critic_type("ppo_learner", args.critic_type)
        validate_ppo_epochs(args.ppo_epochs)
        validate_ppo_advantages(args)
        validate_target_interval_or_tau(args.target_update_interval_or_tau)
        validate_ppo_value_loss(args)
        validate_policy_loss_weights(args)
        validate_running_normalization(args)
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.logger = logger

        self.mac = mac
        self.old_mac = copy.deepcopy(mac)
        self.agent_params = list(mac.parameters())
        self.agent_optimiser = learner_optimizer(args, self.agent_params)

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.critic_params = list(self.critic.parameters())
        self.critic_optimiser = learner_optimizer(args, self.critic_params)

        self.last_target_update_step = 0
        self.critic_training_steps = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Update IPPO or MAPPO policies and their critics over one rollout.

        Policy ratios and value clipping use fixed pre-update references for all
        epochs. The advantage_update setting controls only the returns and advantages.
        With per_rollout they are fixed before either optimizer steps. With per_epoch
        they are recomputed from the latest critic on each pass. The value reference
        belongs to this rollout only and is never saved in a checkpoint. A
        rollout without an executed action leaves both optimizers, the target
        networks, running statistics and update counters untouched.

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

        # ---------------- Rollout preparation ---------------- #
        valid = transition_mask(batch)
        actor_count = valid.sum() * self.n_agents
        if actor_count == 0:
            # A single observation can be filled without an outgoing transition.
            # Clamping a loss denominator would still step optimizer momentum.
            return

        # A final observation and its padding have no required action index.
        # Both policies score the same safe placeholder in those positions.
        # Broadcast (batch, time, 1, 1) over agents and legal-action columns.
        invalid = valid.unsqueeze(-1) == 0
        actions = batch["actions"][:, :-1].masked_fill(invalid, 0)
        rewards = batch["reward"][:, :-1]
        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, valid)
        mask = valid.expand(-1, -1, self.n_agents)

        with th.no_grad():
            old_mac_out = []
            self.old_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length - 1):
                agent_outs = self.old_mac.forward(batch, t=t)
                old_mac_out.append(agent_outs)
            old_mac_out = th.stack(old_mac_out, dim=1)  # Concat over time
            old_pi = old_mac_out.masked_fill_(invalid, 1.0)

            old_pi_taken = th.gather(old_pi, dim=3, index=actions).squeeze(3)
            old_log_pi_taken = th.log(old_pi_taken + 1e-10)

            # The live critic still represents the collected policy. The delayed
            # critic only bootstraps n-step targets and may be several rollouts old.
            # Keep the clipping reference in network output units, even if return
            # normalization later changes the statistics used to build targets.
            fixed = None
            old_values = None
            if self.args.advantage_update == "per_rollout" or self.args.use_clipped_value_loss:
                rollout_values = self.critic(batch).squeeze(3)
                if self.args.use_clipped_value_loss:
                    old_values = rollout_values[:, :-1].detach().clone()
                if self.args.advantage_update == "per_rollout":
                    fixed = self._estimate(rollout_values, self.target_critic, batch, rewards, mask)
        # -------------- End Rollout preparation -------------- #

        # ---------------- PPO optimization ---------------- #
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        for epoch in range(self.args.ppo_epochs):
            mac_out = []
            self.mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length - 1):
                agent_outs = self.mac.forward(batch, t=t)
                mac_out.append(agent_outs)
            mac_out = th.stack(mac_out, dim=1)  # Concat over time

            pi = mac_out
            advantages, critic_train_stats = self.train_critic_sequential(
                self.critic,
                self.target_critic,
                batch,
                rewards,
                mask,
                fixed=fixed,
                old_values=old_values,
                # The logger has always reported the final epoch. Earlier
                # epochs still optimize both networks and need no diagnostics.
                collect_stats=log_now and epoch == self.args.ppo_epochs - 1,
            )

            # Calculate policy grad with mask
            pi.masked_fill_(invalid, 1.0)

            pi_taken = th.gather(pi, dim=3, index=actions).squeeze(3)
            log_pi_taken = th.log(pi_taken + 1e-10)

            # The likelihood ratio has shape (B, T, N). Treat the behavior policy
            # as fixed across PPO epochs; gradients belong only to the current policy.
            ratios = th.exp(log_pi_taken - old_log_pi_taken.detach())
            # Taking the smaller unclipped/clipped surrogate limits improvement from
            # large policy changes while preserving the sign of each advantage.
            surr1 = ratios * advantages
            surr2 = (
                th.clamp(ratios, 1 - self.args.ppo_clip_epsilon, 1 + self.args.ppo_clip_epsilon)
                * advantages
            )

            entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)
            # Entropy sums over actions; the final mean excludes padded agent steps.
            pg_loss = (
                -((th.min(surr1, surr2) + self.args.entropy_coef * entropy) * mask).sum()
                / actor_count
            )

            # Optimise agents
            self.agent_optimiser.zero_grad()
            pg_loss.backward()
            grad_norm = clip_grad_norm(
                self.agent_params,
                self.args.grad_norm_clip,
                enabled=self.args.use_grad_norm_clip,
                collect_stats=log_now and epoch == self.args.ppo_epochs - 1,
            )
            self.agent_optimiser.step()
        # -------------- End PPO optimization -------------- #

        self.old_mac.load_state(self.mac)

        # Keep the existing delayed-critic checkpoint and synchronization schedule.
        # Only the n-step estimator reads it. GAE always uses the live rollout values.
        self.critic_training_steps += 1
        if self.args.target_update_interval_or_tau > 1 and (
            (self.critic_training_steps - self.last_target_update_step)
            / self.args.target_update_interval_or_tau
            >= 1.0
        ):
            self._update_targets_hard()
            self.last_target_update_step = self.critic_training_steps
        elif self.args.target_update_interval_or_tau <= 1.0:
            self._update_targets_soft(self.args.target_update_interval_or_tau)

        if log_now:
            log_actor_critic_stats(
                self.logger,
                t_env,
                critic_train_stats,
                advantages=advantages,
                mask=mask,
                actor_count=actor_count,
                pi=pi,
                pg_loss=pg_loss,
                grad_norm=grad_norm,
            )
            self.log_stats_t = t_env

    @th.no_grad()
    def _estimate(
        self,
        values: Tensor,
        target_critic: Module,
        batch: EpisodeBatch,
        rewards: Tensor,
        mask: Tensor,
    ) -> _Estimates:
        """Compute detached critic targets and policy weights from one value snapshot.

        With GAE, delta_t = r_t + gamma * V(t+1) - V(t) and the advantage is
        delta_t + gamma * lambda * A(t+1). The shared helper returns A(t) + V(t).
        Both terms use the same live critic, including the final observation.
        For n-step returns, accumulate up to q_nstep discounted rewards and add the
        delayed critic's discounted successor value when bootstrapping is allowed.
        The EPyMARL combination (nstep, per_epoch, False) subtracts each epoch's
        live prediction from that target. The same action can therefore receive a
        different weight after a critic update, even with fixed behavior probabilities.

        Args:
            values: Live predictions (batch, time + 1, agents) before the critic step.
            target_critic: Delayed value model used only by the n-step estimator.
            batch: Collected transitions including each episode's final observation.
            rewards: Reward samples (batch, time, 1) after optional reward scaling.
            mask: Valid transitions (batch, time, agents) on the learner device.

        Returns:
            Detached targets and advantages for all valid agent transitions.
            Optional running return moments advance once per new set of targets.
        """
        terminated = batch["terminated"][:, :-1]
        use_gae = self.args.advantage_estimator == "gae"
        baseline = values if use_gae else target_critic(batch).squeeze(3)
        if self.args.standardise_returns:
            # Bootstrap in reward units using the moments BEFORE fitting new returns.
            baseline = baseline * self.ret_ms.scale + self.ret_ms.mean

        if use_gae:
            continuation = 1.0 - terminated.float()
            if not self.args.add_value_last_step:
                # A cutoff can precede padding in a shorter episode. Suppress only
                # its final bootstrap, keeping ordinary within-episode successors.
                next_valid = th.cat((mask[:, 1:], th.zeros_like(mask[:, :1])), dim=1)
                continuation = continuation * next_valid
            targets = gae_returns(
                rewards, baseline, continuation, mask, self.args.gamma, _GAE_LAMBDA
            )
            # Actor advantages are taken in reward units before critic scaling.
            advantages = targets - baseline[:, :-1]
        else:
            targets = self.nstep_returns(
                rewards, mask, baseline, self.args.q_nstep, terminated=terminated
            )

        if self.args.standardise_returns:
            targets = self.ret_ms.update_and_normalize(targets, mask[:, :, :1])
        if not use_gae:
            # EPyMARL uses the critic's pre-update residual, including optional
            # running return normalization. The target critic stays fixed across epochs.
            advantages = targets - values[:, :-1]

        # Normalize the policy signal only. Padding and bootstrap slots contribute
        # neither to the population moments nor to the clipped surrogate loss.
        if self.args.standardise_advantages:
            advantages = standardize_advantages(advantages, mask)
        else:
            advantages = th.where(mask.bool(), advantages, 0.0)
        return _Estimates(targets, advantages)

    def train_critic_sequential(
        self,
        critic: Module,
        target_critic: Module,
        batch: EpisodeBatch,
        rewards: Tensor,
        mask: Tensor,
        *,
        fixed: Optional[_Estimates] = None,
        old_values: Optional[Tensor] = None,
        collect_stats: bool = True,
    ) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
        """Fit one critic epoch and supply the corresponding detached policy weights.

        Args:
            critic: Live value network receiving the regression gradient.
            target_critic: Delayed critic for n-step bootstrapping.
            batch: Sampled episodes with their final observation slots.
            rewards: Transition rewards broadcastable across agents.
            mask: Valid transition weights shaped (batch, time, agents).
            fixed: Rollout estimates to reuse. If absent, recompute from this epoch's
                pre-update predictions as in EPyMARL.
            old_values: Frozen live critic predictions from before the first PPO step.
                Shape (batch, transitions, agents) excludes the final bootstrap slot.
                Required for value clipping even when estimates change every epoch.
            collect_stats: Retain diagnostics only for an epoch that will be logged.

        Returns:
            Actor advantages and detached diagnostics from this critic optimizer
            step, with an empty dictionary when logging is skipped.

        Raises:
            ValueError: Clipping is enabled without a rollout reference.
        """
        value_clip = None
        if self.args.use_clipped_value_loss:
            if old_values is None:
                raise ValueError("PPO value clipping requires pre-update rollout values")
            value_clip = (old_values, self.args.ppo_clip_epsilon)
        values = critic(batch).squeeze(3)
        if fixed is None:
            fixed = self._estimate(values, target_critic, batch, rewards, mask)
        # Re-evaluate the live critic even with frozen rollout targets. Reusing the
        # first epoch's prediction would also reuse its outdated gradient graph.
        _, statistics = optimize_value_critic(
            values[:, :-1],
            fixed.returns,
            mask,
            optimizer=self.critic_optimiser,
            parameters=self.critic_params,
            grad_norm_clip=self.args.grad_norm_clip,
            use_grad_norm_clip=self.args.use_grad_norm_clip,
            value_clip=value_clip,
            huber_delta=self.args.huber_delta if self.args.use_huber_loss else None,
            collect_stats=collect_stats,
        )
        return fixed.advantages, statistics

    def nstep_returns(
        self,
        rewards: Tensor,
        mask: Tensor,
        values: Tensor,
        nsteps: int,
        *,
        terminated: Tensor,
    ) -> Tensor:
        """Build discounted return targets using distinct validity and termination masks.

        Args:
            rewards (Tensor): Rewards shaped [batch, transitions, 1] or per-agent rewards.
            mask (Tensor): Binary real-transition indicators, including terminal rewards
                and excluding padding and final observation-only slots.
            values (Tensor): Target estimates [batch, transitions + 1, agents], including
                each episode's final observation. Floating inputs share dtype/device.
            nsteps (int): Nonnegative reward horizon before the ordinary value bootstrap.
            terminated (Tensor): True-terminal flags aligned with rewards; truncations
                remain zero so configured final-observation bootstrapping is preserved.

        Returns:
            Tensor: Targets [batch, transitions, agents]. True termination retains its
            reward without a successor value. Nonterminal collection cutoffs bootstrap
            only when add_value_last_step is enabled. Padding produces zero targets.
            Inputs are not mutated; the caller owns the target-gradient boundary.

        Raises:
            ValueError: The reward horizon is negative.
        """
        return nstep_returns(
            rewards,
            mask,
            values,
            nsteps,
            self.args.gamma,
            self.args.add_value_last_step,
            terminated=terminated,
        )

    def _update_targets(self) -> None:
        """Refresh the target networks from their live counterparts and log the synchronization.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_critic, self.critic))

    def _update_targets_hard(self) -> None:
        """Copy live network parameters into the corresponding target networks.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_critic, self.critic))

    def _update_targets_soft(self, tau: float) -> None:
        """Interpolate target parameters toward live parameters by tau.

        Each target becomes (1 - tau) * target + tau * live without creating a training gradient
        graph.

        Args:
            tau (float): Interpolation coefficient for target updates or sampling temperature,
                according to the containing method.

        Returns:
            None: No value is returned.
        """
        soft_update(self.target_critic.parameters(), self.critic.parameters(), tau)

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent, self.critic],
            [self.agent_optimiser, self.critic_optimiser],
            [self.agent_params, self.critic_params],
        ):
            to_cuda(self.old_mac)
            to_cuda(self.mac)
            to_cuda(self.critic)
            to_cuda(self.target_critic)

    def save_models(self, path: str) -> None:
        """Save model settings, weights, optimizers and enabled normalization histories.

        Args:
            path: Existing checkpoint directory created and owned by the caller.

        Returns:
            None: Saves delayed networks, refresh counters and enabled moments without
            changing live weights or statistics. Reward moments use ``reward_normalization.th``;
            return moments use ``return_normalization.th`` when enabled.

        Raises:
            OSError: A checkpoint file cannot be created or written.
        """
        checkpoint_metadata.save(path, self.args)
        self.mac.save_models(path)
        save_states(
            path,
            {
                "critic.th": self.critic,
                "agent_opt.th": self.agent_optimiser,
                "critic_opt.th": self.critic_optimiser,
            },
        )
        if self.args.standardise_rewards:
            save_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            save_states(path, {"return_normalization.th": self.ret_ms})
        save_delayed_state(
            path,
            {
                "critic_training_steps": self.critic_training_steps,
                "last_target_update_step": self.last_target_update_step,
            },
            critic=self.target_critic,
            policy=self.old_mac.agent,
        )

    def load_models(self, path: str) -> None:
        """Check settings before restoring the actor, PPO reference, critic and training state.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            Restores the saved PPO reference policy, delayed critic and update counters.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Model metadata or normalization state is invalid or incompatible.
            RuntimeError: Model or optimizer state is incompatible with the learner.
        """
        checkpoint_metadata.validate(path, self.args)
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            load_states(path, {"return_normalization.th": self.ret_ms})
        self.mac.load_models(path)
        load_states(path, {"critic.th": self.critic})
        load_states(
            path, {"agent_opt.th": self.agent_optimiser, "critic_opt.th": self.critic_optimiser}
        )
        counters = load_delayed_state(
            path,
            counter_names=("critic_training_steps", "last_target_update_step"),
            critic=self.target_critic,
            policy=self.old_mac.agent,
        )
        self.critic_training_steps = counters["critic_training_steps"]
        self.last_target_update_step = counters["last_target_update_step"]
