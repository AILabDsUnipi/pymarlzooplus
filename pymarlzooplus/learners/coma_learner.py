from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Sequence, Tuple, Union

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
from pymarlzooplus.utils.learning.learner_utils import TargetUpdateSchedule
from pymarlzooplus.utils.learning.rl_utils import nstep_returns, td_lambda_returns
from pymarlzooplus.utils.runtime.config_utils import (
    validate_coma_returns,
    validate_critic_type,
    validate_policy_loss_weights,
    validate_running_normalization,
)
from pymarlzooplus.utils.torch_utils import (
    clip_grad_norm,
    preserve_optimizer_bindings,
    soft_update,
    to_cuda,
)

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class comaLearner:
    """Counterfactual multi-agent policy gradients using action-conditioned centralized critics.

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
            AssertionError: Invalid critic, rate, weight, normalization, return or update settings.
            ValueError: The learner optimizer settings are invalid.
        """
        validate_critic_type("coma_learner", args.critic_type)
        validate_coma_returns(args)
        validate_policy_loss_weights(args)
        validate_running_normalization(args)
        self.args = args
        self.target_schedule: TargetUpdateSchedule = TargetUpdateSchedule(args)
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.mac = mac
        self.logger = logger

        self.critic_update_mode: str = args.critic_update_mode
        self.critic_training_steps: int = 0
        self.learner_updates: int = 0

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.agent_params = list(mac.parameters())
        self.critic_params = list(self.critic.parameters())

        # Foerster et al. (Appendix B) use RMSprop for both networks at
        # 0.0005 with alpha 0.99 and no weight decay. PyMARL specifies eps=1e-5
        # and exposes the two rates independently. EPyMARL uses two Adam
        # instances at a single rate. Equal rates reproduce that coupling
        # while each optimizer retains its own moments and step counter.
        # The reverse sweep advances the critic once per valid timestep and
        # the policy once per batch. Changing either update order or return
        # estimation must leave the optimizer choice and both rates intact.
        self.agent_optimiser = learner_optimizer(args, self.agent_params)
        self.critic_optimiser = learner_optimizer(args, self.critic_params, lr=args.critic_lr)

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        r"""Train counterfactual action values and optimize the policy against its
        action-marginalized baseline.

        The batch includes a final state for bootstrapping. The controller reads the
        recorded epsilon of each episode when reconstructing its policy. The current
        training counters may already be ahead of some or all of these episodes.

        .. math::

            A^a(s,\mathbf{u})=Q(s,\mathbf{u})-\sum_{u^a}\pi^a(u^a\mid\tau^a)Q(s,(\mathbf{u}^{-a},u^a))

        The counterfactual baseline averages over one agent's actions under its
        bounded policy, holding the other agents' actions fixed. The detached
        advantage weights the log probability of the chosen action.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions used for logging.
            episode_num (int): Training episodes completed before collection. The optional
                episode clock affects hard critic copies only. Exploration weights
                are recorded separately on the batch.

        Returns:
            None: No value is returned.
        """

        mask = transition_mask(batch)
        # Read validity once per batch instead of synchronizing the device at
        # every timestep. A final observation alone never triggers an update.
        active = mask.squeeze(-1).bool().any(dim=0).tolist()
        valid_steps = [t for t, valid in enumerate(active) if valid]
        if not valid_steps:
            return

        rewards = batch["reward"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()

        # A recorded action can serve the actor at t and the target critic
        # for t-1. The runners also choose a final joint action at a cutoff.
        # Keep that action only when the estimator bootstraps there, even for
        # a short episode ending before the batch's final column. Padded
        # indices must be replaced before gather, without mutating replay.
        valid = mask.bool()
        needed = th.cat((valid, th.zeros_like(valid[:, :1])), dim=1)
        uses_successor = self.args.return_estimator == "td_lambda" or self.args.q_nstep > 0
        if self.args.add_value_last_step and self.args.gamma != 0.0 and uses_successor:
            needed[:, 1:] |= valid & ~terminated.bool()
        actions = batch["actions"].masked_fill(~needed.unsqueeze(-1), 0)

        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, mask)

        q_vals, critic_train_stats = self._train_critic(
            batch, rewards, terminated, actions, mask, valid_steps
        )
        mask = mask.expand(-1, -1, self.n_agents).reshape(-1)
        actions = actions[:, :-1]

        # Forward reproduces the bounded policy used at collection. Its gradient
        # includes the (1 - epsilon) factor on the learned action probabilities.
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length - 1):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Flatten (B, T, N, A) to (B*T*N, A). Average Q over this agent
        # changing its action while teammates keep their recorded actions.
        # Detach the counterfactual baseline from the policy objective.
        q_vals = q_vals.reshape(-1, self.n_actions)
        pi = mac_out.view(-1, self.n_actions)
        baseline = (pi * q_vals).sum(-1).detach()

        # Calculate policy grad with mask
        q_taken = th.gather(q_vals, dim=1, index=actions.reshape(-1, 1)).squeeze(1)
        pi_taken = th.gather(pi, dim=1, index=actions.reshape(-1, 1)).squeeze(1)
        pi_taken[mask == 0] = 1.0
        log_pi_taken = th.log(pi_taken)

        # The sampled action is credited relative to its counterfactual baseline;
        # the critic is trained separately and receives no actor-loss gradients.
        advantages = (q_taken - baseline).detach()

        entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)
        coma_loss = (
            -((advantages * log_pi_taken + self.args.entropy_coef * entropy) * mask).sum()
            / mask.sum()
        )

        # Optimise agents
        self.agent_optimiser.zero_grad()
        coma_loss.backward()
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        grad_norm = clip_grad_norm(
            self.agent_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.agent_optimiser.step()

        self.learner_updates += 1
        # PyMARL delays the check until after the actor step. Batch mode has
        # just one critic step, so this is also its only possible boundary.
        if self.critic_update_mode != "sequential":
            self.target_schedule.after_critic_update(
                self.critic_training_steps, self._update_targets_hard
            )
        self.target_schedule.after_update(
            episode_num,
            self.learner_updates,
            self._update_targets_hard,
            self._update_targets_soft,
        )

        if log_now:
            for key, value in critic_train_stats.items():
                self.logger.log_stat(key, value.item(), t_env)
            self.logger.log_stat(
                "advantage_mean", (advantages * mask).sum().item() / mask.sum().item(), t_env
            )
            self.logger.log_stat("coma_loss", coma_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat(
                "pi_max", (pi.max(dim=1)[0] * mask).sum().item() / mask.sum().item(), t_env
            )
            self.log_stats_t = t_env

    @th.no_grad()
    def _critic_targets(
        self,
        batch: EpisodeBatch,
        rewards: Tensor,
        terminated: Tensor,
        actions: Tensor,
        mask: Tensor,
    ) -> Tensor:
        r"""Build COMA's action-value targets before optional return normalization.

        Foerster et al. (Eq. 2) mix n-step returns. For an interior transition
        the backward recursion is

        .. math::

            G_t^\lambda = r_t + \gamma \left[(1-\lambda)\bar Q_{t+1}
                          + \lambda G_{t+1}^\lambda\right].

        Both terms stop at true termination. At a time limit they share the final
        action value when add_value_last_step is enabled. The EPyMARL alternative
        uses one horizon of q_nstep rewards followed by the allowed bootstrap.
        Both train the same critic and leave the actor's counterfactual baseline intact.

        Args:
            batch: Collected observations, including the final bootstrap observation.
            rewards: Team rewards shaped (batch, time, 1) after optional scaling.
            terminated: True terminal flags with the same shape as rewards.
            actions: Recorded indices shaped (batch, time + 1, agents, 1).
            mask: Valid transitions shaped (batch, time, 1), including terminal rewards.

        Returns:
            Detached targets shaped (batch, time, agents) on the learner device.
            Padding contributes no target or continuation.
        """
        # Both estimators bootstrap from the recorded joint action. The policy
        # average over alternative actions belongs only to the actor's baseline.
        target_q = self.target_critic(batch)
        taken = th.gather(target_q, dim=3, index=actions).squeeze(3)
        if self.args.standardise_returns:
            # Recover reward units with the moments from before this update.
            taken = taken * self.ret_ms.scale + self.ret_ms.mean

        if self.args.return_estimator == "td_lambda":
            return td_lambda_returns(
                rewards,
                terminated,
                mask,
                taken,
                self.args.gamma,
                self.args.td_lambda,
                add_value_last_step=self.args.add_value_last_step,
            )
        return self.nstep_returns(rewards, mask, taken, self.args.q_nstep, terminated=terminated)

    def _train_critic(
        self,
        batch: EpisodeBatch,
        rewards: Tensor,
        terminated: Tensor,
        actions: Tensor,
        mask: Tensor,
        valid_steps: Sequence[int],
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Fit one fixed set of returns and supply detached action values to the actor.

        Foerster et al. (Appendix B and Algorithm 1) build TD(lambda) targets
        before the reverse sweep. Later transitions are fitted first, so their
        gradients have already changed the online critic when it reaches an
        earlier transition. A mid-sweep copy only affects future batches. The
        algorithm places advantage computation after critic training. We read
        this as evaluating all actions with the final fitted critic.

        PyMARL's COMALearner._train_critic saves Q_t just before fitting t.
        Its actor therefore sees a different critic snapshot at each time.
        PyMARL checks the target interval once after the actor step, even if
        the critic crossed the threshold earlier in the sweep.

        EPyMARL's COMALearner._train_critic evaluates all transitions at the
        same weights and fits a single masked loss. The actor reuses those
        pre-update values. The estimator is independent of the update mode,
        so batch training also supports this project's previous TD(lambda) setup.

        Args:
            batch: Collected trajectories including the bootstrap observation.
            rewards: Optionally standardized rewards shaped (batch, time, 1).
            terminated: True terminal flags with the same shape as rewards.
            actions: Recorded indices shaped (batch, time + 1, agents, 1).
            mask: Valid transitions shaped (batch, time, 1).
            valid_steps: Increasing indices with at least one valid transition.

        Returns:
            Actor values shaped (batch, time, agents, actions) and scalar training
            statistics. Losses weight each valid agent transition equally across
            the batch. Gradient norms are averaged over actual optimizer steps.
        """
        targets = self._critic_targets(batch, rewards, terminated, actions, mask)
        if self.args.standardise_returns:
            targets = self.ret_ms.update_and_normalize(targets, mask)

        actions = actions[:, :-1]
        mask = mask.expand_as(targets)
        if self.critic_update_mode == "batch":
            q_vals = self.critic(batch)[:, :-1]
            grad_norm = self._critic_step(q_vals, actions, targets, mask)
            q_vals = q_vals.detach()
        else:
            # Cache detached predictions for the fit diagnostics and PyMARL's
            # actor. No per-step computation graphs survive in the cache.
            q_vals = targets.new_zeros((*targets.shape, self.n_actions))
            norms = []
            for t in reversed(valid_steps):
                ts = slice(t, t + 1)
                q_t = self.critic(batch, t=t)
                q_vals[:, ts] = q_t.detach()
                norms.append(self._critic_step(q_t, actions[:, ts], targets[:, ts], mask[:, ts]))
            grad_norm = th.stack(norms).mean()

        # Keep reductions on the learner device until the caller logs the batch.
        q_taken = q_vals.gather(3, actions).squeeze(3)
        errors = (q_taken - targets) * mask
        count = mask.sum()
        stats = {
            "critic_loss": errors.square().sum() / count,
            "critic_grad_norm": grad_norm,
            "td_error_abs": errors.abs().sum() / count,
            "q_taken_mean": (q_taken * mask).sum() / count,
            "target_mean": (targets * mask).sum() / count,
        }
        if self.critic_update_mode == "sequential":
            with th.no_grad():
                q_vals = self.critic(batch)[:, :-1]
        return q_vals, stats

    def _critic_step(
        self, q_vals: Tensor, actions: Tensor, targets: Tensor, mask: Tensor
    ) -> Tensor:
        """Take one clipped critic step over a timestep or a whole rollout.

        Args:
            q_vals: Online predictions shaped (batch, time, agents, actions).
            actions: Recorded indices shaped (batch, time, agents, 1).
            targets: Fixed returns shaped (batch, time, agents).
            mask: Valid agent transitions with the same shape as targets. At
                least one agent transition must be valid in this slice.

        Returns:
            Total gradient norm before clipping. Each successful optimizer step
            advances the critic counter once, independent of the episode count.
        """
        q_taken = q_vals.gather(3, actions).squeeze(3)
        loss = ((q_taken - targets) * mask).square().sum() / mask.sum()
        self.critic_optimiser.zero_grad()
        loss.backward()
        grad_norm = clip_grad_norm(
            self.critic_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
        )
        self.critic_optimiser.step()
        self.critic_training_steps += 1
        if self.critic_update_mode == "sequential":
            self.target_schedule.after_critic_update(
                self.critic_training_steps, self._update_targets_hard
            )
        return grad_norm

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
        counters = {
            "critic_training_steps": self.critic_training_steps,
            self.target_schedule.counter_name: self.target_schedule.last_update,
        }
        # Batch mode has one critic step per learner update and retains the
        # existing checkpoint layout. Sequential fits need both totals.
        if self.critic_update_mode != "batch":
            counters["learner_updates"] = self.learner_updates
        save_delayed_state(path, counters, critic=self.target_critic)

    def load_models(self, path: str) -> None:
        """Check model settings before restoring networks, optimizers and running moments.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            Restores delayed networks and the hard-copy counter in its saved unit.
            Only a training resume restores the actor and critic optimizer histories.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Model settings, normalization, optimizer family or target clock
                are incompatible.
            RuntimeError: Model parameters are incompatible with the learner.
        """
        checkpoint_metadata.validate(path, self.args)
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            load_states(path, {"return_normalization.th": self.ret_ms})
        self.mac.load_models(path)
        load_states(path, {"critic.th": self.critic})
        # Standalone evaluation also covers replay and video capture. Existing
        # Adam-trained policies can run under the new RMSprop default because
        # these paths never step or resave an optimizer.
        if not (self.args.evaluate or self.args.save_replay or self.args.save_video):
            load_states(
                path,
                {"agent_opt.th": self.agent_optimiser, "critic_opt.th": self.critic_optimiser},
            )
        names = ("critic_training_steps",)
        if self.critic_update_mode != "batch":
            names += ("learner_updates",)
        counters = load_delayed_state(
            path,
            counter_names=names,
            target_schedule=self.target_schedule,
            critic=self.target_critic,
        )
        self.critic_training_steps = counters["critic_training_steps"]
        self.learner_updates = (
            self.critic_training_steps
            if self.critic_update_mode == "batch"
            else counters["learner_updates"]
        )
