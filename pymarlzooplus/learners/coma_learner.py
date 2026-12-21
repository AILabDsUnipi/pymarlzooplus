from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple, Union

import torch as th
from torch.optim import Adam

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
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
from pymarlzooplus.utils.runtime.config_utils import validate_coma_returns
from pymarlzooplus.utils.torch_utils import preserve_optimizer_bindings, soft_update, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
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
            AssertionError: The return estimator or target schedule is invalid.
        """
        validate_coma_returns(args)
        self.args = args
        self.target_schedule: TargetUpdateSchedule = TargetUpdateSchedule(args)
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.mac = mac
        self.logger = logger

        self.critic_training_steps: int = 0

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.agent_params = list(mac.parameters())
        self.critic_params = list(self.critic.parameters())

        self.agent_optimiser = Adam(params=self.agent_params, lr=args.lr)
        self.critic_optimiser = Adam(params=self.critic_params, lr=args.lr)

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

        # Get the relevant quantities
        bs = batch.batch_size
        max_t = batch.max_seq_length
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :-1].float()
        # Both observations must exist: filled also marks the final observation,
        # which has no outgoing reward transition in a shorter collected episode.
        mask = (batch["filled"][:, :-1] * batch["filled"][:, 1:]).float()
        # Retain the terminal reward; only a following transition is invalidated.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"][:, :-1]

        if self.args.standardise_rewards:
            self.rew_ms.update(rewards[mask.squeeze(-1).bool()])
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        critic_mask = mask.clone()
        mask = mask.repeat(1, 1, self.n_agents).view(-1)

        q_vals, critic_train_stats = self._train_critic(
            batch, rewards, terminated, actions, avail_actions, critic_mask, bs, max_t
        )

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
        grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
        self.agent_optimiser.step()

        self.critic_training_steps += 1
        self.target_schedule.after_update(
            episode_num,
            self.critic_training_steps,
            self._update_targets_hard,
            self._update_targets_soft,
        )

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            ts_logged = len(critic_train_stats["critic_loss"])
            for key in [
                "critic_loss",
                "critic_grad_norm",
                "td_error_abs",
                "q_taken_mean",
                "target_mean",
            ]:
                self.logger.log_stat(key, sum(critic_train_stats[key]) / ts_logged, t_env)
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
            taken = taken * th.sqrt(self.ret_ms.var) + self.ret_ms.mean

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
        avail_actions: Tensor,
        mask: Tensor,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor],
        max_t: int,
    ) -> Tuple[Tensor, Dict[str, List[float]]]:
        """Fit the counterfactual critic to return targets and collect action values and training
        diagnostics.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            rewards (Tensor): Rewards aligned with the sampled transitions; singleton trailing
                axes support broadcasting across agents.
            terminated (Tensor): True-terminal indicators. The terminal reward is retained
                without a successor value; time-limit truncations may still bootstrap.
            actions (Tensor): Joint or per-agent actions aligned with the sampled episode and
                time axes.
            avail_actions (Tensor): Legal-action indicator with the same leading axes and final
                action axis as the policy scores; zero marks an unavailable action. Accepted for
                interface compatibility; this implementation does not read it directly.
            mask (Tensor): Validity or recurrent-boundary indicators. Zero entries suppress
                padded transitions or reset the corresponding hidden state.
            bs (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous slice, or
                explicit index collection selecting batch/time entries. Accepted for interface
                compatibility; this implementation does not read it directly.
            max_t (int): Number of stored time positions. Complete episode batches include one
                additional bootstrap observation. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            Live action values for the counterfactual baseline and critic diagnostics.
        """
        targets = self._critic_targets(batch, rewards, terminated, actions, mask)
        if self.args.standardise_returns:
            self.ret_ms.update(targets[mask.squeeze(-1).bool()])
            targets = (targets - self.ret_ms.mean) / th.sqrt(self.ret_ms.var)

        running_log = {
            "critic_loss": [],
            "critic_grad_norm": [],
            "td_error_abs": [],
            "target_mean": [],
            "q_taken_mean": [],
        }

        actions = actions[:, :-1]
        q_vals = self.critic(batch)[:, :-1]
        q_taken = th.gather(q_vals, dim=3, index=actions).squeeze(3)

        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = q_taken - targets.detach()
        # Count each agent's valid scalar TD target once, including in the critic loss.
        mask = mask.expand_as(td_error)
        masked_td_error = td_error * mask

        # Like EPyMARL, fit one critic over all valid timesteps in one step.
        # Foerster et al. (Appendix B) and PyMARL train the feed-forward critic
        # backwards, one step per valid timestep. Changing a copy interval alone
        # cannot reproduce that optimizer trajectory.
        loss = (masked_td_error**2).sum() / mask.sum()
        self.critic_optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
        self.critic_optimiser.step()

        running_log["critic_loss"].append(loss.item())
        running_log["critic_grad_norm"].append(grad_norm.item())
        mask_elems = mask.sum().item()
        running_log["td_error_abs"].append((masked_td_error.abs().sum().item() / mask_elems))
        running_log["q_taken_mean"].append((q_taken * mask).sum().item() / mask_elems)
        running_log["target_mean"].append((targets * mask).sum().item() / mask_elems)

        return q_vals, running_log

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
        save_delayed_state(
            path,
            {
                "critic_training_steps": self.critic_training_steps,
                self.target_schedule.counter_name: self.target_schedule.last_update,
            },
            critic=self.target_critic,
        )

    def load_models(self, path: str) -> None:
        """Check model settings before restoring networks, optimizers and running moments.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            Restores delayed networks and the hard-copy counter in its saved unit.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Model settings, normalization state or target clock are incompatible.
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
            counter_names=("critic_training_steps",),
            target_schedule=self.target_schedule,
            critic=self.target_critic,
        )
        self.critic_training_steps = counters["critic_training_steps"]
