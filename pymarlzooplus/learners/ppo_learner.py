# code heavily adapted from https://github.com/AnujMahajanOxf/MAVEN

from __future__ import annotations

import copy
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Union

import torch as th
from torch.optim import Adam

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.utils.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.config_utils import validate_ppo_epochs
from pymarlzooplus.utils.learner_utils import train_value_critic
from pymarlzooplus.utils.rl_utils import nstep_returns
from pymarlzooplus.utils.torch_utils import preserve_optimizer_bindings, soft_update, to_cuda

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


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
        """
        validate_ppo_epochs(args.ppo_epochs)
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.logger = logger

        self.mac = mac
        self.old_mac = copy.deepcopy(mac)
        self.agent_params = list(mac.parameters())
        self.agent_optimiser = Adam(params=self.agent_params, lr=args.lr)

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.critic_params = list(self.critic.parameters())
        self.critic_optimiser = Adam(params=self.critic_params, lr=args.lr)

        self.last_target_update_step = 0
        self.critic_training_steps = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Run clipped policy-ratio updates and value-baseline fitting for the configured PPO
        epochs.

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

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :-1].float()
        # Both observations must exist: filled also marks the final observation,
        # which has no outgoing reward transition in a shorter collected episode.
        mask = (batch["filled"][:, :-1] * batch["filled"][:, 1:]).float()
        # Retain the terminal reward; only a following transition is invalidated.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        actions = actions[:, :-1]
        if self.args.standardise_rewards:
            self.rew_ms.update(rewards[mask.squeeze(-1).bool()])
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        mask = mask.repeat(1, 1, self.n_agents)
        critic_mask = mask.clone()

        with th.no_grad():
            old_mac_out = []
            self.old_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length - 1):
                agent_outs = self.old_mac.forward(batch, t=t)
                old_mac_out.append(agent_outs)
            old_mac_out = th.stack(old_mac_out, dim=1)  # Concat over time
            old_pi = old_mac_out
            old_pi[mask == 0] = 1.0

            old_pi_taken = th.gather(old_pi, dim=3, index=actions).squeeze(3)
            old_log_pi_taken = th.log(old_pi_taken + 1e-10)

        for k in range(self.args.ppo_epochs):
            mac_out = []
            self.mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length - 1):
                agent_outs = self.mac.forward(batch, t=t)
                mac_out.append(agent_outs)
            mac_out = th.stack(mac_out, dim=1)  # Concat over time

            pi = mac_out
            advantages, critic_train_stats = self.train_critic_sequential(
                self.critic, self.target_critic, batch, rewards, critic_mask
            )
            advantages = advantages.detach()

            # Calculate policy grad with mask
            pi[mask == 0] = 1.0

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
                / mask.sum()
            )

            # Optimise agents
            self.agent_optimiser.zero_grad()
            pg_loss.backward()
            grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
            self.agent_optimiser.step()

        self.old_mac.load_state(self.mac)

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
            self.logger.log_stat("pg_loss", pg_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat(
                "pi_max", (pi.max(dim=-1)[0] * mask).sum().item() / mask.sum().item(), t_env
            )
            self.log_stats_t = t_env

    def train_critic_sequential(
        self,
        critic: Module,
        target_critic: Module,
        batch: EpisodeBatch,
        rewards: Tensor,
        mask: Tensor,
    ) -> Tuple[Tensor, Dict[str, List[float]]]:
        """Fit the value critic to bootstrapped n-step returns and return masked TD errors and
        logging statistics.

        Args:
            critic (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            target_critic (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            rewards (Tensor): Rewards aligned with the sampled transitions; singleton trailing
                axes support broadcasting across agents.
            mask (Tensor): Validity or recurrent-boundary indicators. Zero entries suppress
                padded transitions or reset the corresponding hidden state.

        Returns:
            Tuple[Tensor, Dict[str, List[float]]]: Critic-derived action values or masked
                temporal-difference errors, followed by accumulated critic diagnostics.
        """

        # Optimise critic
        return train_value_critic(
            critic,
            target_critic,
            batch,
            rewards,
            mask,
            optimizer=self.critic_optimiser,
            parameters=self.critic_params,
            grad_norm_clip=self.args.grad_norm_clip,
            build_returns=partial(
                self.nstep_returns,
                nsteps=self.args.q_nstep,
                terminated=batch["terminated"][:, :-1],
            ),
            return_statistics=self.ret_ms if self.args.standardise_returns else None,
        )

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
        """Save models, optimizers and each enabled normalizer's complete running history.

        Args:
            path: Existing checkpoint directory created and owned by the caller.

        Returns:
            None: Saves delayed networks, refresh counters and enabled moments without
            changing live weights or statistics. Reward moments use ``reward_normalization.th``;
            return moments use ``return_normalization.th`` when enabled.

        Raises:
            OSError: A checkpoint file cannot be created or written.
        """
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
        """Restore the actor, PPO reference, critic, optimizers and required running moments.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            The PPO reference policy receives the loaded actor's weights in independent
            storage for legacy checkpoints. New checkpoints restore the saved reference,
            delayed critic and update counters.

        Raises:
            FileNotFoundError: A required checkpoint file, including enabled normalization,
                is absent. Missing running statistics never fall back to fresh moments.
            ValueError: Normalization state is malformed or has incompatible feature dimensions.
            RuntimeError: Model or optimizer state is incompatible with the learner.
        """
        if self.args.standardise_rewards:
            load_states(path, {"reward_normalization.th": self.rew_ms})
        if self.args.standardise_returns:
            load_states(path, {"return_normalization.th": self.ret_ms})
        self.mac.load_models(path)
        # train() ends with this reference matching the actor. Reconstruct that snapshot
        # before the first resumed probability ratios, then keep it fixed across PPO epochs.
        self.old_mac.load_state(self.mac)
        load_states(path, {"critic.th": self.critic})
        # Legacy checkpoints start from the corresponding online weights.
        self.target_critic.load_state_dict(self.critic.state_dict())
        load_states(
            path, {"agent_opt.th": self.agent_optimiser, "critic_opt.th": self.critic_optimiser}
        )
        counters = load_delayed_state(path, critic=self.target_critic, policy=self.old_mac.agent)
        self.critic_training_steps = counters.get("critic_training_steps", 0)
        self.last_target_update_step = counters.get("last_target_update_step", 0)
