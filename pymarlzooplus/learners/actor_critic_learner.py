# code heavily adapted from https://github.com/AnujMahajanOxf/MAVEN

from __future__ import annotations

import copy
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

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
from pymarlzooplus.utils.learning.learner_utils import (
    TargetUpdateSchedule,
    log_actor_critic_stats,
    train_value_critic,
)
from pymarlzooplus.utils.learning.rl_utils import nstep_returns
from pymarlzooplus.utils.runtime.config_utils import (
    validate_critic_type,
    validate_eoi_config,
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
    from torch.nn import Module

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.modules.explorers.eoi_explorer import eoiExplorer
    from pymarlzooplus.utils.logger_utils import Logger


class actorcriticLearner:
    """Advantage actor-critic updates with a separately trained value baseline.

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
    explorer: eoiExplorer  # Shared with the runner when the EOI preset is active.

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
            AssertionError: Invalid critic, weight, normalization, schedule or EOI setting.
        """
        validate_critic_type("actor_critic_learner", args.critic_type)
        validate_policy_loss_weights(args)
        validate_running_normalization(args)
        self.args = args
        self.target_schedule: TargetUpdateSchedule = TargetUpdateSchedule(args)
        if args.name == "eoi":
            # Direct construction bypasses Sacred. Store the effective mode so
            # default and explicit shaping checkpoints have the same metadata.
            args.eoi_mode = validate_eoi_config(args)
        self.eoi_mode: Optional[str] = args.eoi_mode if args.name == "eoi" else None
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.logger = logger

        self.mac = mac
        self.agent_params = list(mac.parameters())
        self.agent_optimiser = learner_optimizer(args, self.agent_params)

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.critic_params = list(self.critic.parameters())
        self.critic_optimiser = learner_optimizer(args, self.critic_params)

        self.critic_training_steps: int = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            # Shaped rewards are per agent. Preserve separate moments for each identity.
            width = self.n_agents if self.eoi_mode == "reward_shaping" else 1
            self.rew_ms = RunningMeanStd(shape=(width,), device=device)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Update the value baseline, then optimize masked advantage-weighted policy log
        probabilities and entropy.

        MAA2C shaping adds an agent-specific identity bonus before computing
        returns. In exploration mode, forced actions still train the critic
        and explorer but have no direct policy-gradient or entropy term.

        The final state is reserved for bootstrapping. By default, one trained batch
        advances the target critic's schedule once, even when EOI masks the entire
        actor update. Empty batches advance neither the critic nor its schedule.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Training episodes completed before collection. Used for
                hard copies when target_update_unit is episodes. Repeated learner
                updates from the same collection receive the same count.

        Returns:
            None: No value is returned.
        """

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        mask = transition_mask(batch)

        # No experiences to train on in this minibatch
        if mask.sum() == 0:
            self.logger.log_stat("Mask_Sum_Zero", 1, t_env)
            self.logger.console_logger.error(
                "Actor Critic Learner: mask.sum() == 0 at t_env {}".format(t_env)
            )
            return

        if self.eoi_mode == "reward_shaping":
            # Adapt Jiang and Lu's MAAC reward to MAA2C. Broadcast the team
            # reward [B,T,1] across distinct P(i | o_t^i) scores [B,T,N].
            # Keep the stored task reward intact for future updates and reporting.
            scores = self.explorer.get_intrinsic_rewards(batch)
            rewards = rewards + float(self.args.eoi_intrinsic_reward_coef) * scores
        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, mask)

        # All agents share a transition mask. Explorer overrides affect
        # only the actor below and leave this critic mask unchanged.
        mask = mask.expand(-1, -1, self.n_agents)

        # Initialize the hidden states for the first timestep
        self.mac.init_hidden(batch.batch_size)

        # Compute forward passes for each agent
        mac_out = []
        for t in range(batch.max_seq_length - 1):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        pi = mac_out
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        advantages, critic_train_stats = self.train_critic_sequential(
            self.critic,
            self.target_critic,
            batch,
            rewards,
            mask,
            collect_stats=log_now,
        )

        # Detach advantages from the computational graph
        advantages = advantages.detach()

        if self.eoi_mode == "exploration":
            mask = mask.masked_fill(batch["eoi_override"][:, :-1, :, 0], 0.0)
        actor_count = mask.sum().clamp_min(1)
        # An ignored decision has no required policy index. Replace its
        # placeholder before gather, keeping the recorded joint action intact.
        invalid = mask.unsqueeze(-1) == 0
        actions = batch["actions"][:, :-1].masked_fill(invalid, 0)
        pi.masked_fill_(invalid, 1.0)
        pi_taken = th.gather(pi, dim=3, index=actions).squeeze(3)
        log_pi_taken = th.log(pi_taken + 1e-10)

        # Sum over A actions: entropy, log_pi_taken, advantages, and the
        # expanded validity mask all have shape (B, T, N).
        entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)

        # Minimize the negative advantage-weighted log likelihood. The entropy
        # bonus encourages exploration; divide only by valid agent transitions.
        pg_loss = (
            -((advantages * log_pi_taken + self.args.entropy_coef * entropy) * mask).sum()
            / actor_count
        )

        # Optimise agents
        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        grad_norm = clip_grad_norm(
            self.agent_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        # An empty actor batch must not trigger an optimizer momentum update.
        if self.eoi_mode != "exploration" or mask.any():
            self.agent_optimiser.step()

        self.critic_training_steps += 1
        self.target_schedule.after_update(
            episode_num,
            self.critic_training_steps,
            self._update_targets_hard,
            self._update_targets_soft,
        )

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

    def train_critic_sequential(
        self,
        critic: Module,
        target_critic: Module,
        batch: EpisodeBatch,
        rewards: Tensor,
        mask: Tensor,
        *,
        collect_stats: bool = True,
    ) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
        """Fit the value critic to bootstrapped n-step returns and return masked TD errors and
        logging statistics.

        Args:
            critic (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            target_critic (Module): Neural-network module participating in the operation; target
                modules provide detached learning targets where used.
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            rewards: Team rewards [batch, transitions, 1] or per-agent shaped
                rewards [batch, transitions, agents] for EOI.
            mask (Tensor): Validity or recurrent-boundary indicators. Zero entries suppress
                padded transitions or reset the corresponding hidden state.
            collect_stats: Whether this update will log critic metrics.

        Returns:
            Masked temporal-difference errors and detached critic diagnostics.
            The diagnostics are empty when logging is skipped.
        """

        return train_value_critic(
            critic,
            target_critic,
            batch,
            rewards,
            mask,
            optimizer=self.critic_optimiser,
            parameters=self.critic_params,
            grad_norm_clip=self.args.grad_norm_clip,
            use_grad_norm_clip=self.args.use_grad_norm_clip,
            build_returns=partial(
                self.nstep_returns,
                nsteps=self.args.q_nstep,
                terminated=batch["terminated"][:, :-1],
            ),
            return_statistics=self.ret_ms if self.args.standardise_returns else None,
            collect_stats=collect_stats,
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
