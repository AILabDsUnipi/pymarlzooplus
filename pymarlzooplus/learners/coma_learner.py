from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple, Union

import torch as th
from torch.optim import Adam

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.modules.critics import REGISTRY as critic_registry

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
        """
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.mac = mac
        self.logger = logger

        self.last_target_update_step = 0
        self.critic_training_steps = 0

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

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

        .. math::

            A^a(s,\mathbf{u})=Q(s,\mathbf{u})-\sum_{u^a}\pi^a(u^a\mid\tau^a)Q(s,(\mathbf{u}^{-a},u^a))

        The counterfactual baseline marginalizes only the selected agent action, holding the
        other agents actions fixed. The resulting detached advantage weights that agent
        taken-action log probability.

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
        bs = batch.batch_size
        max_t = batch.max_seq_length
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        # A terminal transition still contributes a loss. Its termination flag masks
        # the following transition; filled separately excludes padding.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"][:, :-1]

        if self.args.standardise_rewards:
            self.rew_ms.update(rewards)
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        critic_mask = mask.clone()
        mask = mask.repeat(1, 1, self.n_agents).view(-1)

        q_vals, critic_train_stats = self._train_critic(
            batch, rewards, terminated, actions, avail_actions, critic_mask, bs, max_t
        )

        actions = actions[:, :-1]

        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length - 1):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Calculated baseline
        q_vals = q_vals.reshape(-1, self.n_actions)
        pi = mac_out.view(-1, self.n_actions)
        baseline = (pi * q_vals).sum(-1).detach()

        # Calculate policy grad with mask
        q_taken = th.gather(q_vals, dim=1, index=actions.reshape(-1, 1)).squeeze(1)
        pi_taken = th.gather(pi, dim=1, index=actions.reshape(-1, 1)).squeeze(1)
        pi_taken[mask == 0] = 1.0
        log_pi_taken = th.log(pi_taken)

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
            self.logger.log_stat("coma_loss", coma_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat(
                "pi_max", (pi.max(dim=1)[0] * mask).sum().item() / mask.sum().item(), t_env
            )
            self.log_stats_t = t_env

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
            terminated (Tensor): True-terminal indicators. Time-limit truncations retain
                bootstrap values when the runner distinguishes them from terminals. Accepted for
                interface compatibility; this implementation does not read it directly.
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
            Tuple[Tensor, Dict[str, List[float]]]: Critic-derived action values or masked
                temporal-difference errors, followed by accumulated critic diagnostics.
        """
        # Optimise critic
        with th.no_grad():
            target_q_vals = self.target_critic(batch)

        targets_taken = th.gather(target_q_vals, dim=3, index=actions).squeeze(3)

        if self.args.standardise_returns:
            targets_taken = targets_taken * th.sqrt(self.ret_ms.var) + self.ret_ms.mean

        targets = self.nstep_returns(rewards, mask, targets_taken, self.args.q_nstep)

        if self.args.standardise_returns:
            self.ret_ms.update(targets)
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
        masked_td_error = td_error * mask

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
        self, rewards: Tensor, mask: Tensor, values: Tensor, nsteps: int
    ) -> Tensor:
        r"""Accumulate discounted rewards and bootstrap values for the configured n-step horizon.

        Masks exclude unavailable transitions; the final stored state supplies values beyond the
        last reward-bearing timestep.

        .. math::

            R_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k m_{t+k}r_{t+k}+\gamma^n m_{t+n}V_{t+n}

        This expression applies when the full n-step window exists. The loop stops at the stored
        reward boundary; add_value_last_step controls whether the final observation contributes
        an extra bootstrap term. The supplied mask suppresses invalid reward/value terms.

        Args:
            rewards (Tensor): Rewards aligned with the sampled transitions; singleton trailing
                axes support broadcasting across agents.
            mask (Tensor): Validity or recurrent-boundary indicators. Zero entries suppress
                padded transitions or reset the corresponding hidden state.
            values (Tensor): Value estimates aligned with the batch transitions; stored behavior
                values anchor clipped value updates.
            nsteps (int): Number of reward steps accumulated before the value bootstrap in the
                return target.

        Returns:
            Tensor: Return or advantage targets aligned with valid episode transitions.
        """
        nstep_values = th.zeros_like(values[:, :-1])
        for t_start in range(rewards.size(1)):
            nstep_return_t = th.zeros_like(values[:, 0])
            for step in range(nsteps + 1):
                t = t_start + step
                if t >= rewards.size(1):
                    break
                elif step == nsteps:
                    nstep_return_t += self.args.gamma**step * values[:, t] * mask[:, t]
                elif t == rewards.size(1) - 1 and self.args.add_value_last_step:
                    nstep_return_t += self.args.gamma**step * rewards[:, t] * mask[:, t]
                    nstep_return_t += self.args.gamma ** (step + 1) * values[:, t + 1]
                else:
                    nstep_return_t += self.args.gamma**step * rewards[:, t] * mask[:, t]
            nstep_values[:, t_start, :] = nstep_return_t
        return nstep_values

    def _update_targets_hard(self) -> None:
        """Copy live network parameters into the corresponding target networks.

        Returns:
            None: No value is returned.
        """
        self.target_critic.load_state_dict(self.critic.state_dict())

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
        for target_param, param in zip(
            self.target_critic.parameters(), self.critic.parameters()
        ):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: No value is returned.
        """
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()

    def save_models(self, path: str) -> None:
        """Save the learner's model and optimizer state dictionaries in the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.save_models(path)
        th.save(self.critic.state_dict(), "{}/critic.th".format(path))
        th.save(self.agent_optimiser.state_dict(), "{}/agent_opt.th".format(path))
        th.save(self.critic_optimiser.state_dict(), "{}/critic_opt.th".format(path))

    def load_models(self, path: str) -> None:
        """Restore the learner's saved model and optimizer states from the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.mac.load_models(path)
        self.critic.load_state_dict(
            th.load("{}/critic.th".format(path), map_location=lambda storage, loc: storage)
        )
        # Not quite right, but I don't want to save target networks
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.agent_optimiser.load_state_dict(
            th.load("{}/agent_opt.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.critic_optimiser.load_state_dict(
            th.load("{}/critic_opt.th".format(path), map_location=lambda storage, loc: storage)
        )
