# code heavily adapted from https://github.com/oxwhirl/facmac/

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import torch as th

from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_mask,
)
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.controllers.maddpg_controller import gumbel_softmax
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.learning.rl_utils import one_step_returns
from pymarlzooplus.utils.runtime.config_utils import (
    validate_maddpg_logit_penalty,
    validate_maddpg_teammate_actions,
    validate_running_normalization,
    validate_target_interval_or_tau,
)
from pymarlzooplus.utils.torch_utils import (
    clip_grad_norm,
    preserve_optimizer_bindings,
    promote_fp16,
    soft_update,
    to_cuda,
)

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.utils.logger_utils import Logger


class maddpgLearner:
    """Discrete MADDPG actor and centralized critic updates using target networks.

    Args:
        mac: MADDPG controller providing shared or independent actors and their logits.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    supports_per = True

    def __init__(
        self,
        mac: maddpgController,
        scheme: Dict[str, Dict[str, Any]],
        logger: Logger,
        args: SimpleNamespace,
    ) -> None:
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.

        Args:
            mac: MADDPG controller providing shared or independent actors and their logits.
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
            AssertionError: Invalid teammate mode, logit penalty, normalization, critic input
                or target update.
        """
        validate_target_interval_or_tau(args.target_update_interval_or_tau)
        validate_maddpg_logit_penalty(args.actor_logit_l2_coef)
        validate_maddpg_teammate_actions(args.actor_teammate_actions)
        self._use_replay_teammates: bool = args.actor_teammate_actions == "replay"
        validate_running_normalization(args)
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.logger = logger

        self.mac = mac
        self.target_mac = copy.deepcopy(self.mac)
        self.agent_params = list(mac.parameters())

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)
        self.critic_params = list(self.critic.parameters())

        self.agent_optimiser = learner_optimizer(args, self.agent_params)
        self.critic_optimiser = learner_optimizer(args, self.critic_params)

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.last_target_update_episode = 0

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

        self.is_image = self.mac.is_image
        assert self.critic.is_image == self.is_image, "Critic and MAC must have the same input type"

    def _actor_joint_actions(self, policy: Tensor, replay: Tensor) -> Tensor:
        """Build the joint action used to optimize each focal agent's policy.

        Lowe et al. (Eq. 5) and OpenAI's MADDPG p_train replace only action i in
        the recorded joint action when evaluating Q_i. In current_policy mode,
        all rows reuse the same fresh samples, with teammates held fixed.

        Args:
            policy: Straight-through Gumbel samples shaped (batch, time, N, A).
            replay: Recorded one-hot actions from the same transitions and device,
                also shaped (batch, time, N, A). Both exclude the bootstrap slot.

        Returns:
            Tensor: Joint actions shaped (batch, time, N, N*A). Row i propagates
                gradients only through action i. Shared actors accumulate these
                contributions across rows. Separate actors receive their own.
        """
        teammates = replay if self._use_replay_teammates else policy
        # Broadcast over (focal agent i, action owner j, action feature).
        # Detach the context before selection so only i == j keeps a gradient.
        agents = th.arange(self.n_agents, device=policy.device)
        own = agents[:, None] == agents[None, :]
        joint = th.where(
            own.unsqueeze(-1),
            policy.unsqueeze(2),
            teammates.detach().unsqueeze(2),
        )
        return joint.flatten(start_dim=3)

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Optional[ndarray]:
        r"""Fit the centralized critic and update discrete actors through the Gumbel-Softmax
        estimator.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

        Each replay row starts an independent episode with zero recurrent state. Target actors
        process the initial observation before predicting any successor action. At a time
        limit, the final pre-reset observation bootstraps with the ended episode's history;
        the next environment reset belongs to a separate episode and starts a fresh history.

        Normalization excludes final observation-only slots and padding. Reward moments keep
        pooling scalar agent samples; return moments retain one feature per agent and count
        each real team transition once. Normalized invalid entries remain zero.

        Optional per_weights correct the sampled episode losses. With prioritized replay
        enabled, return one detached TD-error priority per episode; priorities exclude padding
        and are independent of importance weights.

        .. math::

            y=r+\gamma(1-d)Q_{target}(s_{next},\mathbf{u}_{target}),\qquad
            L_{actor}=-\frac{\sum w m Q_i(s,u_{\theta,i},\mathbf{u}_{-i})}{\sum m}

        Critic regression uses the recorded joint action. For the bootstrap, all agents
        use target policies with target_action_mode selecting greedy one-hot actions or
        one soft Gumbel sample per agent. Each Q_i sees the same sampled joint action.
        Only the actor objective uses actor_teammate_actions to choose the other agents'
        actions. A positive actor_logit_l2_coef adds a separate raw-logit L2 penalty.
        Zero skips its computation. True terminals remove the next-state bootstrap.
        Both losses exclude padding.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Number of completed episodes, used for episode-based progress or
                target-update schedules.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            Optional[ndarray]: One detached, unweighted replay priority per sampled episode,
                in batch order, or None when prioritized replay is disabled. The runner uses
                these values to update PER sampling mass.
        """

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        replay_actions = batch["actions_onehot"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        rewards = rewards.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        # Terminal transitions still supervise the critic; only bootstrapping stops there.
        # Both replay modes exclude padding and the final bootstrap-only observation.
        valid = transition_mask(batch)
        mask = valid.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        mask_elems = mask.sum().clamp_min(1)
        batch_size = batch.batch_size

        if self.args.standardise_rewards:
            rewards = self.rew_ms.update_and_normalize(rewards, mask)

        # Train the critic
        inputs = self._build_inputs(batch)
        taken = replay_actions.detach().flatten(start_dim=2).unsqueeze(2).expand(
            -1, -1, self.n_agents, -1
        )
        if self.is_image is False:  # Vector observation
            q_taken = self.critic(inputs[:, :-1], taken)
        else:  # Image observation
            q_taken = self.critic([x[:, :-1] for x in inputs], taken)
        q_taken = q_taken.view(batch_size, -1, 1)

        # The first observation initializes recurrent history, including for a one-step
        # truncation. No transition bootstraps from t=0, so avoid sampling an unused action.
        with th.no_grad():
            self.target_mac.init_hidden(batch_size)
            self.target_mac.forward(batch, t=0)
            target_actions = th.stack(
                [self.target_mac.target_actions(batch, t) for t in range(1, batch.max_seq_length)],
                dim=1,
            )  # (batch, time, agents, actions)

            target_actions = target_actions.view(
                batch_size, -1, 1, self.n_agents * self.n_actions
            ).expand(-1, -1, self.n_agents, -1)
            if self.is_image is False:  # Vector observation
                target_vals = self.target_critic(inputs[:, 1:], target_actions.detach())
            else:  # Image observation
                target_vals = self.target_critic(
                    [x[:, 1:] for x in inputs], target_actions.detach()
                )
        # Preserve N as the feature axis while applying per-agent return moments.
        # Flatten to the critic's scalar-row layout only after target normalization.
        target_vals = target_vals.reshape(batch_size, -1, self.n_agents)

        if self.args.standardise_returns:
            target_vals = target_vals * self.ret_ms.scale + self.ret_ms.mean

        targets = one_step_returns(
            rewards.squeeze(-1),
            valid,
            target_vals,
            self.args.gamma,
            terminated=terminated,
        )

        if self.args.standardise_returns:
            targets = self.ret_ms.update_and_normalize(targets, valid)
        targets = targets.reshape(-1, 1)

        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = q_taken.view(-1, 1) - targets.detach()
        masked_td_error = td_error * mask.reshape(-1, 1)
        loss = (
            weight_episodes((masked_td_error**2).reshape(batch_size, -1, 1), per_weights).sum()
            / mask_elems
        )

        self.critic_optimiser.zero_grad()
        loss.backward()
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        critic_grad_norm = clip_grad_norm(
            self.critic_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.critic_optimiser.step()

        # Train the actor
        self.mac.init_hidden(batch_size)
        coefficient = self.args.actor_logit_l2_coef
        pis = [] if coefficient > 0 else None
        policy_actions = []
        for t in range(batch.max_seq_length - 1):
            raw, scores = self.mac.policy_logits(batch, t)
            policy_actions.append(gumbel_softmax(scores.unsqueeze(1), hard=True))
            if pis is not None:
                pis.append(raw)
        new_actions = self._actor_joint_actions(th.cat(policy_actions, dim=1), replay_actions)

        if self.is_image is False:  # Vector observation
            q = self.critic(inputs[:, :-1], new_actions)
        else:  # Image observation
            q = self.critic([x[:, :-1] for x in inputs], new_actions)
        q = q.reshape(-1, 1)
        # Maximize the critic value for each valid agent transition.
        flat_mask = mask.reshape(-1, 1)
        masked_q = (q * flat_mask).reshape(batch_size, -1, 1)
        pg_loss = -weight_episodes(masked_q, per_weights).sum() / mask_elems

        # Large finite scores can overflow when squared, even though their
        # centered action distribution is well defined. Multiplying an infinite
        # penalty by zero would still poison the loss and potentially gradients.
        if pis is not None:
            # Use raw [batch, time, agent, action] scores from the same recurrent
            # pass. Exclude padding and unavailable actions before squaring and
            # retain the original denominator over all A action coordinates.
            logits = th.stack(pis, dim=1)
            excluded = (batch["avail_actions"][:, :-1] == 0) | (mask == 0)
            squared = promote_fp16(logits.masked_fill(excluded, 0.0)).square()
            penalty = weight_episodes(squared.reshape(batch_size, -1, 1), per_weights)
            pg_loss += coefficient * penalty.sum() / (mask_elems * self.n_actions)

        # Optimise agents
        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        agent_grad_norm = clip_grad_norm(
            self.agent_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.agent_optimiser.step()

        if self.args.target_update_interval_or_tau > 1 and (
            (episode_num - self.last_target_update_episode)
            / self.args.target_update_interval_or_tau
            >= 1.0
        ):
            self._update_targets_hard()
            self.last_target_update_episode = episode_num
        elif self.args.target_update_interval_or_tau <= 1.0:
            self._update_targets_soft(self.args.target_update_interval_or_tau)

        if log_now:
            self.logger.log_stat("critic_loss", loss.item(), t_env)
            self.logger.log_stat("critic_grad_norm", critic_grad_norm.item(), t_env)
            self.logger.log_stat("agent_grad_norm", agent_grad_norm.item(), t_env)
            mask_elems = mask_elems.item()
            self.logger.log_stat(
                "td_error_abs", masked_td_error.abs().sum().item() / mask_elems, t_env
            )
            taken_mean = (q_taken.reshape(-1, 1) * flat_mask).sum().item() / mask_elems
            target_mean = (targets * flat_mask).sum().item() / mask_elems
            self.logger.log_stat("q_taken_mean", taken_mean, t_env)
            self.logger.log_stat("target_mean", target_mean, t_env)
            self.logger.log_stat("pg_loss", pg_loss.item(), t_env)
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Priorities describe prediction error, so do not feed importance-weighted
            # losses back into the replay sampling distribution.
            return episode_priorities(
                td_error.reshape(batch_size, -1, 1), mask.reshape(batch_size, -1, 1)
            )

    def _build_inputs(self, batch: EpisodeBatch, t: Optional[int] = None) -> Tensor:
        """Construct centralized critic context from global state and configured per-agent
        auxiliary features.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tensor: Construct centralized critic context from global state and configured
                per-agent auxiliary features.
        """
        bs = batch.batch_size
        max_t = batch.max_seq_length if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)

        # state
        if self.is_image is False:  # Vector observation
            inputs = [batch["state"][:, ts].unsqueeze(2).expand(-1, -1, self.n_agents, -1)]
        else:
            inputs = [batch["state"][:, ts]]

        # observation
        if self.args.obs_individual_obs:
            inputs.append(batch["obs"][:, ts])

        # last actions
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, 0:1]))
            elif isinstance(t, int):
                inputs.append(batch["actions_onehot"][:, slice(t - 1, t)])
            else:
                last_actions = th.cat(
                    [
                        th.zeros_like(batch["actions_onehot"][:, 0:1]),
                        batch["actions_onehot"][:, :-1],
                    ],
                    dim=1,
                )
                inputs.append(last_actions)

        # agent id
        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch.device)
                .unsqueeze(0)
                .unsqueeze(0)
                .expand(bs, max_t, -1, -1)
            )

        if self.is_image is False:  # Vector observation
            inputs = th.cat(inputs, dim=-1)
        elif self.is_image is True and (
            self.args.obs_last_action is True or self.args.obs_agent_id is True
        ):  # Image observation
            extra_input_index = 2 if self.args.obs_individual_obs else 1
            inputs[extra_input_index] = th.cat([x for x in inputs[extra_input_index:]], dim=-1)
            if len(inputs) > extra_input_index + 1:
                del inputs[
                    extra_input_index + 1 :
                ]  # remove the last inputs since they are already concatenated

        return inputs

    def _update_targets_hard(self) -> None:
        """Copy live network parameters into the corresponding target networks.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_mac, self.mac))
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
        soft_update(self.target_mac.parameters(), self.mac.parameters(), tau)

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
            to_cuda(self.target_mac)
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
            {"last_target_update_episode": self.last_target_update_episode},
            agent=self.target_mac.agent,
            critic=self.target_critic,
        )

    def load_models(self, path: str) -> None:
        """Check model settings before restoring networks, optimizers and running moments.

        Args:
            path: Checkpoint directory matching this learner's enabled normalization profile.

        Returns:
            None: Restores complete moments before loading models. Moment tensors retain
            saved precision on their configured device; feature dimensions must match.
            Restores delayed networks and their refresh counters.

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
            path, {"critic_opt.th": self.critic_optimiser, "agent_opt.th": self.agent_optimiser}
        )
        counters = load_delayed_state(
            path,
            counter_names=("last_target_update_episode",),
            agent=self.target_mac.agent,
            critic=self.target_critic,
        )
        self.last_target_update_episode = counters["last_target_update_episode"]
