# code heavily adapted from https://github.com/oxwhirl/facmac/
"""Discrete MADDPG actor and centralized critic updates using target networks."""

import copy
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.components.buffers.per_buffer import episode_priorities, weight_episodes

import torch as th
from torch.optim import Adam
from pymarlzooplus.controllers.maddpg_controller import gumbel_softmax
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.components.data_processing.normalization import RunningMeanStd


class maddpgLearner:
    """Discrete MADDPG actor and centralized critic updates using target networks."""

    supports_per = True

    def __init__(self, mac, scheme, logger, args):
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.
        """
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

        self.agent_optimiser = Adam(params=self.agent_params, lr=self.args.lr)
        self.critic_optimiser = Adam(params=self.critic_params, lr=self.args.lr)

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.last_target_update_episode = 0

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

        self.is_image = self.mac.is_image
        assert self.critic.is_image == self.is_image, "Critic and MAC must have the same input type"

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int, per_weights=None):
        """Fit the centralized critic and update discrete actors through the Gumbel-Softmax
        estimator.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

        Optional per_weights correct the sampled episode losses. With prioritized replay
        enabled, return one detached TD-error priority per episode; priorities exclude padding
        and are independent of importance weights.
        """

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions_onehot"]
        terminated = batch["terminated"][:, :-1].float()
        rewards = rewards.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        terminated = terminated.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        # Terminal transitions still supervise the critic; only bootstrapping stops there.
        # Both replay modes exclude padding and the final bootstrap-only observation.
        valid = transition_mask(batch)
        mask = valid.unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        mask_elems = mask.sum().clamp_min(1)
        batch_size = batch.batch_size

        if self.args.standardise_rewards:
            self.rew_ms.update(rewards)
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        # Train the critic
        inputs = self._build_inputs(batch)
        actions = actions.view(batch_size, -1, 1, self.n_agents * self.n_actions).expand(
            -1, -1, self.n_agents, -1
        )
        if self.is_image is False:  # Vector observation
            q_taken = self.critic(inputs[:, :-1], actions[:, :-1].detach())
        else:  # Image observation
            q_taken = self.critic([x[:, :-1] for x in inputs], actions[:, :-1].detach())
        q_taken = q_taken.view(batch_size, -1, 1)

        # Use the target actor and target critic network to compute the target q
        self.target_mac.init_hidden(batch.batch_size)
        target_actions = []
        for t in range(1, batch.max_seq_length):
            agent_target_outs = self.target_mac.target_actions(batch, t)
            target_actions.append(agent_target_outs)
        target_actions = th.stack(target_actions, dim=1)  # Concat over time

        target_actions = target_actions.view(
            batch_size, -1, 1, self.n_agents * self.n_actions
        ).expand(-1, -1, self.n_agents, -1)
        if self.is_image is False:  # Vector observation
            target_vals = self.target_critic(inputs[:, 1:], target_actions.detach())
        else:  # Image observation
            target_vals = self.target_critic([x[:, 1:] for x in inputs], target_actions.detach())
        target_vals = target_vals.view(batch_size, -1, 1)

        if self.args.standardise_returns:
            target_vals = target_vals * th.sqrt(self.ret_ms.var) + self.ret_ms.mean

        targets = (
            rewards.reshape(-1, 1)
            + self.args.gamma
            * (1 - terminated.reshape(-1, 1))
            * target_vals.reshape(-1, 1).detach()
        )

        if self.args.standardise_returns:
            self.ret_ms.update(targets)
            targets = (targets - self.ret_ms.mean) / th.sqrt(self.ret_ms.var)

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
        critic_grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
        self.critic_optimiser.step()

        # Train the actor
        self.mac.init_hidden(batch_size)
        pis = []
        actions = []
        for t in range(batch.max_seq_length - 1):
            pi = self.mac.forward(batch, t=t).view(batch_size, 1, self.n_agents, -1)
            actions.append(gumbel_softmax(pi, hard=True))
            pis.append(pi)
        actions = th.cat(actions, dim=1)
        actions = actions.view(batch_size, -1, 1, self.n_agents * self.n_actions).expand(
            -1, -1, self.n_agents, -1
        )

        new_actions = []
        for i in range(self.n_agents):
            temp_action = th.split(actions[:, :, i, :], self.n_actions, dim=2)
            actions_i = []
            for j in range(self.n_agents):
                if i == j:
                    actions_i.append(temp_action[j])
                else:
                    actions_i.append(temp_action[j].detach())
            actions_i = th.cat(actions_i, dim=-1)
            new_actions.append(actions_i.unsqueeze(2))
        new_actions = th.cat(new_actions, dim=2)

        pis = th.cat(pis, dim=1)
        pis[pis == -1e10] = 0
        logit_penalty = (pis**2 * mask).reshape(batch_size, -1, 1)
        if self.is_image is False:  # Vector observation
            q = self.critic(inputs[:, :-1], new_actions)
        else:  # Image observation
            q = self.critic([x[:, :-1] for x in inputs], new_actions)
        q = q.reshape(-1, 1)
        mask = mask.reshape(-1, 1)

        # Compute the actor loss
        pg_loss = (
            -weight_episodes((q * mask).reshape(batch_size, -1, 1), per_weights).sum() / mask_elems
        )
        pg_loss += (
            self.args.actor_logit_l2_coef
            * weight_episodes(logit_penalty, per_weights).sum()
            / (mask_elems * self.n_actions)
        )

        # Optimise agents
        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        agent_grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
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

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("critic_loss", loss.item(), t_env)
            self.logger.log_stat("critic_grad_norm", critic_grad_norm.item(), t_env)
            self.logger.log_stat("agent_grad_norm", agent_grad_norm.item(), t_env)
            mask_elems = mask_elems.item()
            self.logger.log_stat(
                "td_error_abs", masked_td_error.abs().sum().item() / mask_elems, t_env
            )
            self.logger.log_stat(
                "q_taken_mean", (q_taken.reshape(-1, 1) * mask).sum().item() / mask_elems, t_env
            )
            self.logger.log_stat("target_mean", (targets * mask).sum().item() / mask_elems, t_env)
            self.logger.log_stat("pg_loss", pg_loss.item(), t_env)
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Priorities describe prediction error, so do not feed importance-weighted
            # losses back into the replay sampling distribution.
            return episode_priorities(
                td_error.reshape(batch_size, -1, 1), mask.reshape(batch_size, -1, 1)
            )

    def _build_inputs(self, batch, t=None):
        """Construct centralized critic context from global state and configured per-agent
        auxiliary features.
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

    def _update_targets_hard(self):
        """Copy live network parameters into the corresponding target networks."""
        self.target_mac.load_state(self.mac)
        self.target_critic.load_state_dict(self.critic.state_dict())

    def _update_targets_soft(self, tau):
        """Interpolate target parameters toward live parameters by tau.

        Each target becomes (1 - tau) * target + tau * live without creating a training gradient
        graph.
        """
        for target_param, param in zip(self.target_mac.parameters(), self.mac.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def cuda(self):
        """Move this learner's networks and associated training components to CUDA."""
        self.mac.cuda()
        self.target_mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()

    def save_models(self, path):
        """Save the learner's model and optimizer state dictionaries in the checkpoint directory."""
        self.mac.save_models(path)
        th.save(self.critic.state_dict(), "{}/critic.th".format(path))
        th.save(self.agent_optimiser.state_dict(), "{}/agent_opt.th".format(path))
        th.save(self.critic_optimiser.state_dict(), "{}/critic_opt.th".format(path))

    def load_models(self, path):
        """Restore the learner's saved model and optimizer states from the checkpoint directory."""
        self.mac.load_models(path)
        # Not quite right, but I don't want to save target networks
        self.target_mac.load_models(path)
        self.critic.load_state_dict(
            th.load("{}/critic.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.critic_optimiser.load_state_dict(
            th.load("{}/critic_opt.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.agent_optimiser.load_state_dict(
            th.load("{}/agent_opt.th".format(path), map_location=lambda storage, loc: storage)
        )
