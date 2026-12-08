"""Sequential HAPPO policy updates coordinating an independent learner for each agent."""

import copy
import os
import numpy as np
import torch as th
from torch.optim import Adam

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.components.data_processing.normalization import PopArt


class happoLearner:
    """Sequential HAPPO policy updates coordinating an independent learner for each agent."""

    def __init__(self, mac, scheme, logger, args):
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.
        """
        self.args = args
        self.current_episode = 0
        self.n_agents = args.n_agents
        self.device = "cuda" if args.use_cuda else "cpu"

        # We don't use environments with heterogeneous agents, so just copying the same mac is ok
        self.learners = [
            happoAgentLearner(copy.deepcopy(mac), agent_id, scheme, logger, args)
            for agent_id in range(self.n_agents)
        ]

    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
        """Collect each agent's actions and combine detached behavior statistics into the runner's
        joint tensors.
        """
        actions = []
        extra_returns = {"log_probs": [], "values": []}
        if self.learners[0].mac.agent.use_rnn is True:
            extra_returns.update({"hidden_states": []})
        if self.learners[0].mac.critic.use_rnn_critic is True:
            extra_returns.update({"hidden_states_critic": []})

        for agent_id in range(self.n_agents):
            assert self.learners[0].mac.agent.use_rnn == self.learners[agent_id].mac.agent.use_rnn
            assert (
                self.learners[0].mac.critic.use_rnn_critic
                == self.learners[agent_id].mac.critic.use_rnn_critic
            )

            agent_action, agent_extra_returns = self.learners[agent_id].mac.select_actions(
                ep_batch, t_ep, t_env, bs=bs, test_mode=test_mode, agent_id=agent_id
            )
            actions.append(agent_action)
            extra_returns["log_probs"].append(agent_extra_returns["log_probs"])
            extra_returns["values"].append(agent_extra_returns["values"])
            if self.learners[agent_id].mac.agent.use_rnn is True:
                extra_returns["hidden_states"].append(agent_extra_returns["hidden_states"])
            if self.learners[agent_id].mac.critic.use_rnn_critic is True:
                extra_returns["hidden_states_critic"].append(
                    agent_extra_returns["hidden_states_critic"]
                )

        actions = th.concat(actions, dim=1)
        extra_returns["log_probs"] = th.concat(extra_returns["log_probs"], dim=1)
        extra_returns["values"] = th.concat(extra_returns["values"], dim=1)
        assert actions.shape == extra_returns["log_probs"].shape == extra_returns["values"].shape, (
            f"'actions.shape': {actions.shape}, "
            f"\n'extra_returns['log_probs'].shape': {extra_returns['log_probs'].shape}"
            f"\n'extra_returns['values'].shape': {extra_returns['values'].shape}"
        )

        if self.learners[0].mac.agent.use_rnn is True:
            extra_returns["hidden_states"] = th.concat(extra_returns["hidden_states"], dim=1)
        if self.learners[0].mac.critic.use_rnn_critic is True:
            extra_returns["hidden_states_critic"] = th.concat(
                extra_returns["hidden_states_critic"], dim=1
            )

        return actions, extra_returns

    def init_hidden(self, batch_size):
        """Reset every per-agent actor and critic recurrent state for a new rollout batch."""

        for agent_id in range(self.n_agents):
            assert self.learners[0].mac.agent.use_rnn == self.learners[agent_id].mac.agent.use_rnn
            assert (
                self.learners[0].mac.critic.use_rnn_critic
                == self.learners[agent_id].mac.critic.use_rnn_critic
            )

            if self.learners[agent_id].mac.agent.use_rnn is True:
                self.learners[agent_id].mac.hidden_states = (
                    self.learners[agent_id]
                    .mac.agent.init_hidden()
                    .unsqueeze(0)
                    .expand(batch_size, 1, -1)
                )  # shape: [batch_size, agents, hidden_dim]
            if self.learners[agent_id].critic.use_rnn_critic is True:
                self.learners[agent_id].critic.init_hidden(batch_size)

    def get_hidden_states(self):
        """Combine current actor and critic recurrent states in the layout expected by
        ParallelRunner.
        """
        hidden_states_dict = {"hidden_states": [], "hidden_states_critic": []}
        for agent_id in range(self.n_agents):
            assert self.learners[0].mac.agent.use_rnn == self.learners[agent_id].mac.agent.use_rnn
            assert (
                self.learners[0].mac.critic.use_rnn_critic
                == self.learners[agent_id].mac.critic.use_rnn_critic
            )

            if self.learners[agent_id].mac.agent.use_rnn is True:
                hidden_states_dict["hidden_states"].append(
                    self.learners[agent_id].mac.hidden_states.clone().detach()
                )
            if self.learners[agent_id].critic.use_rnn_critic is True:
                hidden_states_dict["hidden_states_critic"].append(
                    self.learners[agent_id].critic.hidden_states
                )

        if self.learners[0].mac.agent.use_rnn is True:
            hidden_states_dict["hidden_states"] = th.concat(
                hidden_states_dict["hidden_states"], dim=1
            )
        if self.learners[0].mac.critic.use_rnn_critic is True:
            hidden_states_dict["hidden_states_critic"] = th.concat(
                hidden_states_dict["hidden_states_critic"], dim=1
            )

        return hidden_states_dict

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        """Update agents in randomized order and accumulate their policy-ratio correction factor.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.
        """

        bs = batch.batch_size
        max_t = batch.max_seq_length
        factor = th.ones((bs, max_t - 1, 1), device=self.device)

        for agent_id in th.randperm(self.n_agents):
            old_log_pi_taken, _, _ = self.learners[agent_id].evaluate_actions(batch)
            self.learners[agent_id].train(batch, t_env, factor)
            log_pi_taken, _, _ = self.learners[agent_id].evaluate_actions(batch)

            # Later agents account for policies already changed in this pass. Updating
            # the factor after each agent preserves the sequential HAPPO correction.
            factor = factor * th.prod(th.exp(log_pi_taken - old_log_pi_taken), dim=-1, keepdim=True)

    def cuda(self):
        """Move this learner's networks and associated training components to CUDA."""
        [learner.cuda() for learner in self.learners]

    def save_models(self, path):
        """Save the learner's model and optimizer state dictionaries in the checkpoint directory."""
        [learner.save_models(path) for learner in self.learners]

    def load_models(self, path):
        """Restore the learner's saved model and optimizer states from the checkpoint directory."""
        [learner.load_models(path) for learner in self.learners]


class happoAgentLearner:
    """Per-agent HAPPO trainer owning an actor, critic, value normalizer, and optimizers.

    The outer learner supplies a correction factor accounting for policies already updated in
    the current joint training pass.
    """

    def __init__(self, mac, agent_id, scheme, logger, args):
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.
        """
        self.args = args
        self.agent_id = agent_id
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.logger = logger
        self.device = "cuda" if args.use_cuda else "cpu"
        assert self.args.standardise_returns is False
        assert self.args.standardise_rewards is False
        assert self.args.obs_last_action is False
        assert self.args.use_rnn == self.args.use_rnn_critic

        # Edit mac
        self.mac = mac
        self.mac.n_agents = 1
        input_shape = self.mac._get_input_shape(scheme)
        self.mac._build_agents(input_shape)

        self.agent_params = list(mac.parameters())
        self.agent_optimiser = Adam(params=self.agent_params, lr=args.lr)

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.mac.critic = self.critic

        self.critic_params = list(self.critic.parameters())
        self.critic_optimiser = Adam(params=self.critic_params, lr=args.lr)

        self.training_steps = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        self.use_huber_loss = args.use_huber_loss
        self.huber_delta = args.huber_delta
        self.value_normalizer = PopArt(1, device=self.device)
        self.gamma = args.gamma
        self.gae_lambda = args.gae_lambda
        self.data_chunk_length = args.data_chunk_length
        self.num_mini_batch = args.ppo_num_minibatches
        self.value_loss_coef = args.value_loss_coef

    def compute_returns(self, batch):
        """Compute GAE returns from stored rewards and denormalized behavior values.

        True terminals stop bootstrapping. Time-limit truncations retain their final value,
        while bootstrap-only observations and padding contribute no additional TD residual.
        """

        bs = batch.batch_size
        max_t = batch.max_seq_length - 1
        returns = th.zeros((bs, max_t, 1), dtype=th.float32, device=self.device)
        gae = 0

        rewards = batch["reward"][:, :-1]
        mask = transition_mask(batch)
        continuation = 1 - batch["terminated"][:, :-1].float()
        values = batch["values"][:, :, self.agent_id]

        for step in reversed(range(rewards.shape[1])):
            delta = (
                rewards[:, step]
                + self.gamma
                * self.value_normalizer.denormalize(values[:, step + 1])
                * continuation[:, step]
                - self.value_normalizer.denormalize(values[:, step])
            )
            gae = (delta + self.gamma * self.gae_lambda * continuation[:, step] * gae) * mask[
                :, step
            ]
            returns[:, step] = (gae + self.value_normalizer.denormalize(values[:, step])) * mask[
                :, step
            ]

        return returns

    def compute_advantages(self, batch, returns):
        """Subtract denormalized behavior values from returns and normalize advantages over valid
        transitions.
        """
        mask = transition_mask(batch)
        values = batch["values"]
        advantages = returns - self.value_normalizer.denormalize(values[:, :-1, self.agent_id])
        advantages_copy = advantages.clone().detach().cpu().numpy()
        advantages_copy[mask.detach().cpu().numpy() == 0.0] = np.nan
        mean_advantages = th.from_numpy(np.nanmean(advantages_copy, keepdims=True)).to(self.device)
        std_advantages = th.from_numpy(np.nanstd(advantages_copy, keepdims=True)).to(self.device)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        return advantages

    def evaluate_actions(self, batch, during_training=False):
        """Evaluate the selected agent's recorded actions and return log probabilities, entropy,
        and policy probabilities.

        Full episodes use the initial stored recurrent state; training minibatches use stored
        chunk-start states and their boundary masks.
        """

        if during_training is False:
            agent_id = self.agent_id

            # Get the mask
            mask = transition_mask(batch)

            hidden_states = None
            if self.mac.agent.use_rnn is True:
                # Get the hidden states only of the first step (which are 0s)
                hidden_states = batch["hidden_states"][:, 0:1, agent_id]

            # Get the action executed
            actions = batch["actions"][:, :-1]

            mac_out = self.mac.forward(
                batch,
                t=batch.max_seq_length - 1,
                hidden_states=hidden_states,
                masks=mask,
                agent_id=agent_id,
                batch_inf=True,
            )
        else:
            agent_id = 0

            mask = batch["mask"]
            actions = batch["actions"]
            hidden_states = None
            if self.mac.agent.use_rnn is True:
                hidden_states = batch["hidden_states"]

            mac_out = self.mac.forward(
                batch,
                # zero because we create a minibatch with only one timestep
                # in the 'create_mini_batch' function
                t=0,
                hidden_states=hidden_states,
                masks=mask,
                # zero because we have already kept
                # the right agent in the 'create_mini_batch' function
                agent_id=agent_id,
                batch_inf=False,
            ).unsqueeze(2)

        pi = mac_out
        pi = pi[:, :, 0, :].unsqueeze(2)

        # Calculate policy grad with mask
        pi = th.where(mask.unsqueeze(-1).expand_as(pi) == 0, th.ones_like(pi), pi)

        pi_taken = th.gather(pi, dim=3, index=actions[:, :, agent_id, :].unsqueeze(2)).squeeze(3)
        log_pi_taken = th.log(pi_taken + 1e-10)
        entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)

        return log_pi_taken, entropy, pi

    def train(self, batch, t_env, factor):
        """Run per-agent PPO actor and critic updates with the current sequential-policy correction
        factor.
        """

        if not transition_mask(batch).any():
            return

        # Calculate GAE returns
        returns = self.compute_returns(batch)

        # Calculate advantages based on the GAE returns
        advantages = self.compute_advantages(batch, returns)

        # Initialize stats
        actor_train_stats = None
        critic_train_stats = None

        for _ in range(self.args.ppo_epochs):
            for indices in self.minibatch_indices(batch):
                mini_batch = self.create_mini_batch(
                    batch, returns, advantages, factor, indices, len(indices)
                )

                # Train Actor
                actor_train_stats = self.train_actor(mini_batch, actor_train_stats)

                # Train Critic
                critic_train_stats = self.train_critic(mini_batch, critic_train_stats)

            self.training_steps += 1

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            ts_logged = len(critic_train_stats["critic_loss"])
            for key in critic_train_stats.keys():
                self.logger.log_stat(key, sum(critic_train_stats[key]) / ts_logged, t_env)
            ts_logged = len(actor_train_stats["pg_loss"])
            for key in actor_train_stats.keys():
                self.logger.log_stat(key, sum(actor_train_stats[key]) / ts_logged, t_env)
            self.log_stats_t = t_env

    def train_actor(self, batch, running_log):
        """Apply the clipped, factor-corrected policy objective and entropy regularization to one
        actor minibatch.
        """

        if running_log is None:
            running_log = {
                "advantage_mean": [],
                "pg_loss": [],
                "agent_grad_norm": [],
                "pi_max": [],
                "entropy": [],
                "ratio": [],
            }

        mask = batch["mask"]
        adv_targ = batch["advantages"]
        factor = batch["factor"]
        old_log_pi_taken = batch["log_probs"].squeeze(3)

        # Actor loss
        log_pi_taken, entropy, pi = self.evaluate_actions(batch, during_training=True)
        ratios = th.prod(th.exp(log_pi_taken - old_log_pi_taken.detach()), dim=-1, keepdim=True)
        surr1 = ratios * adv_targ
        surr2 = (
            th.clamp(ratios, 1 - self.args.ppo_clip_epsilon, 1 + self.args.ppo_clip_epsilon)
            * adv_targ
        )
        pg_loss = (
            -(th.sum(factor.detach() * th.min(surr1, surr2), dim=-1, keepdim=True) * mask).sum()
            / mask.sum()
        )
        entropy = (entropy * mask).sum() / mask.sum()
        pg_loss -= self.args.entropy_coef * entropy

        # Optimise Actor
        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
        self.agent_optimiser.step()

        running_log["advantage_mean"].append((adv_targ * mask).sum().item() / mask.sum().item())
        running_log["pg_loss"].append(pg_loss.item())
        running_log["agent_grad_norm"].append(grad_norm.item())
        running_log["pi_max"].append((pi.max(dim=-1)[0] * mask).sum().item() / mask.sum().item())
        running_log["entropy"].append(entropy.item())
        running_log["ratio"].append(ratios.mean().item())

        return running_log

    def train_critic(self, batch, running_log):
        """Fit normalized value targets for one minibatch using the configured clipping and
        regression loss.
        """

        if running_log is None:
            running_log = {
                "critic_loss": [],
                "critic_grad_norm": [],
                "td_error_abs": [],
                "returns_mean": [],
                "q_taken_mean": [],
            }

        returns = batch["returns"].squeeze(2)
        old_values = batch["values"].squeeze(2).squeeze(2)
        mask = batch["mask"].squeeze(2)
        hidden_states = None
        if self.mac.critic.use_rnn_critic is True:
            hidden_states = batch["hidden_states_critic"]

        critic_returns = self.critic(batch, t=0, hidden_states=hidden_states, masks=mask)
        values = critic_returns[0]
        value_pred_clipped = old_values + (values - old_values).clamp(
            -self.args.ppo_clip_epsilon, self.args.ppo_clip_epsilon
        )
        # Update moments once from real transitions; padded recurrent tail slots
        # must neither change the target scale nor contribute a value loss.
        self.value_normalizer(returns[mask.bool()].reshape(-1, 1))
        normalized_returns = self.value_normalizer(returns, train=False)
        error_clipped = normalized_returns - value_pred_clipped
        error_original = normalized_returns - values

        # Compute loss
        if self.use_huber_loss is True:
            value_loss_clipped = self.huber_loss(error_clipped)
            value_loss_original = self.huber_loss(error_original)
        else:
            value_loss_clipped = self.mse_loss(error_clipped)
            value_loss_original = self.mse_loss(error_original)

        # Clip value loss
        value_loss = th.max(value_loss_original, value_loss_clipped)

        # Take mean over batch
        value_loss = (value_loss * mask).sum() / mask.sum() * self.value_loss_coef

        # Optimise Critic
        self.critic_optimiser.zero_grad()
        value_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
        self.critic_optimiser.step()

        running_log["critic_loss"].append(value_loss.item())
        running_log["critic_grad_norm"].append(grad_norm.item())
        running_log["q_taken_mean"].append(((values * mask).sum() / mask.sum()).item())
        running_log["returns_mean"].append(((returns * mask).sum() / mask.sum()).item())
        running_log["td_error_abs"].append(
            ((error_original.abs() * mask).sum() / mask.sum()).item()
        )

        return running_log

    def huber_loss(self, e):
        """Return elementwise Huber loss using the configured quadratic-to-linear threshold."""
        a = (abs(e) <= self.huber_delta).float()
        b = (abs(e) > self.huber_delta).float()
        return a * e**2 / 2 + b * self.huber_delta * (abs(e) - self.huber_delta / 2)

    def mse_loss(self, e):
        """Return half the elementwise squared error."""
        return e**2 / 2

    def minibatch_indices(self, batch):
        """Shuffle valid transitions or within-episode chunks without dropping short tails."""
        if self.num_mini_batch < 1 or self.data_chunk_length < 1:
            raise ValueError("Minibatch count and recurrent chunk length must be positive")
        mask = transition_mask(batch).squeeze(-1)
        if self.mac.agent.use_rnn:
            chunks_per_episode = (
                mask.shape[1] + self.data_chunk_length - 1
            ) // self.data_chunk_length
            valid = [
                episode * chunks_per_episode + chunk
                for episode in range(mask.shape[0])
                for chunk in range(chunks_per_episode)
                if mask[
                    episode, chunk * self.data_chunk_length : (chunk + 1) * self.data_chunk_length
                ].any()
            ]
        else:
            valid = mask.reshape(-1).nonzero(as_tuple=True)[0].cpu().numpy()
        if len(valid) == 0:
            return []
        shuffled = np.asarray(valid)[th.randperm(len(valid)).numpy()]
        return np.array_split(shuffled, min(self.num_mini_batch, len(valid)))

    def create_mini_batch(self, batch, returns, advantages, factor, indices, mini_batch_size):
        """Select agent transitions or contiguous chunks and their exact initial recurrent states.

        Chunk identifiers use episode-major order. Selected chunks are then stacked in time-major
        order for the GRU. A short final chunk is zero-padded and masked, never joined to another
        episode or silently dropped.
        """
        max_ts = batch["max_seq_length"] - 1
        agent_slice = slice(self.agent_id, self.agent_id + 1)
        fields = {
            key: batch[key][:, :max_ts, agent_slice]
            for key in ("obs", "actions", "actions_onehot", "avail_actions", "log_probs", "values")
        }
        fields.update(
            {key: batch[key][:, :max_ts] for key in ("state", "reward", "terminated", "filled")}
        )
        fields.update(
            mask=transition_mask(batch), returns=returns, advantages=advantages, factor=factor
        )
        mini_batch = {"max_seq_length": 1, "device": batch["device"]}

        if not self.mac.agent.use_rnn:
            mini_batch.update(
                {
                    key: value.reshape(-1, 1, *value.shape[2:])[indices]
                    for key, value in fields.items()
                }
            )
            mini_batch["batch_size"] = len(indices)
            return mini_batch

        chunk_length = self.data_chunk_length
        chunks_per_episode = (max_ts + chunk_length - 1) // chunk_length
        starts = [
            (int(index) // chunks_per_episode, (int(index) % chunks_per_episode) * chunk_length)
            for index in indices
        ]
        for key, value in fields.items():
            chunks = []
            for episode, start in starts:
                chunk = value[episode, start : min(start + chunk_length, max_ts)]
                if len(chunk) < chunk_length:
                    padding = value.new_zeros((chunk_length - len(chunk), *value.shape[2:]))
                    chunk = th.cat((chunk, padding), dim=0)
                chunks.append(chunk)
            # The recurrent layer expects [time, chunk, features] flattened on its first two axes.
            mini_batch[key] = th.stack(chunks, dim=1).reshape(
                chunk_length * len(indices), 1, *value.shape[2:]
            )
        for key in ("hidden_states", "hidden_states_critic"):
            mini_batch[key] = th.stack(
                [batch[key][episode, start, self.agent_id] for episode, start in starts]
            ).unsqueeze(1)
        mini_batch["batch_size"] = chunk_length * len(indices)
        return mini_batch

    def cuda(self):
        """Move this learner's networks and associated training components to CUDA."""
        self.mac.cuda()
        self.critic.cuda()

    def save_models(self, path):
        """Save the learner's model and optimizer state dictionaries in the checkpoint directory."""
        if not os.path.exists(path + "/agent_" + str(self.agent_id)):
            os.mkdir(path + "/agent_" + str(self.agent_id))
        self.mac.save_models(path + "/agent_" + str(self.agent_id))
        th.save(self.critic.state_dict(), "{}/agent_{}/critic.th".format(path, str(self.agent_id)))
        th.save(
            self.agent_optimiser.state_dict(),
            "{}/agent_{}/agent_opt.th".format(path, str(self.agent_id)),
        )
        th.save(
            self.critic_optimiser.state_dict(),
            "{}/agent_{}/critic_opt.th".format(path, str(self.agent_id)),
        )
        th.save(
            self.value_normalizer.state_dict(),
            "{}/agent_{}/value_normalizer.th".format(path, self.agent_id),
        )

    def load_models(self, path):
        """Restore the learner's saved model and optimizer states from the checkpoint directory."""
        self.mac.load_models(path + "/agent_" + str(self.agent_id))
        self.critic.load_state_dict(
            th.load(
                "{}/agent_{}/critic.th".format(path, str(self.agent_id)),
                map_location=lambda storage, loc: storage,
            )
        )
        self.agent_optimiser.load_state_dict(
            th.load(
                "{}/agent_{}/agent_opt.th".format(path, str(self.agent_id)),
                map_location=lambda storage, loc: storage,
            )
        )
        self.critic_optimiser.load_state_dict(
            th.load(
                "{}/agent_{}/critic_opt.th".format(path, str(self.agent_id)),
                map_location=lambda storage, loc: storage,
            )
        )
        normalizer_path = "{}/agent_{}/value_normalizer.th".format(path, self.agent_id)
        # Preserve compatibility with older checkpoints that did not store target statistics.
        if os.path.exists(normalizer_path):
            self.value_normalizer.load_state_dict(
                th.load(normalizer_path, map_location=self.device)
            )
