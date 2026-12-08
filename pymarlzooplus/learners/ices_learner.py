"""ICES learning of extrinsic joint values and an intrinsic exploration policy."""

import copy

import torch as th
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.components.buffers.per_buffer import weight_episodes
from pymarlzooplus.modules.mixers.qmix_mixer import qmixMixer
from pymarlzooplus.modules.critics.ices_critic import icesCritic


class icesLearner:
    """ICES learning of extrinsic joint values and an intrinsic exploration policy."""

    supports_per = True

    def __init__(self, mac, scheme, logger, args):
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.
        """
        self.args = args
        self.mac = mac
        self.logger = logger
        self.explorer = None

        self.params = list(mac.parameters())

        self.last_target_update_episode = 0
        self.n_agents = args.n_agents
        self.step_penalty = args.extrinsic_step_penalty

        # Mixer
        self.mixer = qmixMixer(args)
        self.target_mixer = copy.deepcopy(self.mixer)
        self.params += list(self.mixer.parameters())
        self.int_params = list(mac.int_parameters())

        # Critic
        self.int_critic = icesCritic(
            mac._get_input_shape(scheme) + int(np.prod(self.args.state_shape)), args
        )

        # Optimisers
        self.optimiser = Adam(
            params=self.params,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        self.int_optimiser = Adam(
            params=self.int_params,
            lr=args.intrinsic_actor_lr,
            weight_decay=args.weight_decay,
        )
        self.int_c_optimiser = Adam(
            params=self.int_critic.parameters(),
            lr=args.intrinsic_critic_lr,
            weight_decay=args.weight_decay,
        )

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.train_t = 0

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights=None,
    ):
        """Update extrinsic TD-lambda values and the separate intrinsic policy using rewards from
        the shared explorer.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

        Optional per_weights correct the sampled episode losses. With prioritized replay
        enabled, return one detached TD-error priority per episode; priorities exclude padding
        and are independent of importance weights.
        """
        assert self.explorer is not None, "ICES requires an explorer."

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        # A terminal transition still contributes a loss. Its termination flag masks
        # the following transition; filled separately excludes padding.
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        # Calculate estimated Q-Values
        self.mac.agent.train()
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim
        chosen_action_qvals_ = chosen_action_qvals

        # Calculate the Q-Values necessary for the target
        with th.no_grad():
            self.target_mac.agent.train()
            target_mac_out = []
            self.target_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)

            # We don't need the first timesteps Q-Value estimate for calculating targets
            target_mac_out = th.stack(target_mac_out, dim=1)  # Concat across time

            # Max over target Q-Values/ Double q learning
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach.max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)

            # Calculate n-step Q-Learning targets
            target_max_qvals = self.target_mixer(target_max_qvals, batch["state"])

            rewards = rewards + self.step_penalty

            if self.args.q_lambda:
                qvals = th.gather(target_mac_out, 3, batch["actions"]).squeeze(3)
                qvals = self.target_mixer(qvals, batch["state"])

                targets = self.build_q_lambda_targets(
                    rewards,
                    terminated,
                    mask,
                    target_max_qvals,
                    qvals,
                    self.args.gamma,
                    self.args.td_lambda,
                )
            else:
                targets = self.build_td_lambda_targets(
                    rewards,
                    terminated,
                    mask,
                    target_max_qvals,
                    self.args.n_agents,
                    self.args.gamma,
                    self.args.td_lambda,
                )

        # Mixer
        chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])

        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = chosen_action_qvals - targets.detach()
        td_error2 = 0.5 * td_error.pow(2)

        td_mask = mask.expand_as(td_error2)
        masked_td_error = td_error2 * td_mask

        loss = weight_episodes(masked_td_error, per_weights).sum() / td_mask.sum()

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        self.optimiser.step()

        ########## intrinsic
        # Calculate estimated Q-Values
        self.mac.int_agent.train()
        int_c_hidden = (
            self.int_critic.init_hidden().unsqueeze(0).expand(batch.batch_size, self.n_agents, -1)
        )
        int_mac_out = []
        int_v = []
        for t in range(batch.max_seq_length):
            int_agent_outs = self.mac.int_forward(batch, t=t)
            input_here = self.mac._build_int_inputs(batch, t=t)
            int_agent_v, int_c_hidden = self.int_critic(input_here, int_c_hidden)
            int_mac_out.append(int_agent_outs)
            int_v.append(int_agent_v)
        int_mac_out = th.stack(int_mac_out, dim=1)  # Concat over time
        int_v = th.stack(int_v, dim=1)
        int_v = int_v[:, :-1, :, 0]

        # Pick the Q-Values for the actions taken by each agent
        int_mac_out_pi = F.log_softmax(int_mac_out, dim=-1)
        int_entropy = -th.sum(int_mac_out_pi * F.softmax(int_mac_out, dim=-1), dim=-1)[:, :-1]
        int_mac_out_pi = th.gather(int_mac_out_pi[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim

        with th.no_grad():
            int_rewards = self.explorer.get_intrinsic_rewards(batch)
            adv = int_rewards - int_v

        # Td-error
        mask = mask.expand_as(adv)
        masked_adv = adv * mask
        mask_entropy = int_entropy * mask
        int_loss = (
            -1.0
            * (
                weight_episodes(masked_adv * int_mac_out_pi, per_weights).sum()
                + self.args.intrinsic_entropy_coef
                * weight_episodes(mask_entropy, per_weights).sum()
            )
            / mask.sum()
        )

        # optimise

        self.int_optimiser.zero_grad()
        int_loss.backward()
        int_grad_norm = th.nn.utils.clip_grad_norm_(self.int_params, self.args.grad_norm_clip)
        self.int_optimiser.step()
        int_error = (int_v - int_rewards) * mask
        loss_int_c = weight_episodes(int_error**2, per_weights).sum() / mask.sum()
        self.int_c_optimiser.zero_grad()
        loss_int_c.backward()
        int_c_grad_norm = th.nn.utils.clip_grad_norm_(
            self.int_critic.parameters(), self.args.grad_norm_clip
        )
        self.int_c_optimiser.step()

        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("loss_td", loss.item(), t_env)
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("int_loss", int_loss.item(), t_env)
            self.logger.log_stat("loss_int_c", loss_int_c.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm, t_env)
            self.logger.log_stat("int_grad_norm", int_grad_norm, t_env)
            self.logger.log_stat("int_c_grad_norm", int_c_grad_norm, t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat(
                "td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
            )
            self.logger.log_stat(
                "q_taken_mean",
                (chosen_action_qvals * mask).sum().item() / (mask_elems * self.args.n_agents),
                t_env,
            )
            self.logger.log_stat(
                "target_mean",
                (targets * mask).sum().item() / (mask_elems * self.args.n_agents),
                t_env,
            )
            self.logger.log_stat("intrinsic_reward_mean", int_rewards.mean().item(), t_env)
            self.logger.log_stat("intrinsic_reward_std", int_rewards.std().item(), t_env)
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Return one TD-error priority per episode to the shared replay buffer.
            priorities = (td_error.detach().abs() * td_mask).sum(dim=(1, 2))
            priorities /= td_mask.sum(dim=(1, 2)).clamp_min(1).sqrt()
            return priorities.cpu().numpy()

    def _update_targets(self):
        """Refresh the target networks from their live counterparts and log the synchronization."""
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def cuda(self):
        """Move this learner's networks and associated training components to CUDA."""
        self.mac.cuda()
        self.target_mac.cuda()
        self.int_critic.cuda()
        if self.mixer is not None:
            self.mixer.cuda()
            self.target_mixer.cuda()

    def save_models(self, path):
        """Save the learner's model and optimizer state dictionaries in the checkpoint directory."""
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))

    def load_models(self, path):
        """Restore the learner's saved model and optimizer states from the checkpoint directory."""
        self.mac.load_models(path)
        # Not quite right but I don't want to save target networks
        self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load(
                    "{}/mixer.th".format(path),
                    map_location=lambda storage, loc: storage,
                )
            )
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.optimiser.load_state_dict(
            th.load("{}/opt.th".format(path), map_location=lambda storage, loc: storage)
        )

    def build_td_lambda_targets(
        self, rewards, terminated, mask, target_qs, n_agents, gamma, td_lambda
    ):
        """Compute backward TD-lambda returns with termination and filled masks.

        The final target value bootstraps unfinished episodes; return only reward-bearing
        transition targets.
        """
        # Assumes <target_qs > in B*T*A and <reward >, <terminated >, <mask > in (at least) B*T-1*1
        # Initialise last lambda-return for not terminated episodes
        ret = target_qs.new_zeros(*target_qs.shape)
        ret[:, -1] = target_qs[:, -1] * (1 - th.sum(terminated, dim=1))
        # Backwards recursive update of the "forward view"
        for t in range(ret.shape[1] - 2, -1, -1):
            ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] * (
                rewards[:, t]
                + (1 - td_lambda) * gamma * target_qs[:, t + 1] * (1 - terminated[:, t])
            )
        # Returns lambda-return from t=0 to t=T-1, i.e., in B*T-1*A
        return ret[:, 0:-1]

    def build_q_lambda_targets(self, rewards, terminated, mask, exp_qvals, qvals, gamma, td_lambda):
        """Compute backward Q-lambda returns with the expected-versus-selected action-value
        correction.
        """
        # Assumes  <target_qs > in B*T*A and <reward >, <terminated >, <mask > in (at least) B*T-1*1
        # Initialise  last  lambda -return  for  not  terminated  episodes
        ret = exp_qvals.new_zeros(*exp_qvals.shape)
        ret[:, -1] = exp_qvals[:, -1] * (1 - th.sum(terminated, dim=1))
        # Backwards  recursive  update  of the "forward  view"
        for t in range(ret.shape[1] - 2, -1, -1):
            reward = rewards[:, t] + exp_qvals[:, t] - qvals[:, t]  # off-policy correction
            ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] * (
                reward + (1 - td_lambda) * gamma * exp_qvals[:, t + 1] * (1 - terminated[:, t])
            )
        # Returns lambda-return from t=0 to t=T-1, i.e. in B*T-1*A
        return ret[:, 0:-1]

    def get_parameters_num(self, param_list):
        """Format the total parameter count using the implementation's approximate K-unit divisor."""
        return str(sum(p.numel() for p in param_list) / 999) + "K"
