"""CommFormer PPO updates with separate optimization of communication-edge parameters."""

import torch as th
import torch.nn as nn
from pathlib import Path

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.learners.mat_learner import matLearner


class commformerLearner(matLearner):
    """CommFormer PPO updates with separate optimization of communication-edge parameters."""

    def __init__(self, mac, scheme, logger, args):
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.
        """

        super().__init__(mac, scheme, logger, args)

        self.edge_lr = float(getattr(args, "edge_lr", 1e-4))
        self.edge_params = list(self.critic.edge_parameters())
        self.edge_optimizer = th.optim.Adam(self.edge_params, lr=self.edge_lr)

        # Hyperparameters
        self.use_bilevel = getattr(args, "use_bilevel", True)
        self.post_stable = args.freeze_communication_graph
        self.post_ratio = args.communication_graph_freeze_fraction

    def ppo_update(self, sample, train_stats, steps=0, index=0, total_step=0):
        """Apply one clipped policy/value minibatch update and append its diagnostics to
        train_stats.

        Stored behavior log probabilities define the policy ratio; stored behavior values anchor
        optional value clipping.
        """
        if train_stats is None:
            train_stats = {
                "value_loss": [],
                "grad_norm": [],
                "policy_loss": [],
                "entropy": [],
                "ratio": [],
            }

        value_preds_batch = sample["values"].view(-1, 1)
        return_batch = sample["returns"].view(-1, 1)
        old_action_log_probs_batch = sample["log_probs"].view(-1, 1)
        adv_targ = sample["advantages"].view(-1, 1)

        values, action_log_probs, dist_entropy = self.mac.evaluate_actions(
            sample, t=0, steps=steps, total_step=total_step
        )

        imp_weights = th.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = imp_weights * adv_targ
        surr2 = th.clamp(imp_weights, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * adv_targ
        policy_loss = -th.sum(th.min(surr1, surr2), dim=-1, keepdim=True).mean()

        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch)

        loss = policy_loss - dist_entropy * self.entropy_coef + value_loss * self.value_loss_coef

        update_edges = (
            self.use_bilevel
            and (index + 1) % 5 == 0
            and (not self.post_stable or steps <= int(self.post_ratio * total_step))
        )
        # Backpropagation reaches both groups. Clear both so an inactive group's
        # old gradients cannot affect later gradient clipping or optimization.
        self.optimizer.zero_grad()
        self.edge_optimizer.zero_grad()
        loss.backward()

        active_params = self.edge_params if update_edges else self.actor_critic_params
        if self.use_max_grad_norm:
            grad_norm = nn.utils.clip_grad_norm_(active_params, self.grad_norm_clip)
        else:
            grad_norm = self.get_grad_norm(active_params)

        optimizer = self.edge_optimizer if update_edges else self.optimizer
        optimizer.step()

        train_stats["value_loss"].append(value_loss.item())
        train_stats["grad_norm"].append(grad_norm.item())
        train_stats["policy_loss"].append(policy_loss.item())
        train_stats["entropy"].append(dist_entropy.item())
        train_stats["ratio"].append(imp_weights.mean().item())

        return train_stats

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        """Run PPO minibatch epochs with the configured alternating policy/value and
        communication-graph updates.

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.
        """
        if not transition_mask(batch).any():
            return
        returns = self.compute_returns(batch)
        advantages = self.compute_advantages(batch, returns)

        train_stats = None
        self.prep_training()

        step_idx = 0
        prepared_data = self.prepare_data(batch, returns, advantages)
        for _ in range(self.epochs):
            for indices in self.minibatch_indices(len(prepared_data["obs"])):
                mini_batch = self.create_mini_batch(
                    prepared_data, indices, len(indices), 1, batch["device"]
                )
                train_stats = self.ppo_update(
                    mini_batch, train_stats, steps=t_env, index=step_idx, total_step=self.args.t_max
                )
                step_idx += 1

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            ts_logged = len(train_stats["value_loss"])
            for key in train_stats.keys():
                self.logger.log_stat(key, sum(train_stats[key]) / ts_logged, t_env)
            self.log_stats_t = t_env

        self.prep_rollout()

    def save_models(self, path):
        """Save the shared policy/value checkpoint and communication-edge optimizer moments."""
        super().save_models(path)
        th.save(self.edge_optimizer.state_dict(), str(Path(path) / "edge_opt.th"))

    def load_models(self, path):
        """Restore the policy/value checkpoint and the separately optimized communication graph."""
        super().load_models(path)
        self.edge_optimizer.load_state_dict(
            th.load(str(Path(path) / "edge_opt.th"), map_location=self.device)
        )
