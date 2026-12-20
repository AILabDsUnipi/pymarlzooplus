# Code based on the original implementation available at: https://github.com/Jiwonjeon9603/MASER


from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import RMSprop

from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_mask,
)
from pymarlzooplus.modules.mixers import build_mixer
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import validate_maser_reward_allocation
from pymarlzooplus.utils.torch_utils import preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class maserLearner:
    """MASER value learning with learned subgoals, intrinsic rewards, and distance/distillation
    losses.

    Args:
        mac (Union[basicController, nonSharedController, maddpgController]): Controller
            providing the policy network and recurrent-state/action-selection interface.
        scheme: Episode schema supplying the observation width or image shape
            for the distance encoder.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    supports_per = True

    def __init__(
        self,
        mac: Union[basicController, nonSharedController, maddpgController],
        scheme: Dict[str, Dict[str, Any]],
        logger: Logger,
        args: SimpleNamespace,
    ) -> None:
        """Validate reward allocation and build the live and target networks.

        Args:
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            scheme: Observation dimensions for the distance encoder.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.
            args: Merged settings including the MASER reward allocation rule.

        Returns:
            None. The runner and learner share the live controller.

        Raises:
            AssertionError: The reward allocation rule is invalid or the mixer is missing.
        """
        validate_maser_reward_allocation(args.maser_reward_allocation)
        self.reward_allocation: str = args.maser_reward_allocation
        self.args = args
        self.mac = mac

        self.logger = logger
        self.n_agents = args.n_agents
        self.device = args.device
        self.params = list(mac.parameters())

        # MASER Hyperparameters
        self.last_target_update_episode = 0
        self.lam = args.maser_intrinsic_reward_coef
        self.alpha = args.maser_subgoal_individual_q_weight
        self.ind = args.maser_individual_td_loss_coef
        self.mix = args.maser_auxiliary_loss_coef
        self.expl = args.maser_exploration_loss_coef
        self.dis = args.maser_distance_loss_coef
        self.distance_embed_dim = args.distance_embed_dim

        assert args.mixer is not None
        self.mixer = build_mixer(args, allowed=("vdn", "qmix"))
        self.params += list(self.mixer.parameters())
        self.target_mixer = copy.deepcopy(self.mixer)

        # The distance objective must update both its head and, for pixels, its CNN.
        distance_width = args.cnn_features_dim if mac.is_image else scheme["obs"]["vshape"]
        self.distance = to_cuda(
            nn.Sequential(
                nn.Linear(distance_width, self.distance_embed_dim),
                nn.ReLU(),
                nn.Linear(self.distance_embed_dim, args.n_actions),
            ),
            self.device,
        )
        if mac.is_image:
            self.distance = nn.Sequential(
                TrainableImageEncoder((scheme["obs"]["vshape"], 0), args), self.distance
            )
        self.params += list(self.distance.parameters())
        self.optimiser = RMSprop(
            params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps
        )

        # a little wasteful to deepcopy (e.g., duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

    @th.no_grad()
    def _reward_weights(
        self,
        current_q: Tensor,
        available: Tensor,
        next_q: Tensor,
        valid_steps: Tensor,
    ) -> Tensor:
        r"""Divide the shaped team reward among agents for the individual TD loss.

        Let I_t^i be agent i's negative distance to its subgoal. Equations 2-4 of
        Jeon et al. (2022), https://proceedings.mlr.press/v162/jeon22a.html, give

        .. math::
            R_t = r_t^{ex} + \frac{\lambda}{N}\sum_j I_t^j,\qquad
            w_t^i = \frac{\exp(s_t^i)}{\sum_j \exp(s_t^j)},\qquad
            r_t^i = w_t^i R_t + \lambda I_t^i.

        The modes differ only in the score s used in the softmax across agents.
        Both restrict the maximization to actions available at the corresponding step.

        * "original" follows maser_q_learner.py in the authors' release. Reuse
          the next observation's Double Q utility, before mixing or termination masking.

          .. math::
              a_*^i = \arg\max_a Q_\theta^i(o_{t+1}^i,a),\qquad
              s_t^i = Q_{\theta^-}^i(o_{t+1}^i,a_*^i).

        * "paper" follows Eq. 4. Use the best current online utility, independent
          of the recorded action and the target network used to select subgoals.

          .. math::
              s_t^i = \max_a Q_\theta^i(o_t^i,a).

        In either mode the local TD target is

        .. math::
            y_t^i = r_t^i + \gamma (1 - d_t) Q_{\theta^-}^i(o_{t+1}^i, a_*^i).

        True termination removes only the bootstrap, so the final observation can
        still affect the original split. Time limits retain the bootstrap in both modes.

        Args:
            current_q: Live utilities at t of shape (batch, time, agents, actions).
            available: Matching legal-action mask at t on the same device.
            next_q: Target evaluations at t+1 of shape (batch, time, agents).
            valid_steps: Boolean (batch, time) mask excluding padding and final slots.

        Returns:
            Detached (batch, time, agents) weights summing to one on each real
            transition. The regression trains executed utilities through the prediction
            only. No gradient flows through these reward weights.
        """
        if self.reward_allocation == "original":
            scores = next_q
        else:
            scores = current_q.masked_fill(available == 0, -th.inf).amax(dim=-1)
            # Padding can have no legal actions. Avoid softmax over all -inf
            # before the transition mask removes these rows from the TD loss.
            scores = scores.masked_fill(~valid_steps.unsqueeze(-1), 0.0)
        return F.softmax(scores, dim=-1)

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> Optional[ndarray]:
        """Select trajectory subgoals and combine TD, individual-value, distillation, and
        learned-distance losses.

        Transition losses require filled current and next observations, excluding the final
        observation-only slot. True terminals retain the immediate reward. Truncations
        also retain their bootstrap. The allocation rule affects only the share of the
        shaped team reward in each agent's TD target. See _reward_weights for both formulas.

        Subgoals and distance losses use only valid transition observations. Exploration
        losses average over valid transitions at or after the selected subgoal, including
        that step. Neither final observations nor padding enter these reductions. Exploration
        minimizes KL from the live policy's softmax Q-values to a uniform distribution over
        available actions, training the live controller and its observation encoder. Target
        Q-values select fixed subgoals and supervise distance regression without receiving
        gradients. Distance-network gradients come from valid embeddings and their subgoals.

        Optional per_weights correct the sampled episode losses. With prioritized replay
        enabled, return one detached team TD-error priority per episode. Priorities
        exclude padding and are independent of importance weights and the allocation rule
        for a fixed set of model parameters.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes. The final observation supplies successor utilities.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            episode_num (int): Number of completed episodes, used for episode-based progress or
                target-update schedules.
            per_weights (Optional[Union[Tensor, ndarray, Sequence[float]]]): One
                importance-sampling weight per sampled episode. Weights scale losses, while
                returned priorities remain unweighted. Defaults to ``None``.

        Returns:
            Optional[ndarray]: One detached, unweighted replay priority per sampled episode,
                in batch order, or None when prioritized replay is disabled.

        Raises:
            ValueError: The batch is empty or an episode contains no valid transition;
                subgoal selection requires at least one candidate per episode.
        """

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1].clone()
        actions = batch["actions"][:, :-1]
        observation = batch["obs"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        mask = transition_mask(batch)
        valid_steps = mask.squeeze(-1).bool()
        if batch.batch_size == 0 or not valid_steps.any(dim=1).all():
            raise ValueError("MASER requires at least one valid transition per episode.")
        avail_actions = batch["avail_actions"]

        # Calculate estimated Q-Values
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)  # shape: (bs, n, n_actions)
            mac_out.append(agent_outs)  # shape: [t, (bs, n, n_actions)]
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim
        ind_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # shape: (bs, t, n), Q value of an action

        # Calculate the Q-Values necessary for the target
        target_mac_out = []
        # Target values select subgoals and supervise distance regression below.
        # Exploration trains the live policy; target-policy gradients remain disabled.
        with th.no_grad():
            self.target_mac.init_hidden(batch.batch_size)  # shape: (bs, n, hidden_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)

        # Keep t for subgoals and t+1 for the Double Q bootstrap. The original
        # reward split also uses t+1, while Eq. 4 takes its scores from the live network.
        target_ind_q = th.stack(target_mac_out[:-1], dim=1)  # Q-values
        target_mac_out = th.stack(
            target_mac_out[1:], dim=1
        )  # Concat across time, dim=1 is time index, shape: (bs, t, n, n_actions)

        # Mask out unavailable actions
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999  # Q values
        # Distance supervision compares utility vectors. Selection sentinels would
        # dominate their cosine similarity, so unavailable coordinates contribute zero.
        target_ind_q = target_ind_q.masked_fill(avail_actions[:, :-1] == 0, 0.0)

        ## Max over target Q-Values
        # Get actions that maximise live Q (for double q-learning)
        mac_out_detach = (
            mac_out.clone().detach()
        )  # return a new Tensor, detached from the current graph
        mac_out_detach[
            avail_actions == 0
        ] = -9999999  # keep all T+1 observations; mask unavailable actions
        cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[
            1
        ]  # indices instead of values
        cur_max_act = mac_out_detach[:, :-1].max(dim=3, keepdim=True)[
            1
        ]  # indices instead of values, shape: (bs, t, n, 1)
        target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        target_individual_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        target_ind_qvals = th.gather(target_ind_q, 3, cur_max_act).squeeze(
            3
        )  # max target-Q, shape: (bs, t, n, n_actions) ==> (bs, t, n, 1) ==> (bs, t, n)

        # Mix
        chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])
        with th.no_grad():
            target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:])
            goal_target_max_qvals = self.target_mixer(
                target_ind_qvals, batch["state"][:, :-1]
            )  # shape: (bs, t, 1)

        # ---------------- Subgoals and auxiliary objectives ---------------- #
        q_ind_tot_list = []
        for i in range(self.n_agents):
            # Keep both batch and time axes, including batches of one-step episodes.
            target_qtot_per_agent = (goal_target_max_qvals / self.n_agents).squeeze(-1)
            q_ind_tot_list.append(
                self.alpha * target_ind_qvals[:, :, i] + (1 - self.alpha) * target_qtot_per_agent
            )

        q_ind_tot = th.stack(q_ind_tot_list, dim=2)

        # Combine individual utility and a share of the joint utility, then pick
        # one real transition per episode/agent. Availability cannot identify padding:
        # replay storage may retain available actions at invalid or observation-only slots.
        # The argmax reduces (B, T, N) to (B, N); every row has a valid candidate.
        q_ind_tot = q_ind_tot.masked_fill(~valid_steps.unsqueeze(-1), -float("inf"))
        ddqn_qval_up_idx = th.max(q_ind_tot, dim=1)[1]
        time_indices = th.arange(observation.shape[1], device=valid_steps.device)

        ddqn_up_list = []
        distance_list = []
        explore_list = []
        for i in range(batch.batch_size):
            valid = valid_steps[i]
            ddqn_up_list_subset = []
            distance_subset = []
            explore_loss_subset = []
            for j in range(self.n_agents):
                # The selected goal is included, so this valid suffix is never empty.
                post_goal = valid & (time_indices >= ddqn_qval_up_idx[i, j])

                # KL(softmax(Q_live) || uniform) must train the optimized controller,
                # not the target copy. Each real transition has at least one legal action.
                # Select before softmax so empty availability at padded slots is irrelevant.
                available = avail_actions[i, :-1, j][post_goal].bool()
                live_q = mac_out[i, :-1, j][post_goal]
                log_probs = F.log_softmax(live_q.masked_fill(~available, -float("inf")), dim=-1)
                # Replace unavailable log-probabilities before multiplication: 0 * -inf
                # is NaN. No epsilon probability is assigned to unavailable actions.
                log_probs = log_probs.masked_fill(~available, 0.0)
                probabilities = log_probs.exp().masked_fill(~available, 0.0)
                log_action_count = available.sum(dim=-1, keepdim=True).to(live_q.dtype).log()
                explore_loss = (probabilities * (log_probs + log_action_count)).sum(dim=-1)
                explore_loss_subset.append(th.mean(explore_loss))

                # For distance function
                cos = nn.CosineSimilarity(dim=-1, eps=1e-8)
                valid_q = target_ind_q[i, valid, j]
                goal_q = target_ind_q[i, ddqn_qval_up_idx[i, j], j].expand_as(valid_q)

                # The target-Q action vectors define a cosine dissimilarity for every
                # valid transition. Select before the encoder/reduction so padding and
                # final observations never train its embeddings or dilute the mean.
                # Target-Q parameters receive no gradient from this fixed signal.
                similarity = 1 - cos(valid_q, goal_q)
                dist_obs = self.distance(observation[i, valid, j])
                dist_og = self.distance(observation[i, ddqn_qval_up_idx[i, j], j])

                dist_loss = (
                    th.norm(dist_obs - dist_og.repeat(dist_obs.shape[0], 1), dim=-1) - similarity
                )
                distance_loss = th.mean(dist_loss**2)
                distance_subset.append(distance_loss)
                ddqn_up_list_subset.append(observation[i, ddqn_qval_up_idx[i][j], j, :])

            explore_loss1 = th.stack(explore_loss_subset)
            explore_list.append(explore_loss1)

            distance1 = th.stack(distance_subset)
            distance_list.append(distance1)

            ddqn_up1 = th.stack(ddqn_up_list_subset)
            ddqn_up_list.append(ddqn_up1)

        explore_losses = th.stack(explore_list)
        distance_losses = th.stack(distance_list)

        mix_explore_distance_losses = self.expl * explore_losses + self.dis * distance_losses

        ddqn_up = th.stack(ddqn_up_list)
        ddqn_up = ddqn_up.unsqueeze(dim=1)
        ddqn_up = ddqn_up.repeat(1, observation.shape[1], *([1] * (observation.ndim - 2)))

        reward_ddqn_up = self.distance(observation) - self.distance(ddqn_up)

        intrinsic_reward_list = []
        for i in range(self.n_agents):
            intrinsic_reward_list.append(
                -th.norm(reward_ddqn_up[:, :, i, :], dim=2).reshape(
                    batch.batch_size, observation.shape[1]
                )
            )
        # Negative embedding distance gives (B, T, N) individual shaping rewards.
        # The team reward below averages across agents to retain shape (B, T, 1).
        intrinsic_rewards_ind = th.stack(intrinsic_reward_list, dim=-1)

        intrinsic_rewards = to_cuda(th.zeros(rewards.shape), self.device)

        for i in range(self.n_agents):
            intrinsic_rewards += (
                -th.norm(reward_ddqn_up[:, :, i, :], dim=2).reshape(
                    batch.batch_size, observation.shape[1], 1
                )
                / self.n_agents
            )
        rewards += self.lam * intrinsic_rewards
        # -------------- End Subgoals and auxiliary objectives -------------- #

        # Calculate 1-step Q-Learning targets
        targets = rewards + self.args.gamma * (1 - terminated) * target_max_qvals

        # Td-error
        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = (
            chosen_action_qvals - targets.detach()
        )  # no gradient through target net, shape: (bs, t, 1)

        # distillation-error
        mask = mask.expand_as(td_error)

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask

        # Normal L2 loss, take mean over actual data
        loss = weight_episodes(masked_td_error**2, per_weights).sum() / mask.sum()

        # The (B, T, 1) proxy reward broadcasts across the N agent shares.
        # Keep the separate intrinsic term and the Double Q bootstrap unchanged.
        weights = self._reward_weights(
            mac_out[:, :-1],
            avail_actions[:, :-1],
            target_individual_qvals,
            valid_steps,
        )
        individual_targets = (
            weights * rewards
            + self.lam * intrinsic_rewards_ind
            + self.args.gamma
            * (1 - terminated.repeat(1, 1, target_individual_qvals.shape[-1]))
            * target_individual_qvals
        )
        td_individual_error = ind_qvals - individual_targets.detach()
        ind_mask = mask.expand_as(td_individual_error)
        masked_td_individual_error = td_individual_error * ind_mask
        # Sum over agents and normalize by the number of valid transitions.
        individual_loss = (
            weight_episodes(masked_td_individual_error**2, per_weights).sum()
            / th.mean(ind_mask, dim=-1).sum()
        )
        mix_explore_distance_loss = weight_episodes(mix_explore_distance_losses, per_weights).mean()
        loss += 0.001 * (self.ind * individual_loss + self.mix * mix_explore_distance_loss)

        # Backpropagation
        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)  # max_norm
        self.optimiser.step()

        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm.item(), t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat(
                "td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
            )
            self.logger.log_stat(
                "q_taken_mean",
                (chosen_action_qvals * mask).sum().item() / mask_elems,
                t_env,
            )
            self.logger.log_stat(
                "target_mean",
                (targets * mask).sum().item() / mask_elems,
                t_env,
            )
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Priorities describe prediction error, so do not feed importance-weighted
            # losses back into the replay sampling distribution.
            return episode_priorities(td_error, mask)

    def _update_targets(self) -> None:
        """Refresh the target networks from their live counterparts and log the synchronization.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_mac, self.mac))
        if self.mixer is not None:
            hard_update((self.target_mixer, self.mixer))
        self.logger.console_logger.info("Updated target network")

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent, self.mixer, self.distance],
            [self.optimiser],
            [self.params],
        ):
            to_cuda(self.distance)
            to_cuda(self.mac)
            to_cuda(self.target_mac)
            if self.mixer is not None:
                to_cuda(self.mixer)
                to_cuda(self.target_mixer)

    def save_models(self, path: str) -> None:
        """Save model settings, weights and optimizer state in the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Saves model weights, optimizer state and the target refresh schedule.
        """
        checkpoint_metadata.save(path, self.args)
        self.mac.save_models(path)
        save_states(path, {"distance.th": self.distance})
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        save_states(path, {"opt.th": self.optimiser})
        save_delayed_state(
            path,
            {"last_target_update_episode": self.last_target_update_episode},
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )

    def load_models(self, path: str) -> None:
        """Check model settings before restoring the saved network and optimizer states.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Restores the saved networks, optimizers and delayed state.

        Raises:
            FileNotFoundError: A required checkpoint component is missing.
            ValueError: Model settings, checkpoint layout or update counters are incompatible.
        """
        checkpoint_metadata.validate(path, self.args)
        self.mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage)
            )
        load_states(path, {"distance.th": self.distance, "opt.th": self.optimiser})
        counters = load_delayed_state(
            path,
            counter_names=("last_target_update_episode",),
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )
        self.last_target_update_episode = counters["last_target_update_episode"]
