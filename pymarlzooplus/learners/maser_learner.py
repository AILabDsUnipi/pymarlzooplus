# Code based on the original implementation available at: https://github.com/Jiwonjeon9603/MASER


from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_actions,
    transition_mask,
)
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.mixers import build_mixer
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import (
    hard_update,
    load_delayed_state,
    load_states,
    save_delayed_state,
    save_states,
)
from pymarlzooplus.utils.learning.rl_utils import one_step_returns
from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import (
    validate_maser_double_q,
    validate_maser_losses,
    validate_maser_reward_allocation,
    validate_maser_subgoals,
    validate_target_interval_episodes,
)
from pymarlzooplus.utils.torch_utils import clip_grad_norm, preserve_optimizer_bindings, to_cuda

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
        """Validate MASER's objective and build the live and target networks.

        Args:
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            scheme: Observation dimensions for the distance encoder.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.
            args: Merged settings for action selection, reward allocation, loss
                aggregation and the three direct loss weights.

        Returns:
            None. The runner and learner share the live controller.

        Raises:
            AssertionError: Invalid target schedule, subgoal, allocation, loss or mixer setting.
        """
        validate_target_interval_episodes(args.target_update_interval_episodes)
        validate_maser_subgoals(args)
        validate_maser_losses(args)
        validate_maser_double_q(args.double_q)
        validate_maser_reward_allocation(args.maser_reward_allocation)
        self.double_q: bool = args.double_q
        self.reward_allocation: str = args.maser_reward_allocation
        self.args = args
        self.mac = mac

        self.logger = logger
        self.n_agents = args.n_agents
        self.device = args.device
        self.params = list(mac.parameters())

        # MASER Hyperparameters
        self.last_target_update_episode = 0
        self.lam: float = float(args.maser_intrinsic_reward_coef)
        self.alpha: float = args.maser_subgoal_individual_q_weight
        self.loss_aggregation: str = args.maser_loss_aggregation
        self.ind: float = float(args.maser_individual_td_loss_coef)
        self.expl: float = float(args.maser_exploration_loss_coef)
        self.dis: float = float(args.maser_distance_loss_coef)
        self.distance_embed_dim: int = args.distance_embed_dim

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
        self.optimiser = learner_optimizer(args, self.params)

        # a little wasteful to deepcopy (e.g., duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

    @th.no_grad()
    def _target_utilities(self, live_q: Tensor, target_q: Tensor, available: Tensor) -> Tensor:
        r"""Evaluate a greedy legal action for every agent at all T+1 observations.

        For observation k and agent i, let A be its available actions. Double Q
        (double_q=True, the released MASER setting) separates action selection
        from evaluation to reduce maximization bias. Standard DQN (False) uses
        the target network for both operations, giving its maximum legal value.

        .. math::
            a_*^i(k) = \arg\max_{a \in A} Q_{\rm sel}^i(o_k^i,a),\qquad
            u_k^i = Q_{\theta^-}^i(o_k^i,a_*^i(k)),\qquad
            Q_{\rm sel} = \begin{cases}
                Q_\theta & \text{if double\_q is True},\\
                Q_{\theta^-} & \text{otherwise}.
            \end{cases}

        MASER uses u_t and its mixed team value to rank subgoal candidates.
        The released False branch only computes successor values. Applying the
        same rule at t also defines subgoals when Double Q is disabled. At t+1,
        u feeds both TD bootstraps and the "original" split in _reward_weights.
        The selected goal determines where the exploration loss starts. Its KL
        still uses the live network's full distribution over legal actions.

        Args:
            live_q: Online Q-values of shape (batch, T+1, agents, actions).
            target_q: Target Q-values with the same shape and observation order.
            available: Matching legal-action mask, including the final observation.

        Returns:
            Detached target utilities of shape (batch, T+1, agents). Empty action
            sets in replay padding receive a finite zero before mixing or softmax.
        """
        legal = available.bool()
        selector = live_q if self.double_q else target_q
        # Zero can beat all legal negative Q-values. Exclude illegal actions before
        # the argmax and handle empty sets only after gathering the target values.
        actions = selector.masked_fill(~legal, -th.inf).argmax(dim=-1, keepdim=True)
        values = target_q.gather(-1, actions).squeeze(-1)
        return values.masked_fill(~legal.any(dim=-1), 0.0)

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

        * "original" reuses the next utility from _target_utilities before mixing
          or termination masking. The released setting uses the online selector.
          Disabling double_q changes the selector here and in the bootstrap together.

          .. math::
              a_*^i = \arg\max_a Q_{\rm sel}^i(o_{t+1}^i,a),\qquad
              s_t^i = Q_{\theta^-}^i(o_{t+1}^i,a_*^i).

        * "paper" follows Eq. 4. Use the best current online utility, independent
          of double_q, the recorded action and the target network.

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

    def _aggregate_losses(
        self,
        team_squared: Tensor,
        individual_squared: Tensor,
        exploration: Tensor,
        distance: Tensor,
        lengths: Tensor,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]],
    ) -> Tensor:
        r"""Combine the four MASER objectives with direct coefficients from Eq. 10.

        For episode b with T_b valid transitions, let J_b be the sum of squared
        team TD errors and I_b the sum of squared individual errors over time
        and agents. D_bi is the mean distance error squared for agent i (Eq. 7).
        E_bi contains KL terms from the selected subgoal through the last valid
        transition, reduced in train while the agent's suffix is available.

        * "original" follows the reductions in the released maser_q_learner.py.
          E_bi is a suffix mean. Before replay weighting, every valid transition
          has equal TD weight and each episode-agent pair has equal auxiliary weight.

          .. math::
              L = \frac{\sum_b w_b (J_b + \lambda_I I_b)}{\sum_b T_b}
                + \frac{1}{BN}\sum_{b,i}w_b(\lambda_E E_{bi} + \lambda_D D_{bi}).

        * "paper" follows Jeon et al. (2022), Section 4.4, Eq. 10 and the text
          below it. E_bi is a suffix sum. The paper adds agent and episode terms
          but gives the TD errors per transition. We use a valid-step mean for
          each episode's TD terms so length alone gives no episode extra TD weight.

          .. math::
              L = \sum_b w_b \left[\frac{J_b + \lambda_I I_b}{T_b}
                + \sum_i(\lambda_E E_{bi} + \lambda_D D_{bi})\right].

        The modes never rescale the configured coefficients. To reproduce the old
        nested weights (ind, mix, expl, dis), set the three direct coefficients to
        0.001 times (ind, mix * expl, mix * dis) and select "original". The paper's
        batch sum can increase gradient magnitudes before clipping as B grows.

        Args:
            team_squared: Masked team TD errors squared, shape (B, T, 1).
            individual_squared: Masked individual TD errors squared, shape (B, T, N).
            exploration: Live-policy KL per episode and agent, shape (B, N).
            distance: Mean distance regression loss per episode and agent, shape (B, N).
            lengths: Positive valid transition counts (B,) on the loss device.
            per_weights: Optional detached importance weights w_b. Each scales all
                four terms in its row. Denominators are independent of these weights.

        Returns:
            Scalar loss retaining gradients to the live controller, mixer and distance
            network. The detached targets and unweighted PER priorities are unchanged.

        Raises:
            ValueError: Replay weights are invalid for this batch.
        """
        team = weight_episodes(team_squared, per_weights)
        individual = weight_episodes(individual_squared, per_weights)
        auxiliary = weight_episodes(self.expl * exploration + self.dis * distance, per_weights)
        if self.loss_aggregation == "original":
            steps = lengths.sum()
            return team.sum() / steps + self.ind * (individual.sum() / steps) + auxiliary.mean()

        # Reduce time and agents first. Dividing two (B,) tensors keeps each
        # episode aligned with its own length, even when the batch has one row.
        team_by_episode = team.sum(dim=(1, 2)) / lengths
        individual_by_episode = individual.sum(dim=(1, 2)) / lengths
        return (team_by_episode + self.ind * individual_by_episode + auxiliary.sum(dim=1)).sum()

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
        losses average ("original") or sum ("paper") over valid transitions starting
        at the selected subgoal, inclusive. See _aggregate_losses for the reductions
        across agents and episodes. Final observations and padding are excluded. Exploration
        minimizes KL from the live policy's softmax Q-values to a uniform distribution over
        available actions, training the live controller and its observation encoder. Target
        Q-values select fixed subgoals and supervise distance regression without receiving
        gradients. Each valid embedding distance trains the distance network through
        regression. Its detached negative supplies both individual and team rewards.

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
        observation = batch["obs"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        mask = transition_mask(batch)
        actions = transition_actions(batch, mask)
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

        # Both predictions use the executed actions. Keep the two gathers separate
        # to preserve the original accumulation order of team and individual gradients.
        chosen_action_qvals = mac_out[:, :-1].gather(dim=3, index=actions).squeeze(3)
        ind_qvals = mac_out[:, :-1].gather(dim=3, index=actions).squeeze(3)

        with th.no_grad():
            self.target_mac.init_hidden(batch.batch_size)
            target_q = th.stack(
                [self.target_mac.forward(batch, t=t) for t in range(batch.max_seq_length)],
                dim=1,
            )
        utilities = self._target_utilities(mac_out, target_q, avail_actions)
        # Align the same utility sequence with current and successor states.
        # QMIX flattens batch and time with view, so both slices must be contiguous.
        goal_utilities = utilities[:, :-1].contiguous()
        next_utilities = utilities[:, 1:].contiguous()

        # Distance supervision compares full target vectors. Zero unavailable
        # coordinates so the selection mask cannot dominate cosine similarity.
        target_ind_q = target_q[:, :-1].masked_fill(avail_actions[:, :-1] == 0, 0.0)

        chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])
        with th.no_grad():
            target_max_qvals = self.target_mixer(next_utilities, batch["state"][:, 1:])
            goal_target_max_qvals = self.target_mixer(goal_utilities, batch["state"][:, :-1])

        # ---------------- Subgoals and auxiliary objectives ---------------- #
        q_ind_tot_list = []
        for i in range(self.n_agents):
            # Keep both batch and time axes, including batches of one-step episodes.
            target_qtot_per_agent = (goal_target_max_qvals / self.n_agents).squeeze(-1)
            q_ind_tot_list.append(
                self.alpha * goal_utilities[:, :, i] + (1 - self.alpha) * target_qtot_per_agent
            )

        q_ind_tot = th.stack(q_ind_tot_list, dim=2)

        # Combine individual utility and a share of the joint utility, then pick
        # one real transition per episode/agent. Availability cannot identify padding:
        # replay storage may retain available actions at invalid or observation-only slots.
        # The argmax reduces (B, T, N) to (B, N); every row has a valid candidate.
        q_ind_tot = q_ind_tot.masked_fill(~valid_steps.unsqueeze(-1), -float("inf"))
        goal_indices = th.max(q_ind_tot, dim=1)[1]
        time_indices = th.arange(observation.shape[1], device=valid_steps.device)

        # Store only one floating-point reward per (episode, time, agent), even for
        # uint8 replay images. Padding and bootstrap-only observations stay at zero.
        intrinsic_rewards_ind = rewards.new_zeros(goal_utilities.shape)

        # Eq. 10 sums the KL terms from the subgoal onward. The release averages
        # that interval. Both reductions send gradients through the live policy.
        reduce_exploration = th.sum if self.loss_aggregation == "paper" else th.mean
        distance_list = []
        explore_list = []
        for i in range(batch.batch_size):
            valid_times = time_indices[valid_steps[i]]
            distance_subset = []
            explore_loss_subset = []
            for j in range(self.n_agents):
                # The selected goal is included, so this valid suffix is never empty.
                goal = goal_indices[i, j]
                post_goal = valid_times[valid_times >= goal]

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
                explore_loss_subset.append(reduce_exploration(explore_loss))

                # The target-Q action vectors define a cosine dissimilarity for every
                # valid transition. Select before the encoder/reduction so padding and
                # final observations never train its embeddings or dilute the mean.
                # Target-Q parameters receive no gradient from this fixed signal.
                valid_q = target_ind_q[i, valid_times, j]
                goal_q = target_ind_q[i, goal, j].expand_as(valid_q)
                dissimilarity = 1 - F.cosine_similarity(valid_q, goal_q, dim=-1, eps=1e-8)

                # Broadcast one goal embedding across valid times. Regression needs
                # gradients through both embeddings, including the distance CNN.
                # Reuse the same norm for reward shaping before subtracting the
                # regression target. Detach here to avoid building a second graph
                # or sending a time-expanded batch of goal images through the CNN.
                embedded = self.distance(observation[i, valid_times, j])
                embedded_goal = self.distance(observation[i, goal, j])
                distance = th.norm(embedded - embedded_goal, dim=-1)
                distance_subset.append((distance - dissimilarity).square().mean())
                # Indexed writes require the reward buffer's dtype. Under autocast
                # the embedding distance may be half while replay rewards are float.
                # Convert only the detached shaping signal, preserving the regression.
                intrinsic_rewards_ind[i, valid_times, j] = -distance.detach().to(rewards)

            explore_loss1 = th.stack(explore_loss_subset)
            explore_list.append(explore_loss1)

            distance1 = th.stack(distance_subset)
            distance_list.append(distance1)

        explore_losses = th.stack(explore_list)
        distance_losses = th.stack(distance_list)

        # Team TD uses the agent mean (B, T, 1). The individual targets below
        # also use each agent's own reward (B, T, N) before replay weighting.
        rewards += self.lam * intrinsic_rewards_ind.mean(dim=-1, keepdim=True)
        # -------------- End Subgoals and auxiliary objectives -------------- #

        # Calculate 1-step Q-Learning targets
        targets = one_step_returns(
            rewards,
            mask,
            target_max_qvals,
            self.args.gamma,
            terminated=terminated,
        )

        # Td-error
        # Bootstrap targets supervise the live network without receiving gradients
        # from this regression loss. Target synchronization happens separately.
        td_error = (
            chosen_action_qvals - targets.detach()
        )  # no gradient through target net, shape: (bs, t, 1)

        # The (B, T, 1) proxy reward broadcasts across the N agent shares.
        # Both allocation rules use the same next utilities as the team bootstrap.
        weights = self._reward_weights(
            mac_out[:, :-1],
            avail_actions[:, :-1],
            next_utilities,
            valid_steps,
        )
        individual_targets = one_step_returns(
            weights * rewards + self.lam * intrinsic_rewards_ind,
            mask,
            next_utilities,
            self.args.gamma,
            terminated=terminated,
        )
        td_individual_error = ind_qvals - individual_targets.detach()
        # Broadcast (B, T, 1) over agents. Count each valid transition once,
        # including true terminal transitions, before applying replay weights.
        masked_td_error = td_error * mask
        loss = self._aggregate_losses(
            masked_td_error.square(),
            (td_individual_error * mask).square(),
            explore_losses,
            distance_losses,
            mask.sum(dim=(1, 2)),
            per_weights,
        )

        # Backpropagation
        self.optimiser.zero_grad()
        loss.backward()
        log_now = t_env - self.log_stats_t >= self.args.learner_log_interval
        grad_norm = clip_grad_norm(
            self.params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=log_now,
        )
        self.optimiser.step()

        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval_episodes >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if log_now:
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
