from __future__ import annotations

import copy
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch as th

from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_mask,
)
from pymarlzooplus.components.data_processing.normalization import PopArt, make_value_normalizer
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import load_states
from pymarlzooplus.utils.learning.rl_utils import gae_returns, standardize_advantages
from pymarlzooplus.utils.runtime.config_utils import validate_ppo_epochs
from pymarlzooplus.utils.torch_utils import huber_loss, preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class happoLearner:
    """Sequential HAPPO policy updates coordinating an independent learner for each agent.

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
            AssertionError: The critic normalization mode is invalid.
            ValueError: The number of PPO optimization epochs is not a positive integer.
        """
        validate_ppo_epochs(args.ppo_epochs)
        self.args = args
        self.current_episode = 0
        self.n_agents = args.n_agents
        self.device = "cuda" if args.use_cuda else "cpu"

        # We don't use environments with heterogeneous agents, so just copying the same mac is ok
        self.learners = [
            happoAgentLearner(copy.deepcopy(mac), agent_id, scheme, logger, args)
            for agent_id in range(self.n_agents)
        ]

    def select_actions(
        self,
        ep_batch: EpisodeBatch,
        t_ep: int,
        t_env: int,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        test_mode: bool = False,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Collect each agent's actions and combine detached behavior statistics into the runner's
        joint tensors.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t_ep (int): Zero-based timestep within the current episode.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            bs (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous slice, or
                explicit index collection selecting batch/time entries. Defaults to
                ``slice(None)``.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Dict[str, Tensor]]: Joint actions and detached behavior-policy
                statistics/recurrent states, assembled in agent order.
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

    def init_hidden(self, batch_size: int) -> None:
        """Reset every per-agent actor and critic recurrent state for a new rollout batch.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """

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

    def get_hidden_states(self) -> Dict[str, Tensor]:
        """Combine current actor and critic recurrent states in the layout expected by
        ParallelRunner.

        Returns:
            Dict[str, Tensor]: Actor and critic hidden states concatenated across independent
                HAPPO agents.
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

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Update agents in randomized order and accumulate their policy-ratio correction factor.

        The batch includes a final state for bootstrapping.
        Only the per-agent training calls track gradients. The before/after policy
        evaluations provide fixed importance ratios for the remaining agents.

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

        bs = batch.batch_size
        max_t = batch.max_seq_length
        # One correction per episode transition, shape (B, T, 1). The product
        # accumulates likelihood ratios only for agents already updated in this pass.
        factor = th.ones((bs, max_t - 1, 1), device=self.device)

        for agent_id in th.randperm(self.n_agents):
            learner = self.learners[agent_id]
            with th.no_grad():
                old_log_pi_taken = learner.evaluate_actions(batch)[0]
            learner.train(batch, t_env, factor)
            # Later agents need the updated ratio without retaining either forward graph.
            with th.no_grad():
                log_pi_taken = learner.evaluate_actions(batch)[0]
                ratio = th.exp(log_pi_taken - old_log_pi_taken)
                factor = factor * th.prod(ratio, dim=-1, keepdim=True)

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: No value is returned.
        """
        [to_cuda(learner) for learner in self.learners]

    def save_models(self, path: str) -> None:
        """Save model settings, weights and optimizer state in the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        checkpoint_metadata.save(path, self.args)
        [learner.save_models(path) for learner in self.learners]

    def load_models(self, path: str) -> None:
        """Check model settings before restoring the saved network and optimizer states.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.

        Raises:
            ValueError: Checkpoint metadata is invalid or conflicts with the model.
        """
        checkpoint_metadata.validate(path, self.args)
        [learner.load_models(path) for learner in self.learners]


class happoAgentLearner:
    """Per-agent HAPPO trainer owning an actor, critic and their optimizers.

    The outer learner supplies a correction factor for policies already updated in
    the current joint pass. Each agent maintains independent return statistics
    when value normalization is enabled.

    Args:
        mac (Union[basicController, nonSharedController, maddpgController]): Controller
            providing the policy network and recurrent-state/action-selection interface.
        agent_id (int): Zero-based index identifying the selected agent or player.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(
        self,
        mac: Union[basicController, nonSharedController, maddpgController],
        agent_id: int,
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
            agent_id (int): Zero-based index identifying the selected agent or player.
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
            AssertionError: The critic normalization mode or agent settings are invalid.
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
        # Size identity features for the team before narrowing to one policy slot.
        input_shape = self.mac._get_input_shape(scheme)
        self.mac.policy_id = agent_id
        self.mac.n_agents = 1
        self.mac._build_agents(input_shape)

        self.agent_params = list(mac.parameters())
        self.agent_optimiser = learner_optimizer(args, self.agent_params)

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.mac.critic = self.critic

        self.critic_params = list(self.critic.parameters())
        self.critic_optimiser = learner_optimizer(args, self.critic_params)

        self.training_steps = 0
        self.log_stats_t = -self.args.learner_log_interval - 1

        self.use_huber_loss = args.use_huber_loss
        self.huber_delta = args.huber_delta
        self.value_normalizer = make_value_normalizer(args, self.device)
        self.gamma = args.gamma
        self.gae_lambda = args.gae_lambda
        self.data_chunk_length = args.data_chunk_length
        self.num_mini_batch = args.ppo_num_minibatches
        self.value_loss_coef = args.value_loss_coef

    def compute_returns(self, batch: Union[EpisodeBatch, Dict[str, Any]]) -> Tensor:
        r"""Compute GAE returns from stored rewards and denormalized behavior values.

        True terminals stop bootstrapping. Time-limit truncations retain their final value,
        while bootstrap-only observations and padding contribute no additional TD residual.

        .. math::

            \delta_t=r_t+\gamma c_t V_{t+1}-V_t,\quad A_t=m_t(\delta_t+\gamma\lambda c_t A_{t+1}),\quad R_t=m_t(A_t+V_t)

        c_t is one minus the true-terminal flag and m_t is the valid-transition mask. Values are
        denormalized before the recursion when value normalization is used. Padding contributes
        neither a target nor a propagated advantage; time-limit truncations can retain their
        bootstrap value.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.

        Returns:
            Tensor: Return or advantage targets aligned with valid episode transitions.
        """

        values = batch["values"][:, :, self.agent_id]
        if self.value_normalizer is not None:
            values = self.value_normalizer.denormalize(values)
        return gae_returns(
            batch["reward"][:, :-1],
            values,
            1 - batch["terminated"][:, :-1].float(),
            transition_mask(batch),
            self.gamma,
            self.gae_lambda,
        )

    def compute_advantages(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], returns: Tensor
    ) -> Tensor:
        """Compute advantages in reward units, then standardize valid transitions.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.

        Returns:
            Tensor: Return or advantage targets aligned with valid episode transitions.
        """
        mask = transition_mask(batch)
        values = batch["values"][:, :-1, self.agent_id]
        if self.value_normalizer is not None:
            values = self.value_normalizer.denormalize(values)
        advantages = returns - values
        return standardize_advantages(advantages, mask)

    def evaluate_actions(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], during_training: bool = False
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluate the selected agent's recorded actions and return log probabilities, entropy,
        and policy probabilities.

        Full episodes use the initial stored recurrent state; training minibatches use stored
        chunk-start states and their boundary masks.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            during_training (bool): Whether the input is a prepared training minibatch rather
                than a complete rollout batch. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Taken-action log probabilities, per-entry entropy,
                and full action probabilities, in that order.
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

    def train(self, batch: Union[EpisodeBatch, Dict[str, Any]], t_env: int, factor: Tensor) -> None:
        """Run this agent's PPO updates with the current sequential-policy correction.

        GAE uses the statistics that decoded the collected predictions. PopArt then
        adjusts this agent's value head and clipping references once per rollout.
        ValueNorm updates only during critic fitting. Raw returns need no conversion.
        The logged policy ratio averages all valid decisions across PPO epochs,
        including each decision once per epoch in which it was evaluated.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            factor (Tensor): HAPPO product of previous agents' policy ratios, correcting the
                current agent's sequential update.

        Returns:
            None: No value is returned.
        """

        if not transition_mask(batch).any():
            return

        # Calculate GAE returns
        returns = self.compute_returns(batch)

        # Calculate advantages based on the GAE returns
        advantages = self.compute_advantages(batch, returns)

        # Use real returns before recurrent padding or repeated PPO epochs. Apply
        # the same affine transform to the clipping reference, never to the rollout.
        rescaling = None
        if isinstance(self.value_normalizer, PopArt):
            valid = transition_mask(batch).bool()
            rescaling = self.value_normalizer.update_and_rescale(
                returns[valid].reshape(-1, 1), self.critic.v_out
            )

        # Initialize stats
        actor_train_stats = None
        critic_train_stats = None

        for _ in range(self.args.ppo_epochs):
            for indices in self.minibatch_indices(batch):
                mini_batch = self.create_mini_batch(
                    batch, returns, advantages, factor, indices, len(indices)
                )
                if rescaling is not None:
                    scale, shift = rescaling
                    mini_batch["values"] = mini_batch["values"] * scale + shift

                # Train Actor
                actor_train_stats = self.train_actor(mini_batch, actor_train_stats)

                # Train Critic
                critic_train_stats = self.train_critic(mini_batch, critic_train_stats)

            self.training_steps += 1

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            ts_logged = len(critic_train_stats["critic_loss"])
            for key in critic_train_stats.keys():
                self.logger.log_stat(key, sum(critic_train_stats[key]) / ts_logged, t_env)
            # A short recurrent chunk can have fewer decisions than a full one.
            # Weight only the ratio by valid counts. Other metrics keep their
            # existing per-update averages.
            weights = actor_train_stats.pop("ratio_weight")
            for key, values in actor_train_stats.items():
                if key == "ratio":
                    mean = float(np.average(values, weights=weights))
                else:
                    mean = sum(values) / len(values)
                self.logger.log_stat(key, mean, t_env)
            self.log_stats_t = t_env

    def train_actor(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        running_log: Optional[Dict[str, List[float]]],
    ) -> Dict[str, List[float]]:
        r"""Apply the clipped, factor-corrected policy objective and entropy regularization to one
        actor minibatch.

        .. math::

            \rho=\exp(\log\pi_\theta(a)-\log\pi_{\mathrm{old}}(a)),\quad L_\pi=-\mathbb{E}[\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A)]

        A is the fixed behavior-policy advantage and epsilon is the PPO clipping range. The
        implementation applies its validity mask, entropy coefficient, and agent/minibatch
        reductions around this surrogate. HAPPO additionally weights the surrogate by the
        accumulated ratios of already-updated agents.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            running_log: Diagnostics from earlier actor minibatches, or None for the first.

        Returns:
            Updated diagnostics. Each ratio is the mean unclipped likelihood ratio
            over valid decisions in this minibatch. Its weight is the number of
            those decisions, used only to aggregate the logged ratio.
        """

        if running_log is None:
            running_log = {
                "advantage_mean": [],
                "pg_loss": [],
                "agent_grad_norm": [],
                "pi_max": [],
                "entropy": [],
                "ratio": [],
                "ratio_weight": [],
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
        # Multiply the clipped surrogate by the accumulated teammate correction.
        # Detaching that factor prevents this actor loss from updating earlier actors;
        # mask.sum() normalizes over valid transitions in this agent minibatch.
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

        valid_count = mask.sum().item()
        running_log["advantage_mean"].append((adv_targ * mask).sum().item() / valid_count)
        running_log["pg_loss"].append(pg_loss.item())
        running_log["agent_grad_norm"].append(grad_norm.item())
        running_log["pi_max"].append((pi.max(dim=-1)[0] * mask).sum().item() / valid_count)
        running_log["entropy"].append(entropy.item())

        # The runner can store a log probability at the final observation.
        # Re-evaluation uses log(1) there, so that ratio can differ from one
        # even before training. Exclude it and padding using the loss mask.
        valid_ratios = ratios.detach().masked_fill(mask == 0, 0)
        running_log["ratio"].append(valid_ratios.sum().item() / valid_count)
        running_log["ratio_weight"].append(valid_count)

        return running_log

    def train_critic(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        running_log: Optional[Dict[str, List[float]]],
    ) -> Dict[str, List[float]]:
        """Fit this agent's critic to valid return targets in the selected units.

        Both loss branches compare predictions with returns from the same
        valid transitions. The normalization mode determines which statistics
        convert each raw return R to a target (R - mean) / std.

        * "none" uses R directly. Predictions and clipping references are
          already in reward units.
        * "valuenorm" reproduces PKU-MARL/TRPO-PPO-in-MARL's cal_value_loss.
          Its helper is named PopArt, but each call updates only the running
          moments. The clipped branch sees the first update and the ordinary
          branch sees a second update on the same returns. When the return
          distribution changes, these targets can differ.
        * "valuenorm_per_minibatch" follows PKU-MARL/HARL's VCritic update
          schedule. Update this agent's moments once and reuse the normalized
          tensor so only the predictions differ between the two loss branches.
          Both ValueNorm schedules revisit the returns in each PPO epoch and
          leave the critic weights and clipping references on their existing scale.
        * "popart" uses the moments set once in train before the PPO epochs.
          That step also rescales the value head and minibatch clipping references
          to preserve predictions in reward units. Keep the moments fixed here.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            running_log: Per-update diagnostic lists, or None on the first critic minibatch.

        Returns:
            Dict[str, List[float]]: Diagnostic lists updated with the current optimization step
                and returned for subsequent averaging.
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
        # Recurrent chunks need padding for the unroll, but only real rows should
        # contribute to the statistics, the loss and the reported minibatch means.
        valid = mask.squeeze(-1).bool()
        values = critic_returns[0][valid]
        old_values = old_values[valid]
        returns = returns[valid]
        value_pred_clipped = old_values + (values - old_values).clamp(
            -self.args.ppo_clip_epsilon, self.args.ppo_clip_epsilon
        )

        if self.value_normalizer is None:
            clipped_targets = targets = returns
        elif isinstance(self.value_normalizer, PopArt):
            clipped_targets = targets = self.value_normalizer(returns, train=False)
        elif self.args.value_normalization == "valuenorm_per_minibatch":
            # One call updates this agent's moments and normalizes all valid rows.
            clipped_targets = targets = self.value_normalizer(returns)
        else:
            # Preserve the released HAPPO order even when the targets differ.
            clipped_targets = self.value_normalizer(returns)
            targets = self.value_normalizer(returns)
        error_clipped = clipped_targets - value_pred_clipped
        error_original = targets - values

        # Compute loss
        if self.use_huber_loss is True:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = error_clipped.square() / 2
            value_loss_original = error_original.square() / 2

        # Clip value loss
        value_loss = th.max(value_loss_original, value_loss_clipped)

        value_loss = value_loss.mean() * self.value_loss_coef

        # Optimise Critic
        self.critic_optimiser.zero_grad()
        value_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.args.grad_norm_clip)
        self.critic_optimiser.step()

        running_log["critic_loss"].append(value_loss.item())
        running_log["critic_grad_norm"].append(grad_norm.item())
        running_log["q_taken_mean"].append(values.mean().item())
        running_log["returns_mean"].append(returns.mean().item())
        running_log["td_error_abs"].append(error_original.abs().mean().item())

        return running_log

    def minibatch_indices(self, batch: Union[EpisodeBatch, Dict[str, Any]]) -> List[ndarray]:
        """Shuffle valid transitions or within-episode chunks without dropping short tails.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.

        Returns:
            List[ndarray]: Shuffled index partitions, including the final remainder; an empty
                valid population returns an empty list.
        """
        if self.num_mini_batch < 1 or self.data_chunk_length < 1:
            raise ValueError("Minibatch count and recurrent chunk length must be positive")
        mask = transition_mask(batch).squeeze(-1)
        if self.mac.agent.use_rnn:
            # Pad only the time axis so the final short chunk stays within
            # its episode. One batched reduction avoids a GPU sync per chunk.
            width = self.data_chunk_length
            padded = th.nn.functional.pad(mask, (0, (-mask.size(1)) % width))
            mask = padded.reshape(mask.size(0), padded.size(1) // width, width).any(dim=-1)
        valid = mask.reshape(-1).nonzero(as_tuple=True)[0].cpu().numpy()
        if len(valid) == 0:
            return []
        shuffled = valid[th.randperm(len(valid)).numpy()]
        return np.array_split(shuffled, min(self.num_mini_batch, len(valid)))

    def create_mini_batch(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        returns: Tensor,
        advantages: Tensor,
        factor: Tensor,
        indices: Union[Sequence[int], ndarray, Tensor],
        mini_batch_size: int,
    ) -> Dict[str, Any]:
        """Select agent transitions or contiguous chunks and their exact initial recurrent states.

        Chunk identifiers use episode-major order. Selected chunks are then stacked in time-major
        order for the GRU. A short final chunk is zero-padded and masked, never joined to another
        episode or silently dropped.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.
            advantages (Tensor): Advantage estimates aligned with the sampled actions; learners
                normalize these over valid transitions when configured.
            factor (Tensor): HAPPO product of previous agents' policy ratios, correcting the
                current agent's sequential update.
            indices (Union[Sequence[int], ndarray, Tensor]): Selected entry indices in the
                ordering used by the buffer or minibatch sampler.
            mini_batch_size (int): Number of episodes, samples, or recurrent chunks in the
                selected batch. Accepted for interface compatibility; this implementation does
                not read it directly.

        Returns:
            Dict[str, Any]: Named minibatch tensors and metadata. Recurrent batches preserve
                chunk ordering and the hidden state at each chunk boundary.
        """
        max_ts = batch["max_seq_length"] - 1
        agent_slice = slice(self.agent_id, self.agent_id + 1)
        fields = {
            key: batch[key][:, :max_ts, agent_slice]
            for key in (
                "obs",
                "actions",
                "actions_onehot",
                "avail_actions",
                "log_probs",
                "values",
            )
        }
        fields.update(
            {key: batch[key][:, :max_ts] for key in ("state", "reward", "terminated", "filled")}
        )
        if self.args.obs_individual_obs:
            # The centralized critic consumes all observations, the actor only its own.
            fields["team_obs"] = batch["obs"][:, :max_ts]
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

    def save_models(self, path: str) -> None:
        """Save this agent's networks, optimizers and any enabled value statistics.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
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
        if self.value_normalizer is not None:
            th.save(
                self.value_normalizer.state_dict(),
                "{}/agent_{}/value_normalizer.th".format(path, self.agent_id),
            )

    def load_models(self, path: str) -> None:
        """Restore this agent's weights, optimizer history and enabled value statistics.

        Args:
            path (str): Parent checkpoint directory containing this agent's subdirectory.

        Returns:
            None: Updates the owned state in place while keeping both configured rates.

        Raises:
            FileNotFoundError: A required file is absent. Both ValueNorm and PopArt
                require value_normalizer.th for each agent.
            RuntimeError: Saved model or normalizer keys/shapes do not match this learner.
        """
        agent_path = os.path.join(path, f"agent_{self.agent_id}")
        self.mac.load_models(agent_path)
        load_states(
            agent_path,
            {
                "critic.th": self.critic,
                "agent_opt.th": self.agent_optimiser,
                "critic_opt.th": self.critic_optimiser,
            },
        )
        if self.value_normalizer is not None:
            normalizer_path = os.path.join(agent_path, "value_normalizer.th")
            self.value_normalizer.load_state_dict(
                th.load(normalizer_path, map_location=self.device),
                strict=True,
            )
