from __future__ import annotations

import copy
import os
from functools import cached_property
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import torch as th

from pymarlzooplus.components.action_selection.selectors import policy_log_probabilities
from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_mask,
)
from pymarlzooplus.components.data_processing.normalization import PopArt, make_value_normalizer
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.critics import REGISTRY as critic_registry
from pymarlzooplus.utils.learning import checkpoint_metadata
from pymarlzooplus.utils.learning.checkpoint_utils import load_states
from pymarlzooplus.utils.learning.learner_utils import reduce_minibatch_stats
from pymarlzooplus.utils.learning.rl_utils import gae_returns, standardize_advantages
from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames
from pymarlzooplus.utils.runtime.config_utils import (
    validate_happo_networks,
    validate_policy_loss_weights,
    validate_ppo_epochs,
    validate_ppo_minibatches,
    validate_ppo_value_loss,
)
from pymarlzooplus.utils.torch_utils import (
    clip_grad_norm,
    huber_loss,
    preserve_optimizer_bindings,
    recurrent_boundaries,
    to_cuda,
)

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class _RolloutLayout:
    """Share transition validity and GRU reset positions for one joint HAPPO update.

    Args:
        batch: Rollout with a final observation, identical for every agent.
        chunk_length: Number of steps per recurrent chunk, or None for feed-forward
            policies. Short final chunks never cross episode boundaries.

    Attributes:
        mask: Floating (episodes, time, 1) loss mask on the learner device.
        valid: CPU indices of real transitions or nonempty chunks in episode order.
        chunks: CPU validity matrix (chunks, chunk length) including padded tails.
        boundaries: Segment endpoints for full-rollout policy evaluations.
    """

    def __init__(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], chunk_length: Optional[int]
    ) -> None:
        """Prepare this rollout's indexing metadata before any agent is updated.

        Args:
            batch: Collected transitions on the training device.
            chunk_length: Positive recurrent width, or None to shuffle transitions.

        Returns:
            None. No batch tensors are modified or retained beyond this update.

        Raises:
            ValueError: A recurrent chunk would have no timesteps.
        """
        self.mask: Tensor = transition_mask(batch)
        # Python slices and GRU segment bounds need host integers. Copy a compact
        # boolean mask once per rollout. Subsequent variable-length index
        # calculations use this CPU snapshot.
        self._transitions: Tensor = self.mask.squeeze(-1).bool().cpu()
        valid = self._transitions
        self.boundaries: Optional[Tuple[int, ...]] = None
        self.chunks: Optional[Tensor] = None
        if chunk_length is not None:
            if chunk_length < 1:
                raise ValueError("Recurrent chunk length must be positive")
            self.boundaries = recurrent_boundaries(valid.transpose(0, 1))
            padding = (-valid.size(1)) % chunk_length
            self.chunks = th.nn.functional.pad(valid, (0, padding)).reshape(-1, chunk_length)
            valid = self.chunks.any(dim=1)
        self.valid: Tensor = valid.reshape(-1).nonzero(as_tuple=True)[0]

    def valid_rows(self, mask: Tensor) -> Union[slice, Tensor]:
        """Select valid flattened rows without asking the GPU for the output length.

        Args:
            mask: CPU validity in the order of the tensor to index. Rollout
                returns use episode order and recurrent chunks use time order.

        Returns:
            A full slice when all rows are valid, otherwise a single index
            tensor on the learner device reusable across aligned fields.
        """
        rows = mask.reshape(-1).nonzero(as_tuple=True)[0]
        if rows.numel() == mask.numel():
            return slice(None)
        return rows.to(self.mask.device, non_blocking=True)

    @cached_property
    def return_rows(self) -> Union[slice, Tensor]:
        """Select unpadded PopArt targets from the rollout before chunk shuffling.

        Returns:
            One selection shared by every agent. Other normalization modes
            never request it and incur no transfer for these indices.
        """
        return self.valid_rows(self._transitions)


def _valid_minibatch_rows(batch: Union[EpisodeBatch, Dict[str, Any]]) -> Union[slice, Tensor]:
    """Locate actual decisions in a time-major flattened HAPPO minibatch.

    Args:
        batch: One row per chunk position with a (rows, 1, 1) binary mask.
            The sampler also supplies row indices from the CPU rollout layout.

    Returns:
        A full slice or the valid row indices on the learner device. Both
        losses share the selection. Only standalone calls without sampler
        metadata need to determine the nonzero count on the learner device.
    """
    if isinstance(batch, dict) and "valid_rows" in batch:
        return batch["valid_rows"]
    return batch["mask"].reshape(-1).nonzero(as_tuple=True)[0]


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
            AssertionError: Invalid network, loss, normalization or minibatch settings.
            ValueError: The number of PPO optimization epochs is not a positive integer.
        """
        validate_happo_networks(args)
        validate_ppo_epochs(args.ppo_epochs)
        validate_ppo_minibatches(args)
        validate_ppo_value_loss(args)
        validate_policy_loss_weights(args)
        self.args = args
        self.logger = logger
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
        At each logging interval the coordinator records one mean per metric
        and each agent's own value under its stable, zero-based ID.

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

        layout = _RolloutLayout(batch, self.args.data_chunk_length if self.args.use_rnn else None)
        order = th.randperm(self.n_agents, device="cpu")
        if layout.valid.numel() == 0:
            return

        bs = batch.batch_size
        max_t = batch.max_seq_length
        # One correction per episode transition, shape (B, T, 1). The product
        # accumulates likelihood ratios only for agents already updated in this pass.
        factor = th.ones((bs, max_t - 1, 1), device=self.device)
        agent_stats: Dict[int, Dict[str, float]] = {}

        for agent_id in order.tolist():
            learner = self.learners[agent_id]
            with th.no_grad():
                old_log_pi_taken = learner.evaluate_actions(batch, layout=layout)[0]
            stats = learner.train(batch, t_env, factor, layout=layout)
            if stats:
                agent_stats[learner.agent_id] = stats
            # Later agents need the updated ratio without retaining either forward graph.
            with th.no_grad():
                log_pi_taken = learner.evaluate_actions(batch, layout=layout)[0]
                ratio = th.exp(log_pi_taken - old_log_pi_taken)
                factor = factor * th.prod(ratio, dim=-1, keepdim=True)

        # W&B has one slot per metric at a given step. Reduce in ID order so a
        # shuffle cannot change the summation order or the identity of a series.
        # Advance the logging interval only after collecting the entire team.
        if len(agent_stats) == self.n_agents:
            for key in agent_stats[0]:
                total = sum(agent_stats[i][key] for i in range(self.n_agents))
                self.logger.log_stat(key, total / self.n_agents, t_env)
            for learner in self.learners:
                agent_id = learner.agent_id
                for key, value in agent_stats[agent_id].items():
                    self.logger.log_stat(f"agent_{agent_id}/{key}", value, t_env)
                learner.log_stats_t = t_env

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
        self.data_chunk_length = args.data_chunk_length if args.use_rnn else None
        self.num_mini_batch = args.ppo_num_minibatches
        self.value_loss_coef = args.value_loss_coef

    def compute_returns(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], mask: Optional[Tensor] = None
    ) -> Tensor:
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
            mask: Shared transition mask on the batch device. Standalone calls
                derive it from the rollout.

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
            transition_mask(batch) if mask is None else mask,
            self.gamma,
            self.gae_lambda,
        )

    def compute_advantages(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        returns: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute advantages in reward units, then standardize valid transitions.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.
            mask: Optional precomputed transition mask aligned with returns.

        Returns:
            Tensor: Return or advantage targets aligned with valid episode transitions.
        """
        if mask is None:
            mask = transition_mask(batch)
        values = batch["values"][:, :-1, self.agent_id]
        if self.value_normalizer is not None:
            values = self.value_normalizer.denormalize(values)
        advantages = returns - values
        return standardize_advantages(advantages, mask)

    def evaluate_actions(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        during_training: bool = False,
        layout: Optional[_RolloutLayout] = None,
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
            layout: Shared validity and GRU segmentation for a full rollout. A prepared
                minibatch carries its own segmentation in shuffled chunk order.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Taken-action log probabilities, per-entry entropy,
                and full action probabilities, in that order.
        """

        if during_training is False:
            agent_id = self.agent_id

            mask = layout.mask if layout is not None else transition_mask(batch)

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
                boundaries=layout.boundaries if layout is not None else None,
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
                boundaries=batch.get("boundaries") if isinstance(batch, dict) else None,
            ).unsqueeze(2)

        # Categorical divides by the legal mass even when given softmax
        # probabilities. Repeat that normalization for PPO and the sequential
        # teammate correction. Empty padding cannot enter a zero denominator.
        pi = mac_out[:, :, :1, :]
        mass = pi.sum(dim=-1, keepdim=True)
        pi = pi / mass.clamp_min(th.finfo(pi.dtype).tiny)
        # An ignored decision has log probability zero, hence a neutral ratio.
        # Each local policy has one agent slot even in the full team rollout.
        pi = th.where(mask.unsqueeze(-1) == 0, 1.0, pi)
        log_pi = policy_log_probabilities(pi)
        # A padding placeholder need not be a valid action index. It must
        # never be passed to gather, even though its score is ignored below.
        selected = actions[:, :, agent_id, :].masked_fill(mask == 0, 0).unsqueeze(-1)
        log_pi_taken = log_pi.gather(-1, selected).squeeze(-1)
        entropy = -(pi * log_pi).sum(dim=-1)

        return log_pi_taken, entropy, pi

    def train(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        t_env: int,
        factor: Tensor,
        layout: Optional[_RolloutLayout] = None,
    ) -> Dict[str, float]:
        """Run this agent's PPO updates with the current sequential-policy correction.

        GAE uses the statistics that decoded the collected predictions. PopArt then
        adjusts this agent's value head and clipping references once per rollout.
        ValueNorm updates only during critic fitting. Raw returns need no conversion.
        The logged policy ratio averages all valid decisions across PPO epochs,
        including each decision once per epoch in which it was evaluated.
        The actor and critic finish backward before releasing each minibatch.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            factor (Tensor): HAPPO product of previous agents' policy ratios, correcting the
                current agent's sequential update.
            layout: Input mask and population shared by all agents. Direct calls
                prepare these once for this agent's PPO epochs.

        Returns:
            Detached scalar diagnostics for this agent when logging is due, or
            an empty mapping. The coordinator publishes the full team together.
            Standalone calls retain the original single-learner logging behavior.
        """
        standalone = layout is None
        if layout is None:
            width = self.data_chunk_length if self.mac.agent.use_rnn else None
            layout = _RolloutLayout(batch, width)
        if layout.valid.numel() == 0:
            return {}

        returns = self.compute_returns(batch, layout.mask)
        advantages = self.compute_advantages(batch, returns, layout.mask)

        # Use real returns before recurrent padding or repeated PPO epochs. Apply
        # the same affine transform to the clipping reference, never to the rollout.
        rescaling = None
        if isinstance(self.value_normalizer, PopArt):
            rescaling = self.value_normalizer.update_and_rescale(
                returns.reshape(-1, 1)[layout.return_rows], self.critic.v_out
            )

        collect_stats = t_env - self.log_stats_t >= self.args.learner_log_interval
        actor_train_stats = {}
        critic_train_stats = {}

        for _ in range(self.args.ppo_epochs):
            for indices in self.minibatch_indices(batch, layout):
                mini_batch = self.create_mini_batch(
                    batch, returns, advantages, factor, indices, len(indices), layout=layout
                )
                if rescaling is not None:
                    scale, shift = rescaling
                    mini_batch["values"] = mini_batch["values"] * scale + shift

                actor_train_stats = self.train_actor(
                    mini_batch, actor_train_stats, collect_stats=collect_stats
                )
                critic_train_stats = self.train_critic(
                    mini_batch, critic_train_stats, collect_stats=collect_stats
                )
                # Assignment evaluates the next gather while the old value is still
                # live. Release its image storage before constructing the next batch.
                del mini_batch

            self.training_steps += 1

        if not collect_stats:
            return {}

        # Weight the ratio by valid decisions, including short chunks. Keep
        # per-update means for all other metrics and the critic-first log order.
        weights = actor_train_stats.pop("ratio_weight")
        stats = reduce_minibatch_stats(
            {**critic_train_stats, **actor_train_stats},
            weights={"ratio": weights},
        )
        if standalone:
            for key, value in stats.items():
                self.logger.log_stat(key, value, t_env)
            self.log_stats_t = t_env
        return stats

    def train_actor(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        running_log: Optional[Dict[str, List[Tensor]]],
        collect_stats: bool = True,
    ) -> Dict[str, List[Tensor]]:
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
            running_log: Detached scalar diagnostics from earlier actor minibatches.
            collect_stats: Whether this rollout is due for logging.

        Returns:
            Updated diagnostics on the learner device, or an empty mapping between
            log intervals. The weight of each ratio counts the valid decisions
            used in its minibatch mean.
        """

        # Keep every position for the recurrent pass. The final observation
        # and padded chunk tail have no behavior action for the objective.
        # Select real rows before exp and multiplication because even a zero
        # loss mask cannot remove an overflow or NaN from these operations.
        log_pi_taken, entropy, pi = self.evaluate_actions(batch, during_training=True)
        valid = _valid_minibatch_rows(batch)
        adv_targ = batch["advantages"][valid]
        factor = batch["factor"].detach()[valid]
        old_log_pi_taken = batch["log_probs"].detach().squeeze(3)[valid]
        ratios = th.prod(th.exp(log_pi_taken[valid] - old_log_pi_taken), dim=-1, keepdim=True)
        surr1 = ratios * adv_targ
        surr2 = (
            th.clamp(ratios, 1 - self.args.ppo_clip_epsilon, 1 + self.args.ppo_clip_epsilon)
            * adv_targ
        )
        # The detached teammate correction cannot update earlier actors.
        # Normalize both losses by the same number of executed decisions.
        valid_count = batch["mask"].sum()
        pg_loss = -(factor * th.min(surr1, surr2)).sum() / valid_count
        entropy = entropy[valid].sum() / valid_count
        pg_loss -= self.args.entropy_coef * entropy

        # Optimise Actor
        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        grad_norm = clip_grad_norm(
            self.agent_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=collect_stats,
        )
        self.agent_optimiser.step()

        if not collect_stats:
            return {}
        if not running_log:
            running_log = {
                "advantage_mean": [],
                "pg_loss": [],
                "agent_grad_norm": [],
                "pi_max": [],
                "entropy": [],
                "ratio": [],
                "ratio_weight": [],
            }

        # Keep the precision of the old Python divisions. All diagnostic
        # reductions are detached so they cannot retain the policy graph.
        count = valid_count.double()
        running_log["advantage_mean"].append(adv_targ.detach().sum() / count)
        running_log["pg_loss"].append(pg_loss.detach())
        running_log["agent_grad_norm"].append(grad_norm.detach())
        running_log["pi_max"].append(pi.detach().amax(dim=-1)[valid].sum() / count)
        running_log["entropy"].append(entropy.detach())

        running_log["ratio"].append(ratios.detach().sum() / count)
        running_log["ratio_weight"].append(count)

        return running_log

    def train_critic(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        running_log: Optional[Dict[str, List[Tensor]]],
        collect_stats: bool = True,
    ) -> Dict[str, List[Tensor]]:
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
            running_log: Detached scalar diagnostics from earlier critic minibatches.
            collect_stats: Whether this rollout is due for logging.

        Returns:
            Updated diagnostics on the learner device, or an empty mapping between
            log intervals. Value normalization and optimization always run.
        """

        returns = batch["returns"].squeeze(2)
        old_values = batch["values"].squeeze(2).squeeze(2)
        mask = batch["mask"].squeeze(2)
        hidden_states = None
        if self.mac.critic.use_rnn_critic is True:
            hidden_states = batch["hidden_states_critic"]

        # Prepared dictionaries include CPU indexing metadata. Standalone
        # EpisodeBatch callers can still supply the recurrent mask alone.
        metadata = batch if isinstance(batch, dict) else {}
        critic_returns = self.critic(
            batch,
            t=0,
            hidden_states=hidden_states,
            masks=mask,
            boundaries=metadata.get("boundaries"),
        )
        # Share the selected positions across all three tensors. Indexing
        # each one by a CUDA boolean mask would rediscover the same rows.
        valid = _valid_minibatch_rows(batch)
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
        grad_norm = clip_grad_norm(
            self.critic_params,
            self.args.grad_norm_clip,
            enabled=self.args.use_grad_norm_clip,
            collect_stats=collect_stats,
        )
        self.critic_optimiser.step()

        if not collect_stats:
            return {}
        if not running_log:
            running_log = {
                "critic_loss": [],
                "critic_grad_norm": [],
                "td_error_abs": [],
                "returns_mean": [],
                "q_taken_mean": [],
            }

        running_log["critic_loss"].append(value_loss.detach())
        running_log["critic_grad_norm"].append(grad_norm.detach())
        running_log["q_taken_mean"].append(values.detach().mean())
        running_log["returns_mean"].append(returns.detach().mean())
        running_log["td_error_abs"].append(error_original.detach().abs().mean())

        return running_log

    def minibatch_indices(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], layout: Optional[_RolloutLayout] = None
    ) -> List[Tensor]:
        """Draw a fresh permutation of the rollout's fixed population each PPO epoch.

        Args:
            batch: Collected transitions including the last bootstrap observation.
            layout: Cached valid transitions or chunks. Standalone calls derive it
                from the batch.

        Returns:
            Nonempty partitions in shuffle order. Chunk IDs stay on the CPU for
            Python slicing. Feed-forward indices reside on the rollout device.

        Raises:
            ValueError: Minibatch count or active recurrent chunk length is not positive.
        """
        if self.num_mini_batch < 1:
            raise ValueError("ppo_num_minibatches must be positive")
        if layout is None:
            layout = _RolloutLayout(batch, self.data_chunk_length)
        valid = layout.valid
        if valid.numel() == 0:
            return []
        # HAPPO also shuffles one full minibatch. Keep the CPU draw in the
        # per-agent epoch loop so all later agents see the same RNG stream.
        shuffled = valid[th.randperm(len(valid), device="cpu")]
        if layout.chunks is None:
            shuffled = shuffled.to(layout.mask.device, non_blocking=True)
        return list(th.tensor_split(shuffled, min(self.num_mini_batch, len(valid))))

    def _select_image_rows(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        indices: Tensor,
        max_ts: int,
        indexed: bool,
    ) -> Dict[str, Union[Tensor, IndexedFrames]]:
        """Select local and joint images in exactly the order used for PPO targets.

        Args:
            batch: Rollout with original observation and state tensors. Only a
                declared image layout guarantees that they share storage.
            indices: Shuffled CPU chunk IDs or flat transition IDs on the learner.
            max_ts: Number of transition slots per episode, excluding bootstrap.
            indexed: Defer selection to the CNN. Independent image tensors can
                also use indexed calls without assuming they share storage.

        Returns:
            Actor and critic image fields. With a positive CNN limit both refer to
            rollout storage and only coordinates are shuffled. Otherwise the actor
            views one agent of the gathered joint tensor. Frozen features can also
            provide the centralized critic's optional team observations as a view.
        """
        device = batch["obs"].device
        if self.mac.agent.use_rnn:
            length = self.data_chunk_length
            per_episode = (max_ts + length - 1) // length
            # Match the time-major stack of chunks used for actions and hidden
            # states. Keep the CPU sampler and transfer only integer coordinates.
            start = (indices % per_episode) * length
            steps = start + th.arange(length, device="cpu").unsqueeze(1)
            episodes = (indices // per_episode).expand_as(steps)
            positions = th.stack((episodes, steps.masked_fill(steps >= max_ts, -1)))
            episodes, steps = positions.reshape(2, -1).to(device, non_blocking=True)
        else:
            episodes, steps = indices // max_ts, indices % max_ts

        if indexed:
            # The actor and critic have independent CNNs. Share the coordinates,
            # never their learned features. The critic may split a team across
            # CNN calls and joins its features before the recurrent update.
            agents = th.arange(self.n_agents, device=device)
            rows = th.broadcast_tensors(episodes[:, None], steps[:, None], agents)
            joint = th.stack(rows, dim=-1)
            return {
                "obs": IndexedFrames(batch["obs"], joint[:, self.agent_id]),
                "state": IndexedFrames(batch["state"], joint),
            }

        # Advanced indexing allocates one shared tensor. Only synthetic tail
        # positions are zeroed. Existing masked rollout rows remain unchanged.
        team = batch["obs"][episodes, steps].unsqueeze(1)
        if self.mac.agent.use_rnn and max_ts % self.data_chunk_length:
            team.masked_fill_((steps < 0).view(-1, *([1] * (team.ndim - 1))), 0)
        result: Dict[str, Union[Tensor, IndexedFrames]] = {
            "obs": team[:, :, self.agent_id : self.agent_id + 1],
            "state": team if self.critic.is_image else team.flatten(2),
        }
        if self.args.obs_individual_obs:
            result["team_obs"] = team
        return result

    def create_mini_batch(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        returns: Tensor,
        advantages: Tensor,
        factor: Tensor,
        indices: Union[Sequence[int], ndarray, Tensor],
        mini_batch_size: int,
        layout: Optional[_RolloutLayout] = None,
    ) -> Dict[str, Any]:
        """Select agent transitions or contiguous chunks and their exact initial recurrent states.

        Chunk identifiers use episode-major order. Selected chunks are then stacked in time-major
        order for the GRU. A short final chunk is zero-padded and masked, never joined to another
        episode or silently dropped. Image fields follow the same ordering through a
        shared gather or deferred frame coordinates.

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
            layout: Validity metadata for this rollout. The actor and critic
                share the selected chunks' segment endpoints.

        Returns:
            Dict[str, Any]: Named minibatch tensors and metadata. Recurrent batches preserve
                chunk ordering and the hidden state at each chunk boundary.
        """
        max_ts = batch["max_seq_length"] - 1
        agent_slice = slice(self.agent_id, self.agent_id + 1)
        fields = {
            key: batch[key][:, :max_ts, agent_slice]
            for key in (
                "actions",
                "actions_onehot",
                "avail_actions",
                "log_probs",
                "values",
            )
        }
        fields.update({key: batch[key][:, :max_ts] for key in ("reward", "terminated", "filled")})
        mask = layout.mask if layout is not None else transition_mask(batch)
        fields.update(mask=mask, returns=returns, advantages=advantages, factor=factor)
        mini_batch = {"max_seq_length": 1, "device": batch["device"]}

        recurrent = self.mac.agent.use_rnn
        indices = th.as_tensor(indices, dtype=th.long, device="cpu" if recurrent else mask.device)
        image_layout = (
            batch.get("image_layout") if isinstance(batch, dict) else batch.image_layout
        )
        indexed = self.mac.is_image and self.critic.is_image and self.mac.agent.cnn.microbatch > 0
        if image_layout is not None or indexed:
            mini_batch.update(self._select_image_rows(batch, indices, max_ts, indexed))
        else:
            # Independent vector states and observations must never be aliased.
            fields["obs"] = batch["obs"][:, :max_ts, agent_slice]
            fields["state"] = batch["state"][:, :max_ts]
            if self.args.obs_individual_obs:
                fields["team_obs"] = batch["obs"][:, :max_ts]

        if not recurrent:
            if layout is not None:
                # The feed-forward sampler has already excluded every invalid row.
                mini_batch["valid_rows"] = slice(None)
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
            (index // chunks_per_episode, (index % chunks_per_episode) * chunk_length)
            for index in indices.tolist()
        ]
        if layout is not None and layout.chunks is not None:
            # Mirror the time-major stacking below using only CPU metadata.
            # Both GRUs see these same resets, even for a short final chunk.
            selected = layout.chunks[indices].transpose(0, 1)
            mini_batch["boundaries"] = recurrent_boundaries(selected)
            mini_batch["valid_rows"] = layout.valid_rows(selected)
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
        if layout is None:
            # A standalone minibatch has no rollout metadata to reuse.
            selected = mini_batch["mask"].reshape(chunk_length, len(indices))
            mini_batch["boundaries"] = recurrent_boundaries(selected)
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
