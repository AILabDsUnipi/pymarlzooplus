from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Union

import torch as th

from pymarlzooplus.components.action_selection.selectors import masked_action_scores
from pymarlzooplus.components.buffers.per_buffer import (
    episode_priorities,
    weight_episodes,
)
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.components.optimizers import learner_optimizer
from pymarlzooplus.modules.mixers.qtran_mixer import qtranMixer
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
    validate_double_q,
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


class qtranLearner:
    """QTRAN joint-value learning with optimality and non-optimality constraints.

    Args:
        mac (Union[basicController, nonSharedController, maddpgController]): Controller
            providing the policy network and recurrent-state/action-selection interface.
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode. Accepted for interface compatibility; this implementation does not read
            it directly.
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
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        Construct the required value networks, target copies, optimizers, and counters from the
        merged arguments. The runner and learner share the live controller.

        Args:
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode. Accepted for interface compatibility; this implementation does not read
                it directly.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The target copy interval or Double Q setting is invalid.
        """
        validate_target_interval_episodes(args.target_update_interval_episodes)
        validate_double_q(args)
        self.args = args
        self.mac = mac
        self.logger = logger

        self.params = list(mac.parameters())

        self.last_target_update_episode = 0

        self.mixer = None
        if args.mixer == "qtran_base":
            self.mixer = qtranMixer(args)
        elif args.mixer == "qtran_alt":
            raise Exception("Not implemented here!")

        self.params += list(self.mixer.parameters())
        self.target_mixer = copy.deepcopy(self.mixer)

        self.optimiser = learner_optimizer(args, self.params)

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1

    def train(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        per_weights: Optional[Union[Tensor, ndarray, Sequence[float]]] = None,
    ) -> ndarray:
        """Optimize TD regression together with QTRAN optimality and non-optimality constraints.

        Transition losses require filled current and next observations, excluding the final
        observation-only slot. True-terminal rewards remain valid; truncations retain their
        final bootstrap value. t_env drives logging/schedules and episode_num drives
        episode-based target synchronization where used.

        Optional per_weights correct the sampled episode losses. With prioritized replay
        enabled, return one detached TD-error priority per episode; priorities exclude padding
        and are independent of importance weights.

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
            ndarray: One detached, unweighted replay priority per sampled episode, in batch
                order. The runner uses these values to update PER sampling mass.
        """
        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        # A filled successor distinguishes real transitions from the final observation.
        # Ending flags remain separate from validity for target construction.
        mask = transition_mask(batch)
        avail_actions = batch["avail_actions"]

        # Calculate estimated Q-Values
        mac_out = []
        mac_hidden_states = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
            # Shared RNNs return (B*N, H), independent ones (B, N, H).
            # Restore the agent axis *before* inserting time. Reinterpreting
            # (B, T, N, H) as (B, N, T, H) mixes agents with other timesteps
            # even though the resulting mixer input has the expected shape.
            mac_hidden_states.append(
                self.mac.hidden_states.reshape(batch.batch_size, self.args.n_agents, -1)
            )
        mac_out = th.stack(mac_out, dim=1)  # Concat over time
        mac_hidden_states = th.stack(mac_hidden_states, dim=1)

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(
            3
        )  # Remove the last dim

        # Calculate the Q-Values necessary for the target
        with th.no_grad():
            target_mac_out = []
            target_mac_hidden_states = []
            self.target_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)
                target_mac_hidden_states.append(
                    self.target_mac.hidden_states.reshape(batch.batch_size, self.args.n_agents, -1)
                )

            # Keep t=0 until the successor slice for the target mixer below.
            target_mac_out = th.stack(target_mac_out, dim=1)
            target_mac_hidden_states = th.stack(target_mac_hidden_states, dim=1)

        # Mask out unavailable actions
        target_mac_out = masked_action_scores(target_mac_out, avail_actions)
        mac_out_maxs = masked_action_scores(mac_out, avail_actions)

        # Best joint action computed by target agents
        target_max_actions = target_mac_out.max(dim=3, keepdim=True)[1]
        # Best joint-action computed by regular agents
        max_actions_qvals, max_actions_current = mac_out_maxs[:, :].max(dim=3, keepdim=True)

        if self.args.mixer == "qtran_base":
            # -- TD Loss --
            # Joint-action Q-Value estimates
            joint_qs, vs = self.mixer(batch[:, :-1], mac_hidden_states[:, :-1])

            # Need to argmax across the target agents' actions to compute target joint-action Q-Values
            if self.args.double_q:
                max_actions_current_ = th.zeros(
                    size=(
                        batch.batch_size,
                        batch.max_seq_length,
                        self.args.n_agents,
                        self.args.n_actions,
                    ),
                    device=batch.device,
                )
                max_actions_current_onehot = max_actions_current_.scatter(
                    3, max_actions_current[:, :], 1
                )
                max_actions_onehot = max_actions_current_onehot
            else:
                max_actions = th.zeros(
                    size=(
                        batch.batch_size,
                        batch.max_seq_length,
                        self.args.n_agents,
                        self.args.n_actions,
                    ),
                    device=batch.device,
                )
                max_actions_onehot = max_actions.scatter(3, target_max_actions[:, :], 1)
            with th.no_grad():
                target_joint_qs, target_vs = self.target_mixer(
                    batch[:, 1:],
                    hidden_states=target_mac_hidden_states[:, 1:],
                    actions=max_actions_onehot[:, 1:],
                )

            # Td loss targets
            td_targets = one_step_returns(
                rewards.reshape(-1, 1),
                mask.reshape(-1, 1),
                target_joint_qs,
                self.args.gamma,
                terminated=terminated.reshape(-1, 1),
            )
            # Bootstrap targets supervise the live network without receiving gradients
            # from this regression loss. Target synchronization happens separately.
            td_error = joint_qs - td_targets.detach()
            masked_td_error = td_error * mask.reshape(-1, 1)
            td_loss = (
                weight_episodes(
                    (masked_td_error**2).reshape(batch.batch_size, -1, 1), per_weights
                ).sum()
                / mask.sum()
            )
            # -- TD Loss --

            # -- Opt Loss --
            # Argmax across the current agents' actions
            if not self.args.double_q:  # Already computed if we're doing double Q-Learning
                max_actions_current_ = th.zeros(
                    size=(
                        batch.batch_size,
                        batch.max_seq_length,
                        self.args.n_agents,
                        self.args.n_actions,
                    ),
                    device=batch.device,
                )
                max_actions_current_onehot = max_actions_current_.scatter(
                    3, max_actions_current[:, :], 1
                )
            max_joint_qs, _ = self.mixer(
                batch[:, :-1], mac_hidden_states[:, :-1], actions=max_actions_current_onehot[:, :-1]
            )  # Don't use the target network and target agent max actions as per author's email

            # max_actions_qvals = th.gather(mac_out[:, :-1], dim=3, index=max_actions_current[:,:-1])
            # At the decentralized greedy joint action, enforce sum_i Q_i - Q_joint
            # + V = 0. Each term is (B*T, 1); detaching Q_joint confines this
            # constraint to the individual utilities and the state-value correction.
            opt_error = (
                max_actions_qvals[:, :-1].sum(dim=2).reshape(-1, 1) - max_joint_qs.detach() + vs
            )
            masked_opt_error = opt_error * mask.reshape(-1, 1)
            opt_loss = (
                weight_episodes(
                    (masked_opt_error**2).reshape(batch.batch_size, -1, 1), per_weights
                ).sum()
                / mask.sum()
            )
            # -- Opt Loss --

            # -- Nopt Loss --
            # target_joint_qs, _ = self.target_mixer(batch[:, :-1])
            nopt_values = (
                chosen_action_qvals.sum(dim=2).reshape(-1, 1) - joint_qs.detach() + vs
            )  # Don't use target networks here either
            # Other joint actions require sum_i Q_i - Q_joint + V >= 0. Clamping
            # above zero penalizes only violations of this inequality.
            nopt_error = nopt_values.clamp(max=0)
            masked_nopt_error = nopt_error * mask.reshape(-1, 1)
            nopt_loss = (
                weight_episodes(
                    (masked_nopt_error**2).reshape(batch.batch_size, -1, 1), per_weights
                ).sum()
                / mask.sum()
            )
            # -- Nopt loss --

        elif self.args.mixer == "qtran_alt":
            raise Exception("Not supported yet.")

        loss = td_loss + self.args.opt_loss * opt_loss + self.args.nopt_min_loss * nopt_loss

        # Optimise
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
            self.logger.log_stat("td_loss", td_loss.item(), t_env)
            self.logger.log_stat("opt_loss", opt_loss.item(), t_env)
            self.logger.log_stat("nopt_loss", nopt_loss.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm.item(), t_env)
            if self.args.mixer == "qtran_base":
                mask_elems = mask.sum().item()
                self.logger.log_stat(
                    "td_error_abs", (masked_td_error.abs().sum().item() / mask_elems), t_env
                )
            valid = mask.reshape(-1).bool()
            for name, value in (
                ("td_targets", td_targets),
                ("td_chosen_qs", joint_qs),
                ("v_mean", vs),
            ):
                self.logger.log_stat(name, value.detach().reshape(-1)[valid].mean().item(), t_env)
                self.logger.log_stat(
                    "agent_indiv_qs",
                    ((chosen_action_qvals * mask).sum().item() / (mask_elems * self.args.n_agents)),
                    t_env,
                )
            self.log_stats_t = t_env

        if self.args.prioritized_buffer:
            # Priorities describe prediction error, so do not feed importance-weighted
            # losses back into the replay sampling distribution.
            return episode_priorities(td_error.reshape(batch.batch_size, -1, 1), mask)

    def _update_targets(self) -> None:
        """Refresh the target networks from their live counterparts and log the synchronization.

        Returns:
            None: No value is returned.
        """
        hard_update((self.target_mac, self.mac))
        if self.mixer is not None:
            hard_update((self.target_mixer, self.mixer))

    def cuda(self) -> None:
        """Move this learner's networks and associated training components to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings(
            [self.mac.agent, self.mixer],
            [self.optimiser],
            [self.params],
        ):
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
        load_states(path, {"opt.th": self.optimiser})
        counters = load_delayed_state(
            path,
            counter_names=("last_target_update_episode",),
            agent=self.target_mac.agent,
            mixer=self.target_mixer if self.mixer is not None else None,
        )
        self.last_target_update_episode = counters["last_target_update_episode"]
