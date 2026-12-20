from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Union

import torch as th
import torch.nn as nn

from pymarlzooplus.components.buffers.regular_buffer import (
    EpisodeBatch,
    transition_mask,
)
from pymarlzooplus.learners.mat_learner import matLearner
from pymarlzooplus.utils.torch_utils import get_grad_norm, preserve_optimizer_bindings

if TYPE_CHECKING:
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class commformerLearner(matLearner):
    """Alternate model and communication-edge optimization within each PPO rollout.

    All minibatches in every fifth epoch optimize the sparse graph. Other epochs
    train the encoder, decoder and value head. The edge optimizer owns only the
    score matrix, whose gradients come from the decentralized attention mask.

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
    EDGE_UPDATE_INTERVAL = 5

    def __init__(
        self,
        mac: Union[basicController, nonSharedController, maddpgController],
        scheme: Dict[str, Dict[str, Any]],
        logger: Logger,
        args: SimpleNamespace,
    ) -> None:
        """Connect the controller, batch scheme, logger, and algorithm-specific training state.

        The attached graph encoder is shared by the value head and decoder. Full
        attention has no differentiable dependence on the edge scores, so every
        epoch trains the model in that case.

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
        """

        super().__init__(mac, scheme, logger, args)

        self.edge_lr = float(args.edge_lr)
        self.edge_params = list(self.critic.edge_parameters())
        self.edge_optimizer = th.optim.Adam(self.edge_params, lr=self.edge_lr)

        self.use_bilevel: bool = args.use_bilevel and self.critic.dec_agent
        if self.use_bilevel and self.epochs < self.EDGE_UPDATE_INTERVAL:
            warnings.warn(
                "CommFormer needs at least 5 ppo_epochs to update edge scores. "
                "Each rollout restarts the epoch count. Set use_bilevel=False "
                "to train with fixed scores.",
                UserWarning,
                stacklevel=2,
            )

    def ppo_update(
        self,
        sample: Dict[str, Any],
        train_stats: Dict[str, List[float]],
        steps: int = 0,
        index: int = 0,
        total_step: int = 0,
    ) -> Dict[str, List[float]]:
        r"""Apply one clipped PPO update and record its minibatch statistics.

        For a stored action :math:`a` and policy inputs :math:`x`, the denominator
        is fixed at collection time under the rollout graph :math:`G_{\rm old}`.
        The agent chooses :math:`G_{\rm PPO}` when recomputing the numerator.

        .. math::

            \rho = \frac{\pi_\theta(a \mid x, G_{\rm PPO})}
                        {\pi_{\rm old}(a \mid x, G_{\rm old})}

        With ``ppo_graph_mode="original"``, the numerator uses the critic's training
        graph. If the stored probability is 0.6 and the training graph gives 0.3,
        PPO sees a ratio of 0.5 even with unchanged weights. In ``rollout_consistent``
        mode the actor repeats the rollout rule, so clipping initially sees a ratio
        of one up to rounding. Both modes use the same fixed advantages and clip
        the surrogate objective with the configured epsilon.

        .. math::

            L_\pi = -\mathbb{E}\left[\min\left(\rho A,
            \operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A\right)\right]

        Stored behavior values anchor optional value clipping. The combined policy,
        entropy and value losses update either the learned edges or the model weights
        according to the bilevel schedule. We follow the released trainer, which
        reuses one rollout for both groups. Section 3.3.1 describes separate
        training and validation rollouts for the two optimization levels.

        Args:
            sample (Dict[str, Any]): Prepared minibatch fields and batch metadata. Tensor values
                keep their agent and feature axes.
            train_stats (Dict[str, List[float]]): Per-update diagnostic lists accumulated for
                later averaging and logging.
            steps (int): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``0``.
            index: Zero-based PPO epoch within this rollout. All minibatches in
                the same epoch use the same optimizer. Defaults to zero.
            total_step (int): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``0``.

        Returns:
            Dict[str, List[float]]: Diagnostic lists updated with the current optimization step
                and returned for subsequent averaging.
        """
        if train_stats is None:
            train_stats = {
                "value_loss": [],
                "grad_norm": [],
                "policy_loss": [],
                "entropy": [],
                "ratio": [],
            }

        # Flatten sampled transitions and agents to (M*N, 1), preserving the
        # same order for behavior values, returns, log probabilities, and advantages.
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
        # The smaller surrogate clips optimistic likelihood-ratio changes.
        # Negating its mean converts policy maximization into a minimization loss.
        policy_loss = -th.sum(th.min(surr1, surr2), dim=-1, keepdim=True).mean()

        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch)

        loss = policy_loss - dist_entropy * self.entropy_coef + value_loss * self.value_loss_coef

        # As in the authors' MATTrainer, warmup changes which graph enters
        # attention, but the dense scores can still learn through the mask.
        # Frozen graphs and unmasked attention keep training the model.
        update_edges = (
            self.use_bilevel
            and (index + 1) % self.EDGE_UPDATE_INTERVAL == 0
            and not self.critic.graph_frozen(steps, total_step)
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
            grad_norm = get_grad_norm(active_params)

        optimizer = self.edge_optimizer if update_edges else self.optimizer
        optimizer.step()

        train_stats["value_loss"].append(value_loss.item())
        train_stats["grad_norm"].append(grad_norm.item())
        train_stats["policy_loss"].append(policy_loss.item())
        train_stats["entropy"].append(dist_entropy.item())
        train_stats["ratio"].append(imp_weights.mean().item())

        return train_stats

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Run PPO minibatch epochs with the configured alternating policy/value and
        communication-graph updates.

        The last observation supplies the bootstrap. Compute per-agent GAE once
        from the rollout values, as in the released buffer and PPO trainer.
        Schedule edge steps by epoch within this call, regardless of batch splits.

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
        if not transition_mask(batch).any():
            return
        returns = self.compute_returns(batch)
        advantages = self.compute_advantages(batch, returns)

        train_stats = None
        self.prep_training()

        prepared_data = self.prepare_training_data(batch, returns, advantages)
        for epoch in range(self.epochs):
            for indices in self.minibatch_indices(len(prepared_data["obs"])):
                mini_batch = self.create_mini_batch(
                    prepared_data, indices, len(indices), 1, batch["device"]
                )
                train_stats = self.ppo_update(
                    mini_batch,
                    train_stats,
                    steps=t_env,
                    index=epoch,
                    total_step=self.args.t_max,
                )
                del mini_batch

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            ts_logged = len(train_stats["value_loss"])
            for key in train_stats.keys():
                self.logger.log_stat(key, sum(train_stats[key]) / ts_logged, t_env)
            self.log_stats_t = t_env

        self.prep_rollout()

    def cuda(self) -> None:
        """Move the shared MAT model and preserve its separate graph optimizer.

        Returns:
            None: The graph and policy optimizers both refer to the moved parameters.
        """
        with preserve_optimizer_bindings(
            [self.critic], [self.edge_optimizer], [self.edge_params]
        ):
            super().cuda()

    def save_models(self, path: str) -> None:
        """Save the shared policy/value checkpoint and communication-edge optimizer moments.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        super().save_models(path)
        # Each new rollout starts at epoch zero. Only the Adam moments persist.
        th.save({"optimizer": self.edge_optimizer.state_dict()}, str(Path(path) / "edge_opt.th"))

    def _load_actor_critic(self, path: str) -> None:
        """Migrate the former decoder input and its Adam slots together.

        Args:
            path: Checkpoint directory containing agent.th and opt.th. Both old
                and current layouts store a single ordered model parameter group.

        Returns:
            None. Restore the retained weights and moments, including the graph
            encoder's CNN. Old policies can produce different actions because
            the decoder no longer adds a second local observation embedding.

        Raises:
            RuntimeError: Legacy slots cannot be aligned or model keys are incompatible.
        """
        weights = th.load(str(Path(path) / "agent.th"), map_location="cpu")
        optimizer = th.load(str(Path(path) / "opt.th"), map_location=self.device)
        if "decoder.obs_encoder.0.weight" in weights:
            # Adam identifies parameters by position. The saved module traversal
            # also includes attention buffers and the separately optimized edges.
            # Reconstruct the old parameter order, excluding those other tensors.
            obsolete = {
                name for name in weights if name.startswith(("cnn.", "decoder.obs_encoder."))
            }
            names = [
                name for name, _ in self.mac.agent.named_parameters() if name != "critic.edges"
            ]
            parameters = set(names) | obsolete
            old_names = [name for name in weights if name in parameters]
            groups = optimizer["param_groups"]
            if (
                len(groups) != 1
                or len(groups[0]["params"]) != len(old_names)
                or [name for name in old_names if name not in obsolete] != names
            ):
                raise RuntimeError("Cannot align legacy CommFormer weights with Adam slots")
            slots = dict(zip(old_names, groups[0]["params"]))
            groups[0]["params"] = [slots[name] for name in names]
            for name in obsolete:
                del weights[name]
                optimizer["state"].pop(slots[name], None)
            warnings.warn(
                "Restored a legacy CommFormer checkpoint without the removed decoder "
                "observation branch. Action probabilities may change.",
                UserWarning,
                stacklevel=2,
            )
        self.mac.agent.load_state_dict(weights)
        self.optimizer.load_state_dict(optimizer)

    def load_models(self, path: str) -> None:
        """Restore model and edge optimizer state at a rollout boundary.

        Ignore the retired minibatch count in older checkpoints. The schedule now
        restarts with each new rollout, regardless of the previous batch split.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        super().load_models(path)
        graph = th.load(str(Path(path) / "edge_opt.th"), map_location=self.device)
        self.edge_optimizer.load_state_dict(graph["optimizer"])
