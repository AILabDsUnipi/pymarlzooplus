from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch as th
import torch.nn as nn

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch, transition_mask
from pymarlzooplus.components.optimizers import OptimizerSettings, build_optimizer
from pymarlzooplus.learners.mat_learner import matLearner
from pymarlzooplus.utils.learning.checkpoint_utils import load_optimizer_state
from pymarlzooplus.utils.learning.learner_utils import log_minibatch_stats
from pymarlzooplus.utils.torch_utils import get_grad_norm, preserve_optimizer_bindings

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.utils.logger_utils import Logger


class commformerLearner(matLearner):
    """Alternate model and communication-edge optimization within each PPO rollout.

    With bilevel training and a trainable graph, all minibatches in every fifth
    epoch optimize the graph scores. Other epochs train the encoder, decoder and
    value head. The edge optimizer owns only the score matrix, whose gradients
    come from the decentralized attention mask. Edge clipping is opt-in.

    The training reference is charleshsc/CommFormer at c6cd65e, specifically
    commformer/algorithms/mat/mat_trainer.py and commformer/utils/shared_buffer.py.
    In "shared" mode we follow the release, which reuses the same buffer for
    both optimizers. The optional "separate" mode reserves disjoint episodes
    to approximate the training and validation rollouts in Section 3.3.1.
    Both modes keep per-agent GAE from stored values and a clipped value loss
    by default. Equations 4 and 5 describe a target critic and a joint advantage.
    Changing episode allocation leaves these objective choices unchanged.

    The learner owns completed_rollouts, the zero-based index for the next PPO
    batch. It survives checkpoint restoration. Each batch starts at PPO epoch
    one and selects the optimizer independently of previous epoch counts.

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

        self.completed_rollouts: int = 0
        # Upstream config.py gives edges their own 1e-4 rate. The SMAC script's
        # --lr 5e-4 goes to the model optimizer only. See TransformerPolicy.__init__
        # in algorithms/mat/algorithm/transformer_policy.py. Keep overrides independent
        # when constructing the optimizers and when restoring their moments.
        self.edge_lr = float(args.edge_lr)
        self.edge_params = list(self.critic.edge_parameters())
        self.edge_optimizer = build_optimizer(
            args.aux_optimizer,
            self.edge_params,
            OptimizerSettings(lr=self.edge_lr),
        )

        self.use_bilevel: bool = args.use_bilevel and self.critic.dec_agent
        self.bilevel_rollout_mode: str = args.bilevel_rollout_mode
        self.graph_training_fraction: float = args.graph_training_fraction
        self.clip_edge_gradients: bool = args.clip_edge_gradients
        if self.use_bilevel and self.epochs < self.EDGE_UPDATE_INTERVAL:
            warnings.warn(
                "CommFormer needs at least 5 ppo_epochs to update edge scores. "
                "Each rollout restarts the epoch count. Set use_bilevel=False "
                "to train with fixed scores.",
                UserWarning,
                stacklevel=2,
            )

    def _edge_epoch(self, index: int, steps: int, total_step: int) -> bool:
        """Use the same epoch rule for selecting data and stepping the optimizer.

        Args:
            index: Zero-based epoch in this PPO update.
            steps: Elapsed environment steps.
            total_step: Environment budget used by optional graph freezing.

        Returns:
            Whether every minibatch in this epoch trains the edge scores. Dense
            warmup preserves edge gradients. Freezing redirects all epochs to the
            model, so there is no reason to withhold episodes after that point.
        """
        return (
            self.use_bilevel
            and (index + 1) % self.EDGE_UPDATE_INTERVAL == 0
            and not self.critic.graph_frozen(steps, total_step)
        )

    def _split_episode_masks(self, batch: EpisodeBatch) -> Tuple[Tensor, Tensor]:
        """Assign whole training episodes to the two objectives once per PPO batch.

        Equations 9 and 10 update model weights on training rollouts and edge
        scores on different validation rollouts. We partition trajectories already
        collected by the behavior policy. This keeps the interaction budget fixed
        and leaves evaluation data untouched. Splitting shuffled transitions each
        epoch would leak episodes between objectives, including through GAE targets
        that depend on later rewards from the same episode.

        Args:
            batch: On-policy episodes including their final bootstrap observations.

        Returns:
            Model and graph masks of shape (episodes, time, 1) on the batch device.
            Their sum equals the valid-transition mask. An empty batch yields two
            empty masks without consuming RNG or advancing the warmup schedule.

        Raises:
            ValueError: Exactly one episode has decisions, so the two groups
                cannot be nonempty and disjoint.
        """
        mask = transition_mask(batch)
        usable = mask.squeeze(-1).bool().any(dim=1).nonzero(as_tuple=True)[0]
        count = len(usable)
        if count == 0:
            return mask, mask
        if count == 1:
            raise ValueError(
                "CommFormer bilevel_rollout_mode='separate' requires at least two "
                "episodes with valid transitions when training the graph."
            )

        # The paper specifies no split ratio. Round half up and reserve at least
        # one usable episode per group even for small batches or extreme fractions.
        n_graph = min(count - 1, max(1, int(count * self.graph_training_fraction + 0.5)))
        # Like PPO minibatch shuffling, draw on the seeded CPU stream. Only the
        # selected indices move to the device. Never copy a padded image batch.
        order = th.randperm(count, device="cpu")[:n_graph].to(mask.device, non_blocking=True)
        graph = th.zeros_like(mask[:, :1], dtype=th.bool)
        graph[usable[order]] = True
        return mask * ~graph, mask * graph

    def _prepare_separate_data(
        self,
        batch: EpisodeBatch,
        returns: Tensor,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Prepare two disjoint sets of PPO rows in the same behavior-value units.

        Args:
            batch: Complete rollout with stored actions, values and log probabilities.
            returns: Per-agent GAE targets in reward units computed independently
                along each trajectory before changing any normalization statistics.

        Returns:
            Model and edge minibatch sources. Each dictionary contains only valid
            rows of its assigned episodes and retains all agents in each row.

        Raises:
            ValueError: Only one episode has valid transitions for the split.
        """
        groups = []
        for mask in self._split_episode_masks(batch):
            # Using the full batch's advantage moments here would let held-out
            # rewards alter the policy gradient even with disjoint row indices.
            advantages = self.compute_advantages(batch, returns, mask=mask)
            groups.append(self.prepare_data(batch, returns, advantages, mask=mask))
        model, graph = groups
        # Both sets of advantages must use the original behavior scale. Only now
        # fit PopArt on model returns and map both clipping anchors to the new scale.
        self._rescale_popart(model, graph)
        return model, graph

    def ppo_update(
        self,
        sample: Dict[str, Any],
        train_stats: Optional[Dict[str, List[Tensor]]],
        steps: int = 0,
        index: int = 0,
        total_step: int = 0,
        collect_stats: bool = True,
    ) -> Dict[str, List[Tensor]]:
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
        according to the bilevel schedule. The release updates ValueNorm on every
        minibatch, including edge epochs. In separate mode the graph loss uses
        current model statistics without feeding held-out targets back into them.
        This keeps value gradients to the edges while isolating the running moments.

        Gradient clipping acts after backpropagation, independently of PPO ratio
        and value clipping. The released MATTrainer.ppo_update clips the L2 norm
        of model_parameters() on every minibatch. CommFormer.model_parameters()
        excludes the edge score matrix but includes the relation embeddings.
        On graph steps the model optimizer is idle, so this leaves the edge
        gradient unchanged. When both clipping flags are enabled, the graph
        optimizer receives its own gradient scaled by min(1, limit / ||g_edge||).
        A joint norm would let inactive model gradients shrink an edge update.

        Args:
            sample (Dict[str, Any]): Prepared minibatch fields and batch metadata. Tensor values
                keep their agent and feature axes.
            train_stats: Diagnostic lists for this rollout, or None on the first minibatch.
            steps: Elapsed environment steps for optional graph freezing.
            index: Zero-based PPO epoch within this rollout. All minibatches in
                the same epoch use the same optimizer. Defaults to zero.
            total_step: Environment-step budget for optional graph freezing.
            collect_stats: Whether this rollout is due for logging. Model and edge
                clipping still follow their own settings on every update.

        Returns:
            Detached diagnostics on the training device. Empty when logging is skipped.
        """

        # Flatten sampled transitions and agents to (M*N, 1), preserving the
        # same order for behavior values, returns, log probabilities, and advantages.
        value_preds_batch = sample["values"].view(-1, 1)
        return_batch = sample["returns"].view(-1, 1)
        old_action_log_probs_batch = sample["log_probs"].view(-1, 1)
        adv_targ = sample["advantages"].view(-1, 1)

        values, action_log_probs, dist_entropy = self.mac.evaluate_actions(
            sample,
            t=0,
            steps=steps,
            total_step=total_step,
            rollout_index=self.completed_rollouts,
        )

        imp_weights = th.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = imp_weights * adv_targ
        surr2 = th.clamp(imp_weights, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * adv_targ
        # The smaller surrogate clips optimistic likelihood-ratio changes.
        # Negating its mean converts policy maximization into a minimization loss.
        policy_loss = -th.sum(th.min(surr1, surr2), dim=-1, keepdim=True).mean()

        update_edges = self._edge_epoch(index, steps, total_step)
        value_loss = self.cal_value_loss(
            values,
            value_preds_batch,
            return_batch,
            update_normalizer=not update_edges or self.bilevel_rollout_mode == "shared",
        )

        loss = policy_loss - dist_entropy * self.entropy_coef + value_loss * self.value_loss_coef

        # Backpropagation reaches both groups. Clear both so an inactive group's
        # old gradients cannot affect later gradient clipping or optimization.
        self.optimizer.zero_grad()
        self.edge_optimizer.zero_grad()
        loss.backward()

        # Match the released trainer's model-only grad_norm even on edge steps.
        # clip_grad_norm_ returns the norm before it rescales the gradients.
        if self.use_max_grad_norm:
            model_norm = nn.utils.clip_grad_norm_(self.actor_critic_params, self.grad_norm_clip)
        elif collect_stats:
            model_norm = get_grad_norm(self.actor_critic_params)

        if update_edges:
            if self.use_max_grad_norm and self.clip_edge_gradients:
                edge_norm = nn.utils.clip_grad_norm_(self.edge_params, self.grad_norm_clip)
            elif collect_stats:
                edge_norm = get_grad_norm(self.edge_params)
            self.edge_optimizer.step()
        else:
            self.optimizer.step()

        if not collect_stats:
            return {}
        if not train_stats:
            train_stats = {
                "value_loss": [],
                "grad_norm": [],
                "model_grad_norm": [],
                "edge_grad_norm": [],
                "policy_loss": [],
                "entropy": [],
                "ratio": [],
            }

        train_stats["grad_norm"].append(model_norm.detach())
        if update_edges:
            train_stats["edge_grad_norm"].append(edge_norm.detach())
        else:
            train_stats["model_grad_norm"].append(model_norm.detach())
        train_stats["value_loss"].append(value_loss.detach())
        train_stats["policy_loss"].append(policy_loss.detach())
        train_stats["entropy"].append(dist_entropy.detach())
        train_stats["ratio"].append(imp_weights.detach().mean())

        return train_stats

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """Run PPO minibatch epochs with the configured alternating policy/value and
        communication-graph updates.

        The last observation supplies the bootstrap. Compute per-agent GAE once
        from the rollout values, as in the released buffer and PPO trainer.
        One nonempty batch counts as one rollout after all epochs succeed. The
        runner can collect several parallel episodes or accumulate collections
        for one update. Neither the episode count nor the number of environment
        steps identifies the PPO batch, especially when episodes end early.
        Draw the episode partition only when a separate edge epoch will run.
        Membership stays fixed through all epochs, including any reshuffling
        into minibatches. The next batch draws anew, including after a restore.
        Report pre-clipping norms for each optimizer over its own updates only.
        Omit the edge metric if the rollout contains no graph updates.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t_env: Total environment interactions for logging and optional graph freezing.
            episode_num: Training episodes completed before collection. Accepted for
                the common learner interface and independent of graph warmup.

        Returns:
            None. Empty batches leave both optimizers and the rollout count unchanged.

        Raises:
            ValueError: An active split has only one usable episode.
        """
        # ---------------- Assign episodes to PPO epochs ---------------- #
        edge_epochs = [
            self._edge_epoch(epoch, t_env, self.args.t_max) for epoch in range(self.epochs)
        ]
        returns = self.compute_returns(batch)
        if self.bilevel_rollout_mode == "separate" and any(edge_epochs):
            model_data, graph_data = self._prepare_separate_data(batch, returns)
        else:
            # Keep the released path intact, including its RNG sequence. With
            # no edge epoch the model also receives every available episode.
            advantages = self.compute_advantages(batch, returns)
            model_data = self.prepare_training_data(batch, returns, advantages)
            graph_data = model_data
        # -------------- End Assign episodes to PPO epochs -------------- #

        if len(model_data["obs"]) == 0:
            return

        # ---------------- Optimize the model and graph ---------------- #
        collect_stats = t_env - self.log_stats_t >= self.args.learner_log_interval
        train_stats = {}
        self.prep_training()

        for epoch, update_edges in enumerate(edge_epochs):
            prepared_data = graph_data if update_edges else model_data
            rows = prepared_data["obs"]
            for indices in self.minibatch_indices(len(rows), rows.device):
                mini_batch = self.create_mini_batch(
                    prepared_data,
                    indices,
                    len(indices),
                    1,
                    batch["device"],
                )
                train_stats = self.ppo_update(
                    mini_batch,
                    train_stats,
                    steps=t_env,
                    index=epoch,
                    total_step=self.args.t_max,
                    collect_stats=collect_stats,
                )
                del mini_batch

        # Advance once, outside both loops. Evaluation, action collection and
        # bootstrap queries never consume a warmup rollout.
        self.completed_rollouts += 1
        # -------------- End Optimize the model and graph -------------- #

        if collect_stats:
            # Average edge norms over graph updates only and skip empty groups.
            log_minibatch_stats(self.logger, t_env, train_stats)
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
        """Save the policy, value statistics, both optimizers and warmup progress.

        Args:
            path: Directory for the checkpoint at a rollout boundary.

        Returns:
            None. The count is independent of the configured warmup duration, so
            changing that duration on resume preserves the elapsed rollout count.
        """
        super().save_models(path)
        # Optimizer steps cannot reconstruct progress. Edge epochs can be skipped,
        # frozen, or split into any number of minibatches.
        graph = {
            "optimizer": self.edge_optimizer.state_dict(),
            "completed_rollouts": self.completed_rollouts,
        }
        th.save(graph, str(Path(path) / "edge_opt.th"))

    def load_models(self, path: str) -> None:
        """Restore the shared model and both optimizers at a rollout boundary.

        Args:
            path: Checkpoint directory containing the model metadata and state files.

        Returns:
            None. Both optimizers keep their configured rates. The next batch
            starts at PPO epoch one with the restored warmup index.

        Raises:
            FileNotFoundError: Required metadata or a state file is missing.
            ValueError: Checkpoint settings, optimizer parameters or the warmup
                counter are incompatible with this run.
            RuntimeError: Model keys or tensor shapes do not match this learner.
        """
        super().load_models(path)
        graph = th.load(str(Path(path) / "edge_opt.th"), map_location=self.device)
        if "completed_rollouts" not in graph:
            # Earlier checkpoints only stored optimizer moments. Exact graph queries
            # need no schedule. For training, require an explicit choice to skip
            # warmup instead of silently restarting it on an already trained policy.
            evaluating = self.args.evaluate or self.args.save_replay or self.args.save_video
            if self.critic.warmup_rollouts and not evaluating:
                raise ValueError(
                    "edge_opt.th lacks completed_rollouts. To continue without dense warmup, "
                    "set communication_graph_warmup_rollouts=0."
                )
            completed = 0
        else:
            completed = graph["completed_rollouts"]
            if type(completed) is not int or completed < 0:
                raise ValueError("Expected nonnegative integer completed_rollouts in edge_opt.th")
        load_optimizer_state(self.edge_optimizer, graph["optimizer"], "edge_opt.th")
        self.completed_rollouts = completed
