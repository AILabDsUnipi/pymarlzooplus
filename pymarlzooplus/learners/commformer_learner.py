from __future__ import annotations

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
    """CommFormer PPO updates with separate optimization of communication-edge parameters.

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
        """

        super().__init__(mac, scheme, logger, args)

        self.edge_lr = float(args.edge_lr)
        self.edge_params = list(self.critic.edge_parameters())
        self.edge_optimizer = th.optim.Adam(self.edge_params, lr=self.edge_lr)

        # Hyperparameters
        self.use_bilevel = args.use_bilevel
        self.graph_minibatches: int = 0
        self.post_stable = args.freeze_communication_graph
        self.post_ratio = args.communication_graph_freeze_fraction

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
        according to the bilevel schedule.

        Args:
            sample (Dict[str, Any]): Prepared minibatch fields and batch metadata. Tensor values
                keep their agent and feature axes.
            train_stats (Dict[str, List[float]]): Per-update diagnostic lists accumulated for
                later averaging and logging.
            steps (int): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``0``.
            index (int): Zero-based minibatch count across calls after dense warmup.
                Defaults to ``0``.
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

        # The communication graph and actor/critic use separate parameter groups.
        # Bilevel training updates edges every fifth minibatch, subject to the
        # configured stabilization window; the other steps update actor/critic weights.
        update_edges = (
            self.use_bilevel
            and steps > self.critic.warmup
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

        The batch includes a final state for bootstrapping. t_env drives logging/schedules and
        episode_num drives episode-based target synchronization where used.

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
        for _ in range(self.epochs):
            for indices in self.minibatch_indices(len(prepared_data["obs"])):
                mini_batch = self.create_mini_batch(
                    prepared_data, indices, len(indices), 1, batch["device"]
                )
                train_stats = self.ppo_update(
                    mini_batch,
                    train_stats,
                    steps=t_env,
                    index=self.graph_minibatches,
                    total_step=self.args.t_max,
                )
                del mini_batch
                if t_env > self.critic.warmup:
                    self.graph_minibatches += 1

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
        th.save(
            {
                "optimizer": self.edge_optimizer.state_dict(),
                "minibatches": self.graph_minibatches,
            },
            str(Path(path) / "edge_opt.th"),
        )

    def load_models(self, path: str) -> None:
        """Restore the policy/value checkpoint and the separately optimized communication graph.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        super().load_models(path)
        graph = th.load(str(Path(path) / "edge_opt.th"), map_location=self.device)
        self.edge_optimizer.load_state_dict(graph["optimizer"])
        self.graph_minibatches = graph["minibatches"]
