from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch as th

from pymarlzooplus.utils.runtime.config_utils import validate_target_update
from pymarlzooplus.utils.torch_utils import huber_loss

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module, Parameter
    from torch.optim import Optimizer

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.components.data_processing.normalization import RunningMeanStd
    from pymarlzooplus.utils.logger_utils import Logger


def reduce_minibatch_stats(
    stats: Dict[str, List[Tensor]],
    weights: Optional[Dict[str, List[Tensor]]] = None,
) -> Dict[str, float]:
    """Reduce detached PPO diagnostics before copying them to the host.

    Args:
        stats: Scalar tensors per minibatch. Each metric stays on its own device,
            including gradient norms from a GPU encoder feeding a CPU learner.
        weights: Optional positive counts aligned with a metric's minibatches.
            Unweighted metrics give each update equal weight. Each optimizer can
            contribute a different number of updates.

    Returns:
        One Python float per populated metric in input order. Transfers one
        vector per device so callers can combine agents without further GPU reads.
    """
    # Match the precision of the previous Python float averages. In particular,
    # reducing float32 losses in float32 can lose small differences between updates.
    by_device: Dict[th.device, Dict[str, Tensor]] = {}
    for key, values in stats.items():
        if not values:
            continue
        samples = th.stack(values).double()
        if weights is not None and key in weights:
            counts = th.stack(weights[key]).double()
            mean = (samples * counts).sum() / counts.sum()
        else:
            mean = samples.mean()
        by_device.setdefault(mean.device, {})[key] = mean

    results: Dict[str, float] = {}
    for group in by_device.values():
        results.update(zip(group, th.stack(list(group.values())).tolist()))
    return {key: results[key] for key in stats if key in results}


def log_minibatch_stats(
    logger: Logger,
    t_env: int,
    stats: Dict[str, List[Tensor]],
    weights: Optional[Dict[str, List[Tensor]]] = None,
) -> None:
    """Log the reduced PPO minibatch diagnostics for a single learner.

    Args:
        logger: Receives one Python float per populated metric in input order.
        t_env: Environment step associated with this rollout.
        stats: Detached scalar tensors collected across minibatches and epochs.
        weights: Optional counts aligned with each weighted metric's samples.

    Returns:
        None. Empty metrics are omitted.
    """
    for key, value in reduce_minibatch_stats(stats, weights).items():
        logger.log_stat(key, value, t_env)


class TargetUpdateSchedule:
    """Schedule a learner's existing hard copies or soft target interpolation.

    Args:
        args: Configured algorithm settings shared with the learner.

    Attributes:
        interval_or_tau: Hard copy interval or soft interpolation weight.
        by_episode: Whether hard copies use the runner's episode count.
        by_critic: Whether COMA triggers hard copies from critic optimizer steps.
        counter_name: Checkpoint key identifying the unit of the last hard copy.
        last_update: Reading of the selected clock at the last hard copy.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Select a clock before constructing a learner's networks.

        Args:
            args: Configured target update unit and interval or weight.

        Returns:
            None. A fresh target starts synchronized at zero.

        Raises:
            AssertionError: The unit or interval is invalid.
        """
        validate_target_update(args)
        self.interval_or_tau: Union[int, float] = args.target_update_interval_or_tau
        self.by_episode: bool = self.interval_or_tau > 1 and args.target_update_unit == "episodes"
        self.by_critic: bool = (
            self.interval_or_tau > 1 and args.target_update_unit == "critic_updates"
        )
        # Store the unit in the key so a resume cannot reinterpret one clock
        # as another. Soft updates keep the step key and ignore the marker.
        self.counter_name: str = "last_target_update_step"
        if self.by_episode:
            self.counter_name = "last_target_update_episode"
        elif self.by_critic:
            self.counter_name = "last_target_update_critic_step"
        self.last_update: int = 0

    def after_update(
        self,
        episode_num: int,
        learner_updates: int,
        hard_update: Callable[[], None],
        soft_update: Callable[[float], None],
    ) -> None:
        """Refresh targets after a successful batch update, using only training progress.

        PyMARL and UPDeT pass the number of episodes completed *before* the
        current collection. This includes replay warm-up. Multiple draws from
        one collection share the same count. When a parallel rollout crosses
        the threshold, start the next interval at the actual copy, as in PyMARL.

        EPyMARL instead counts one update per trained batch. An actor and its
        critic stepping on the same batch count once. No update occurs while
        replay is filling, and evaluation advances neither clock. COMA can
        also schedule hard copies during a sweep via after_critic_update.

        Args:
            episode_num: Runner's episode count at the start of collection.
            learner_updates: Completed learner updates, including this one.
            hard_update: Copy all relevant online parameters to the targets.
            soft_update: Interpolate targets with the configured weight.

        Returns:
            None. Updates targets at most once and records a hard copy only
            after it succeeds. Soft updates run on every trained batch.
        """
        if self.interval_or_tau <= 1:
            soft_update(self.interval_or_tau)
        elif not self.by_critic:
            self._copy_if_due(episode_num if self.by_episode else learner_updates, hard_update)

    def after_critic_update(self, critic_updates: int, hard_update: Callable[[], None]) -> None:
        """Check COMA's critic clock at the boundary selected by the learner.

        Args:
            critic_updates: Total completed critic optimizer steps, including this one.
            hard_update: Copy the live critic into its target.

        Returns:
            None. Other clocks and soft updates are handled once per trained batch.
        """
        if self.by_critic:
            self._copy_if_due(critic_updates, hard_update)

    def _copy_if_due(self, current: int, hard_update: Callable[[], None]) -> None:
        """Start the next interval at the actual copy, even after a jump in the count.

        Args:
            current: Training progress in the configured unit.
            hard_update: Copy live weights to their corresponding targets.

        Returns:
            None. Only successful copies advance the saved marker.
        """
        if current - self.last_update >= self.interval_or_tau:
            hard_update()
            self.last_update = current


def train_value_critic(
    critic: Module,
    target_critic: Module,
    batch: EpisodeBatch,
    rewards: Tensor,
    mask: Tensor,
    *,
    optimizer: Optimizer,
    parameters: Iterable[Parameter],
    grad_norm_clip: float,
    build_returns: Callable[[Tensor, Tensor, Tensor], Tensor],
    return_statistics: Optional[RunningMeanStd] = None,
) -> Tuple[Tensor, Dict[str, List[float]]]:
    """Perform one masked value-critic optimizer step for A2C/PPO learners.

    Args:
        critic (Module): Online critic returning ``[batch, time, agents, 1]``.
        target_critic (Module): Target critic with the same contract; evaluated
            without gradients, including the final bootstrap observation.
        batch (EpisodeBatch): Replay/rollout data on the critics' device.
        rewards (Tensor): Transition rewards broadcastable to ``[batch, time - 1,
            agents]``. Algorithm-specific reward normalization happens upstream.
        mask (Tensor): Valid-transition weights with the same target layout and
            positive sum. Each team's agents share a validity indicator. Final
            observation-only slots and padding are excluded from losses and moments.
        optimizer (Optimizer): Optimizer owning the online critic parameters.
        parameters (Iterable[Parameter]): Parameters whose gradients are clipped.
        grad_norm_clip (float): Maximum total gradient norm before the update.
        build_returns (Callable): Algorithm-owned estimator called with rewards,
            mask, and denormalized target values, returning per-transition targets.
        return_statistics (Optional[RunningMeanStd]): Running return moments. When
            provided, updates them in place and trains against normalized targets.

    Returns:
        Tuple[Tensor, Dict[str, List[float]]]: Masked TD errors and single-element
        statistic lists expected by the existing learner logging/epoch aggregation.
        TD errors retain the online computation graph; callers detach as needed.
        Performs an optimizer step but does not update target-network weights.
    """
    with th.no_grad():
        target_vals = target_critic(batch).squeeze(3)
    if return_statistics is not None:
        # Estimate returns in reward units first; only the critic's supervised
        # targets are normalized using the newly updated running moments.
        target_vals = target_vals * th.sqrt(return_statistics.var) + return_statistics.mean
    target_returns = build_returns(rewards, mask, target_vals)
    if return_statistics is not None:
        return_statistics.update(target_returns[mask[:, :, 0].bool()])
        target_returns = (target_returns - return_statistics.mean) / th.sqrt(return_statistics.var)
    return optimize_value_critic(
        critic(batch)[:, :-1].squeeze(3),
        target_returns,
        mask,
        optimizer=optimizer,
        parameters=parameters,
        grad_norm_clip=grad_norm_clip,
    )


def optimize_value_critic(
    values: Tensor,
    target_returns: Tensor,
    mask: Tensor,
    *,
    optimizer: Optimizer,
    parameters: Iterable[Parameter],
    grad_norm_clip: float,
    value_clip: Optional[Tuple[Tensor, float]] = None,
    huber_delta: Optional[float] = None,
) -> Tuple[Tensor, Dict[str, List[float]]]:
    """Fit fresh predictions to prepared returns for one value update.

    Defaults preserve ordinary masked MSE for the other actor-critic learners.
    With PPO clipping, compare the two losses per agent and timestep before
    averaging. This prevents one agent's improvement from cancelling another
    agent's regression in the choice of which branch supplies the gradient.

    Args:
        values: Live predictions shaped (batch, transitions, agents).
        target_returns: Matching targets in the critic's output units.
        mask: Binary validity mask excluding padding and the final observation.
            All tensors share a device and at least one transition must be valid.
        optimizer: Optimizer for the live critic.
        parameters: Live critic parameters to clip.
        grad_norm_clip: Maximum total gradient norm.
        value_clip: Optional pair of pre-update predictions with the same shape
            as values and an absolute clipping radius in critic output units.
        huber_delta: Positive Huber threshold, or None for full squared error.

    Returns:
        Masked, unclipped TD errors and diagnostics for the completed critic step.
        Only live predictions receive gradients. The logged loss includes clipping.

    Raises:
        ValueError: A supplied Huber threshold is nonpositive.
    """
    # Zero invalid rows before the nonlinear losses so NaN padding cannot enter
    # their backward passes or diagnostics. Keep the actual residual for logging.
    invalid = mask == 0
    values = values.masked_fill(invalid, 0.0)
    target_returns = target_returns.detach().masked_fill(invalid, 0.0)
    masked_td_error = target_returns - values
    losses = (
        masked_td_error.square()
        if huber_delta is None
        else huber_loss(masked_td_error, huber_delta)
    )
    if value_clip is not None:
        old_values, epsilon = value_clip
        reference = old_values.detach().masked_fill(invalid, 0.0)
        clipped = reference + (values - reference).clamp(-epsilon, epsilon)
        clipped_error = target_returns - clipped
        clipped_losses = (
            clipped_error.square()
            if huber_delta is None
            else huber_loss(clipped_error, huber_delta)
        )
        # MAPPO Appendix A and IPPO's rl_games implementation both take max.
        # The min printed in IPPO Eq. 6 would remove the corrective gradient
        # when moving too far away from the target makes the original loss larger.
        losses = th.maximum(losses, clipped_losses)
    count = mask.sum()
    loss = losses.sum() / count
    optimizer.zero_grad()
    loss.backward()
    grad_norm = th.nn.utils.clip_grad_norm_(parameters, grad_norm_clip)
    optimizer.step()
    mask_elems = count.item()
    statistics = {
        "critic_loss": [loss.item()],
        "critic_grad_norm": [grad_norm.item()],
        "td_error_abs": [masked_td_error.abs().sum().item() / mask_elems],
        "target_mean": [target_returns.sum().item() / mask_elems],
        "q_taken_mean": [values.sum().item() / mask_elems],
    }
    return masked_td_error, statistics
