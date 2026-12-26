from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch as th

from pymarlzooplus.utils.runtime.config_utils import validate_target_update
from pymarlzooplus.utils.torch_utils import clip_grad_norm, huber_loss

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
    """Reduce detached policy and value diagnostics before copying them to the host.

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
        # A2C and PPO report one sample per metric. Avoid launching a stack
        # and a mean for each scalar before the final per-device transfer.
        if len(values) == 1 and (weights is None or key not in weights):
            sample = values[0].reshape(()).double()
            by_device.setdefault(sample.device, {})[key] = sample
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
    """Log reduced policy and value diagnostics for a single learner.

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


@th.no_grad()
def log_actor_critic_stats(
    logger: Logger,
    t_env: int,
    critic_stats: Dict[str, List[Tensor]],
    *,
    advantages: Tensor,
    mask: Tensor,
    actor_count: Tensor,
    pi: Tensor,
    pg_loss: Tensor,
    grad_norm: Tensor,
) -> None:
    """Report one A2C update or the last PPO epoch in a single transfer per device.

    Args:
        logger: Receives the five critic metrics followed by four actor metrics.
        t_env: Environment step associated with the trained batch.
        critic_stats: Detached diagnostics reduced with the critic's validity mask.
        advantages: Policy weights shaped (batch, transitions, agents).
        mask: Matching actor mask. EOI can exclude actions that trained the critic.
        actor_count: Actor loss denominator, clamped to one for fully overridden EOI.
        pi: Action probabilities with a final action axis after the three mask axes.
        pg_loss: Scalar policy loss before the optimizer step.
        grad_norm: Scalar actor gradient norm before clipping.

    Returns:
        None. Reductions retain the training dtype and only scalar divisions use
        double precision to match the previous division of Python floats.
    """
    stats = {
        **critic_stats,
        "advantage_mean": [(advantages * mask).sum().double() / actor_count],
        "pg_loss": [pg_loss.detach()],
        "agent_grad_norm": [grad_norm.detach()],
        "pi_max": [(pi.max(dim=-1)[0] * mask).sum().double() / actor_count],
    }
    log_minibatch_stats(logger, t_env, stats)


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
    use_grad_norm_clip: bool = True,
    return_statistics: Optional[RunningMeanStd] = None,
    collect_stats: bool = True,
) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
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
        parameters (Iterable[Parameter]): Parameters owned by the online critic.
        grad_norm_clip (float): Maximum total gradient norm before the update.
        build_returns (Callable): Algorithm-owned estimator called with rewards,
            mask, and denormalized target values, returning per-transition targets.
        use_grad_norm_clip: Clip the critic independently of the actor when enabled.
        return_statistics (Optional[RunningMeanStd]): Running return moments. When
            provided, updates them in place and trains against normalized targets.
        collect_stats: Compute detached diagnostics only when the learner will log them.

    Returns:
        Masked TD errors and on-device diagnostics, empty when logging is skipped.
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
        use_grad_norm_clip=use_grad_norm_clip,
        collect_stats=collect_stats,
    )


def optimize_value_critic(
    values: Tensor,
    target_returns: Tensor,
    mask: Tensor,
    *,
    optimizer: Optimizer,
    parameters: Iterable[Parameter],
    grad_norm_clip: float,
    use_grad_norm_clip: bool = True,
    value_clip: Optional[Tuple[Tensor, float]] = None,
    huber_delta: Optional[float] = None,
    collect_stats: bool = True,
) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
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
        parameters: Live critic parameters owned by the optimizer.
        grad_norm_clip: Maximum total gradient norm.
        use_grad_norm_clip: Apply the gradient limit independently of PPO value clipping.
        value_clip: Optional pair of pre-update predictions with the same shape
            as values and an absolute clipping radius in critic output units.
        huber_delta: Positive Huber threshold, or None for full squared error.
        collect_stats: Retain diagnostics for this critic step when logging is due.

    Returns:
        Masked, unclipped TD errors and detached scalar tensors on their original
        devices, or an empty dictionary when diagnostics were not requested.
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
    grad_norm = clip_grad_norm(
        parameters,
        grad_norm_clip,
        enabled=use_grad_norm_clip,
        collect_stats=collect_stats,
    )
    optimizer.step()
    if not collect_stats:
        return masked_td_error, {}

    # Leave the optimizer and the TD errors used by the actor independent of
    # logging. Keep scalar diagnostics on-device until the actor has finished.
    with th.no_grad():
        statistics = {
            "critic_loss": [loss.detach()],
            "critic_grad_norm": [grad_norm.detach()],
            "td_error_abs": [masked_td_error.abs().sum().double() / count],
            "q_taken_mean": [values.sum().double() / count],
            "target_mean": [target_returns.sum().double() / count],
        }
    return masked_td_error, statistics
