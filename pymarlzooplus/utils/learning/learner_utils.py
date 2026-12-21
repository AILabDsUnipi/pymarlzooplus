from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch as th

from pymarlzooplus.utils.runtime.config_utils import validate_target_update

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module, Parameter
    from torch.optim import Optimizer

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.components.data_processing.normalization import RunningMeanStd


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
) -> Tuple[Tensor, Dict[str, List[float]]]:
    """Fit fresh predictions to prepared returns for one value update.

    Keeping the fit separate lets PPO reuse detached rollout targets across
    epochs while computing a new critic gradient at every optimizer step.

    Args:
        values: Live predictions shaped (batch, transitions, agents).
        target_returns: Matching targets in the critic's output units.
        mask: Valid agent transitions, excluding padding and the final observation.
        optimizer: Optimizer for the live critic.
        parameters: Live critic parameters to clip.
        grad_norm_clip: Maximum total gradient norm.

    Returns:
        Masked pre-update errors and diagnostics for the completed critic step.
    """
    # Only the online critic receives gradients, regardless of the return builder.
    masked_td_error = (target_returns.detach() - values) * mask
    loss = (masked_td_error**2).sum() / mask.sum()
    optimizer.zero_grad()
    loss.backward()
    grad_norm = th.nn.utils.clip_grad_norm_(parameters, grad_norm_clip)
    optimizer.step()
    mask_elems = mask.sum().item()
    statistics = {
        "critic_loss": [loss.item()],
        "critic_grad_norm": [grad_norm.item()],
        "td_error_abs": [masked_td_error.abs().sum().item() / mask_elems],
        "target_mean": [(target_returns * mask).sum().item() / mask_elems],
        "q_taken_mean": [(values * mask).sum().item() / mask_elems],
    }
    return masked_td_error, statistics
