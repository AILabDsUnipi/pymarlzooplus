from __future__ import annotations

import torch as th


def recurrent_step_mask(terminated: th.Tensor, t: int) -> th.Tensor:
    """Choose which incoming histories to keep for observation t.

    The runner stores the outcome of action t at the same index as its
    observation. That outcome is unknown during action selection but already
    present when replaying a completed episode. Only the previous transition
    can reset the incoming state. A time limit leaves its terminal flag clear
    so the final observation can bootstrap with the collected history.

    Args:
        terminated: True terminal flags with shape (batch, time, 1).
        t: Zero-based observation index. At zero the caller supplies the
            initial state and there is no previous transition to inspect.

    Returns:
        Boolean keep mask of shape (batch, 1) on the input device.
    """
    if t == 0:
        return th.ones_like(terminated[:, 0], dtype=th.bool)
    return terminated[:, t - 1] == 0


def one_step_returns(
    rewards: th.Tensor,
    mask: th.Tensor,
    next_values: th.Tensor,
    gamma: float,
    *,
    terminated: th.Tensor,
) -> th.Tensor:
    """Build one-step targets from already aligned successor estimates.

    A target mixer can overflow even with finite inputs. If that happens at a
    terminal observation, multiplying its prediction by zero would still send
    NaN into the loss, replay priorities and running return statistics. Select
    the relevant values first. Keep errors on actual bootstrap values visible.

    Args:
        rewards: Immediate rewards including any intrinsic components.
        mask: Binary validity of reward-bearing transitions, including terminals.
        next_values: Target network predictions at t+1 aligned with the rewards
            at t. Team rewards and flags may broadcast over per-agent estimates.
        gamma: Discount applied to continuing transitions.
        terminated: True terminal flags. Time-limit cutoffs may bootstrap.

    Returns:
        Targets with the broadcast shape of rewards and estimates, zero on
        padding. Callers control detachment of the active inputs.
    """
    valid = mask.bool()
    if gamma == 0.0:
        return th.where(valid, rewards, th.zeros_like(next_values))
    successor = th.where(valid & ~terminated.bool(), next_values, 0.0)
    return th.where(valid, rewards, 0.0) + gamma * successor


def nstep_returns(
    rewards: th.Tensor,
    mask: th.Tensor,
    values: th.Tensor,
    nsteps: int,
    gamma: float,
    add_value_last_step: bool,
    *,
    terminated: th.Tensor,
) -> th.Tensor:
    """Build n-step targets without crossing terminal or per-episode storage boundaries.

    Each recurrence adds one real reward. True termination removes the successor
    value but retains that reward. At an earlier nonterminal collection boundary,
    ``add_value_last_step`` chooses whether to use the final observation's value.
    Padding never extends an episode's reward horizon or contributes a target.

    Args:
        rewards (Tensor): Rewards shaped ``[batch, transitions, agents]`` or with
            an agent axis that broadcasts to the value estimates. Floating inputs
            must share the values' dtype and device.
        mask (Tensor): Binary indicators of real reward-bearing transitions,
            broadcastable to the values' agent axes. Excludes padding and final
            observation-only slots, but includes each true terminal transition.
        values (Tensor): Value estimates ``[batch, transitions + 1, agents]``,
            including the final observation; determines output dtype and device.
        nsteps (int): Nonnegative reward horizon. Zero returns the current value
            at valid transitions. Longer horizons stop at each episode's boundary.
        gamma (float): Discount factor applied once per transition.
        add_value_last_step (bool): Bootstrap at nonterminal collection cutoffs.
            Does not disable ordinary n-step bootstrapping inside an episode, and
            never permits bootstrapping beyond true termination.
        terminated (Tensor): Binary true-terminal flags aligned with rewards and
            broadcastable to the agent axes. A time-limit truncation has flag zero.

    Returns:
        Tensor: Targets shaped ``[batch, transitions, agents]``. Inputs are not
        mutated or detached; callers own the target-gradient boundary. Invalid
        rewards/values contribute neither targets nor gradients. The output keeps
        the values' dtype/device and is invariant to additional trailing padding.

    Raises:
        ValueError: The reward horizon is negative.
    """
    if nsteps < 0:
        raise ValueError("nsteps must be nonnegative")

    valid = mask.bool()
    if gamma == 0.0 and nsteps > 0:
        # A zero-step lookup still returns V(t). For any positive horizon
        # only the current reward contributes, even if a future value is NaN.
        return th.where(valid, rewards, th.zeros_like(values[:, :-1]))
    continuing = valid & ~terminated.bool()
    next_valid = th.cat((valid[:, 1:], th.zeros_like(valid[:, :1])), dim=1)
    cutoff_values = values[:, 1:] if add_value_last_step else th.zeros_like(values[:, 1:])
    returns = th.where(valid, values[:, :-1], 0.0)

    # G_t^(k) = r_t + gamma * G_(t+1)^(k-1), with G_t^(0) = V_t.
    # Resolve each row's cutoff using its next transition mask, independently of
    # the batch width. Further iterations cannot add rewards beyond stored data.
    for _ in range(min(nsteps, rewards.size(1))):
        shifted_returns = th.cat((returns[:, 1:], th.zeros_like(returns[:, :1])), dim=1)
        successor = th.where(next_valid, shifted_returns, cutoff_values)
        # Select before multiplying: even NaN padding or a terminal successor
        # estimate must not leak into a real reward target through zero * NaN.
        continuation_value = th.where(continuing, successor, 0.0)
        returns = th.where(valid, rewards + gamma * continuation_value, 0.0)
    return returns


def td_lambda_returns(
    rewards: th.Tensor,
    terminated: th.Tensor,
    mask: th.Tensor,
    values: th.Tensor,
    gamma: float,
    td_lambda: float,
    *,
    add_value_last_step: bool = True,
) -> th.Tensor:
    r"""Mix one-step and recursive targets with a separate endpoint for each episode.

    For a valid transition, the successor return is the next lambda return when
    another real transition follows. At a collection cutoff, both mixture terms use
    the final observation's value if enabled, otherwise zero. True termination
    always removes the entire continuation and retains the reward.

    .. math::

        G_t = r_t + \gamma(1-d_t)[(1-\lambda)V_{t+1}+\lambda C_{t+1}].

    Here ``C`` is the next return or cutoff value as described above. Padding has
    target zero and cannot extend the trace or alter a preceding valid target.

    Args:
        rewards (Tensor): ``[batch, transitions, values]`` rewards, with singleton
            trailing axes allowed to broadcast to ``values``. Floating inputs must
            share the expected values' dtype and device.
        terminated (Tensor): Binary true-terminal flags aligned with rewards and
            broadcastable to the value axes. Time-limit truncations have flag zero.
        mask (Tensor): Binary real-transition validity, broadcastable to the value
            axes. Includes terminal transitions and excludes observation-only slots.
        values (Tensor): ``[batch, transitions + 1, values]`` estimates, including
            each episode's final observation. Determines output dtype and device.
        gamma (float): Discount in ``[0, 1]``. Zero uses only the current reward.
        td_lambda (float): Trace weight in ``[0, 1]``. Zero gives one-step TD;
            one gives the full reward-to-cutoff return plus any allowed bootstrap.
        add_value_last_step: Bootstrap at nonterminal cutoffs. The default retains
            ICES behavior. Within-episode bootstraps are independent of this flag.

    Returns:
        Tensor: ``[batch, transitions, values]`` targets. Inputs are neither mutated
        nor detached; callers own the target-gradient boundary. Invalid inputs and
        terminal successor values contribute neither targets nor gradients. Additional
        padding does not change valid outputs, including with nonfinite padding.
    """
    # A TD(lambda) target and V + GAE use the same return recurrence.
    # Translate the caller's terminal and cutoff rules into continuation
    # weights before the shared calculation. Suppress both terms at a cutoff
    # when the caller has explicitly disabled last-step bootstrapping.
    continuation = ~terminated.bool()
    if not add_value_last_step:
        valid = mask.bool()
        next_valid = th.cat((valid[:, 1:], th.zeros_like(valid[:, :1])), dim=1)
        continuation = continuation & next_valid
    return gae_returns(rewards, values, continuation, mask, gamma, td_lambda)


def gae_returns(
    rewards: th.Tensor,
    values: th.Tensor,
    continuation: th.Tensor,
    mask: th.Tensor,
    gamma: float,
    gae_lambda: float,
) -> th.Tensor:
    """Compute generalized-advantage returns with explicit terminal and padding masks.

    Substituting A(t+1) = R(t+1) - V(t+1) into the GAE formula gives
    R(t) = r(t) + gamma * c(t) * ((1-lambda) * V(t+1) + lambda * R(t+1)).
    At a cutoff, R(t+1) is the last observed value. Computing R directly avoids
    subtracting and then adding back V(t), which can erase a small terminal
    reward in FP32. Actors can still obtain advantages as R(t) - V(t).

    Args:
        rewards (Tensor): Rewards with leading ``[batch, transitions]`` axes;
            trailing singleton axes may broadcast across agents/value dimensions.
        values (Tensor): Denormalized values with one extra final timestep. All
            inputs must share a device and have compatible trailing dimensions.
        continuation (Tensor): Bootstrap/trace weights, usually one minus true
            termination. Time-limit truncations may retain a weight of one.
        mask (Tensor): Binary transition validity. Zero resets the backward trace
            and zeros the returned value at a padded timestep.
        gamma (float): Reward discount factor.
        gae_lambda (float): Discount factor for the advantage trace.

    Returns:
        Tensor: Returns with the shape, dtype, and device of ``values[:, :-1]``.
        This function does not detach values; callers own the gradient boundary.
    """
    valid = mask.bool()
    if gamma == 0.0:
        return th.where(valid, rewards, th.zeros_like(values[:, :-1]))

    weights = th.where(valid, continuation.to(dtype=values.dtype), 0.0)
    active = weights.bool()
    # Select before multiplying. Zero times a terminal NaN would still be NaN.
    immediate = th.where(valid, rewards, 0.0)
    bootstrap = th.where(active, values[:, 1:], 0.0)
    if gae_lambda == 0.0:
        return immediate + gamma * weights * bootstrap

    returns = th.empty_like(values[:, :-1])
    next_valid = th.cat((valid[:, 1:], th.zeros_like(valid[:, :1])), dim=1)
    following = th.zeros_like(values[:, 0])
    for step in reversed(range(rewards.size(1))):
        # Each episode has its own cutoff, including short rows in a padded
        # batch. At lambda one, skip the intermediate critic value entirely.
        estimate = bootstrap[:, step]
        successor = th.where(next_valid[:, step], following, estimate)
        if gae_lambda != 1.0:
            successor = (1 - gae_lambda) * estimate + gae_lambda * successor
        successor = th.where(active[:, step], successor, 0.0)
        following = immediate[:, step] + gamma * weights[:, step] * successor
        returns[:, step] = following
    return returns


def standardize_advantages(
    advantages: th.Tensor, mask: th.Tensor, epsilon: float = 1e-5
) -> th.Tensor:
    """Standardize advantages using detached statistics from valid entries only.

    Args:
        advantages (Tensor): Floating-point advantages on the training device.
        mask (Tensor): Valid entries, broadcastable to the advantage shape.
        epsilon (float): Stabilizer added to the population standard deviation.

    Returns:
        Tensor: Standardized advantages with the original shape and device.
        Statistics stay on-device and detached. Invalid entries are zero with
        zero gradient, including when a whole minibatch consists of padding.
    """
    valid = mask.bool().expand_as(advantages)
    samples = th.where(valid, advantages.detach(), 0.0)
    count = valid.sum().clamp_min(1)
    mean = samples.sum() / count
    variance = th.where(valid, samples - mean, 0.0).square().sum() / count
    return th.where(valid, advantages - mean, 0.0) / (variance.sqrt() + epsilon)
