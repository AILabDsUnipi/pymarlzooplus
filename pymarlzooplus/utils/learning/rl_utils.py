from __future__ import annotations

import torch as th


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
    valid = mask.bool()
    continuing = valid & ~terminated.bool()
    next_valid = th.cat((valid[:, 1:], th.zeros_like(valid[:, :1])), dim=1)
    if not add_value_last_step:
        # End each trace at its own last reward, including rows shorter than the
        # batch maximum. This cuts the direct and recursive terms together.
        continuing = continuing & next_valid
    # Select before arithmetic: zero times a NaN terminal/padded value is still NaN.
    bootstrap = th.where(continuing, values[:, 1:], 0.0)
    returns = th.zeros_like(values[:, :-1])
    following_return = th.zeros_like(values[:, 0])

    for step in reversed(range(rewards.size(1))):
        if gamma == 0.0:
            continuation = th.zeros_like(following_return)
        elif td_lambda == 0.0:
            continuation = bootstrap[:, step]
        else:
            # At each row's cutoff, both mixture terms must use its actual final
            # value. The next storage slot may belong solely to batch padding.
            successor = th.where(next_valid[:, step], following_return, bootstrap[:, step])
            if td_lambda == 1.0:
                continuation = successor
            else:
                continuation = (1 - td_lambda) * bootstrap[:, step] + td_lambda * successor
            continuation = th.where(continuing[:, step], continuation, 0.0)
        following_return = th.where(valid[:, step], rewards[:, step], 0.0) + gamma * continuation
        returns[:, step] = following_return
    return returns


def gae_returns(
    rewards: th.Tensor,
    values: th.Tensor,
    continuation: th.Tensor,
    mask: th.Tensor,
    gamma: float,
    gae_lambda: float,
) -> th.Tensor:
    """Compute generalized-advantage returns with explicit terminal and padding masks.

    Args:
        rewards (Tensor): Rewards with leading ``[batch, transitions]`` axes;
            trailing singleton axes may broadcast across agents/value dimensions.
        values (Tensor): Denormalized values with one extra final timestep. All
            inputs must share a device and have compatible trailing dimensions.
        continuation (Tensor): Bootstrap/trace weights, usually one minus true
            termination. Time-limit truncations may retain a weight of one.
        mask (Tensor): Valid-transition weights; zero resets the backward trace
            and zeros the returned value at a padded timestep.
        gamma (float): Reward discount factor.
        gae_lambda (float): Discount factor for the advantage trace.

    Returns:
        Tensor: Returns with the shape, dtype, and device of ``values[:, :-1]``.
        This function does not detach values; callers own the gradient boundary.
    """
    returns = th.zeros_like(values[:, :-1])
    gae = values.new_zeros(values.shape[:1] + values.shape[2:])
    for step in reversed(range(rewards.shape[1])):
        valid = mask[:, step].bool()
        weight = th.where(valid, continuation[:, step], 0.0)
        # Exclude unused values before arithmetic. Multiplying NaN by a zero
        # mask would corrupt earlier valid steps, even across a true terminal.
        successor = th.where(weight.bool(), values[:, step + 1], 0.0)
        trace = th.where(weight.bool(), gae, 0.0)
        current = th.where(valid, values[:, step], 0.0)
        delta = th.where(valid, rewards[:, step], 0.0) + gamma * weight * successor - current
        gae = (delta + gamma * gae_lambda * weight * trace) * mask[:, step]
        returns[:, step] = (gae + current) * mask[:, step]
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
