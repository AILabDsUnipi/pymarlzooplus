from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch as th
import torch.nn.functional as F
from torch.distributions import Categorical

from pymarlzooplus.components.action_selection.schedules import DecayThenFlatSchedule
from pymarlzooplus.utils.runtime.config_utils import validate_epsilon_greedy
from pymarlzooplus.utils.torch_utils import promote_fp16

if TYPE_CHECKING:
    from torch import Tensor


def masked_action_scores(scores: Tensor, available: Tensor) -> Tensor:
    """Exclude illegal actions from maxima and give empty replay rows a zero value.

    Args:
        scores: Floating Q-values or logits with actions on the final axis.
        available: Same-device indicators in the same row order as the scores.

    Returns:
        A new tensor with the input shape, device and dtype. Gradients propagate
        only through legal entries. Empty rows have no executable action and
        must still be excluded from losses by the transition mask.
    """
    legal = available.reshape_as(scores).bool()
    # Negative infinity is representable even in FP16 and cannot tie a legal
    # score equal to the smallest finite value. Never feed an all-infinite
    # row into a mixer or softmax, even if a later loss will mask its result.
    masked = scores.masked_fill(~legal, -th.inf)
    return masked.masked_fill(~legal.any(dim=-1, keepdim=True), 0.0)


def masked_policy_logits(logits: Tensor, available: Tensor) -> Tensor:
    """Prepare finite scores for categorical and Gumbel policies.

    Args:
        logits: Policy scores with a final action axis, possibly autocast.
        available: Matching action availability on the same device.

    Returns:
        Differentiable scores relative to the best legal action on the last
        axis. FP16 inputs are promoted to FP32. Padded rows use equal finite
        scores for distribution construction and carry no loss weight.
    """
    # A fixed mask applied to raw logits can beat every legal action. Remove
    # the common offset first. This also keeps log(2) and unit-scale Gumbel
    # noise representable when two legal scores tie near e.g. -2e10 in FP32.
    # The shift cancels in softmax, so its derivative is unnecessary.
    masked = masked_action_scores(promote_fp16(logits), available)
    centered = masked - masked.amax(dim=-1, keepdim=True).detach()
    # The best legal score is now zero. Bound the negative tail, including
    # overflow from opposite finite extremes, at the existing finite mask.
    # Such weights already underflow to zero in all supported policy dtypes.
    return centered.clamp_min(-1e10)


def legal_policy(logits: Tensor, available: Tensor, mask_before_softmax: bool) -> Tensor:
    """Normalize on legal actions for both sampling and policy-gradient scoring.

    Args:
        logits: Floating action scores, with arbitrary leading axes.
        available: Matching availability indicators, possibly with unflattened agent axes.
        mask_before_softmax: Mask logits directly or renormalize the legal probability mass.

    Returns:
        Tensor: Differentiable probabilities shaped like the logits. FP16 inputs
        yield FP32 probabilities for sampling, log probabilities and entropy.
        Empty padding rows are zero and have no gradient. Only live rows are sampled.
    """
    # Promote before normalizing. In FP16 the learners' 1e-10 log stabilizer
    # rounds to zero, turning the entropy of an illegal action into 0 * log(0).
    # Keeping the softmax in FP32 also avoids casting a large log derivative
    # back to half before it passes through the softmax derivative.
    legal = available.reshape_as(logits).bool()
    masked = masked_action_scores(promote_fp16(logits), legal)
    if mask_before_softmax:
        return masked.softmax(dim=-1).masked_fill(~legal, 0.0)

    # Renormalizing after softmax cancels its original denominator. Shift by the legal
    # maximum so even very large illegal logits cannot underflow all legal weights.
    weights = (masked - masked.amax(dim=-1, keepdim=True)).exp().masked_fill(~legal, 0.0)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)


def policy_log_probabilities(probabilities: Tensor) -> Tensor:
    """Score HAPPO probabilities consistently during collection and training.

    PyTorch's Categorical(probs=...) samples the normalized weights, but its
    log_prob converts them to logits after clamping at machine epsilon. A
    probability of 1e-8 is representable in FP32 yet smaller than epsilon.
    Scoring it as epsilon during collection and adding 1e-10 during learning
    gives an unchanged policy a PPO ratio near 0.085. Keep the true log for
    normal positive probabilities, including log(1) for a forced action.

    Args:
        probabilities: Floating tensor of normalized probabilities, either all
            actions or only those selected. The controller promotes FP16 logits
            before softmax.

    Returns:
        Differentiable log probabilities on the same device. The smallest
        positive normal value bounds the log and its derivative at zero so
        illegal actions contribute zero to entropy without producing NaNs.
    """
    return probabilities.clamp_min(th.finfo(probabilities.dtype).tiny).log()


class EpsilonGreedyActionSelector:
    """Combine available-action Q maximization with scheduled random exploration.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize the epsilon schedule and remember the algorithm name.

        Args:
            args: Algorithm name, training schedule in environment steps and
                fixed evaluation probability.

        Returns:
            None. The selector starts at the configured training probability.

        Raises:
            AssertionError: The schedule or evaluation probability is invalid.
        """
        validate_epsilon_greedy(args)
        self.args = args
        self.algo_name = args.name

        self.schedule = DecayThenFlatSchedule(
            args.epsilon_start, args.epsilon_finish, args.epsilon_anneal_time, decay="linear"
        )
        self.epsilon = self.schedule.eval(0)

    def select_action(
        self,
        agent_inputs: Tensor,
        avail_actions: Tensor,
        t_env: int,
        test_mode: bool = False,
        *,
        int_agent_inputs: Optional[Tensor] = None,
        int_ratio: float = 0.0,
    ) -> Tensor:
        """Choose actions from Q values, optionally mixing the ICES intrinsic policy.

        Greedy decisions consume no random draws. ICES samples its intrinsic
        policy only during training with a positive mixing probability. Its
        learner computes the entropy bonus from differentiable replay logits.

        Args:
            agent_inputs (Tensor): Extrinsic action scores shaped [batch, agents, actions].
            avail_actions (Tensor): Same-shaped indicator of legal actions. MASER
                accepts entries strictly above 0.99 for both exploration and exploitation.
            t_env (int): Cumulative environment steps used by the epsilon schedule.
            test_mode (bool): Select the configured evaluation exploration rate. Defaults to
                ``False``.
            int_agent_inputs (Optional[Tensor]): Intrinsic logits with the same action
                axes, required for ICES. Defaults to ``None``.
            int_ratio (float): Probability of using intrinsic actions before epsilon mixing.
                Defaults to ``0.0``.

        Returns:
            Tensor: Integer action indices of shape (batch, agents) on the scores' device.

        Raises:
            ValueError: ICES lacks intrinsic policy inputs or a MASER action row
                has no legal choice.
        """
        self.epsilon = self.schedule.eval(t_env)

        if test_mode:
            self.epsilon = self.args.evaluation_epsilon
            if self.algo_name == "ices":
                int_ratio = 0.0

        if self.algo_name == "maser":
            # Apply MASER's original acceptance threshold before either draw.
            # Retrying an entire joint action cannot fix an empty row or change
            # a rejected greedy choice. It also resamples unrelated agents.
            # This check is only for collection. Replay padding may be empty.
            avail_actions = avail_actions > 0.99
            if not avail_actions.any(dim=-1).all():
                raise ValueError("MASER requires a legal action for every agent in the batch.")

        masked_q_values = masked_action_scores(agent_inputs, avail_actions)

        int_actions = None
        if self.algo_name == "ices":
            if int_agent_inputs is None:
                raise ValueError("ICES requires intrinsic policy inputs.")
            if int_ratio > 0:
                masked_logits = masked_action_scores(int_agent_inputs, avail_actions)
                int_actions = Categorical(F.softmax(masked_logits, dim=-1)).sample()

        # Keep the existing draw order when both exploration policies are active.
        # Sampling a discarded candidate still advances the generator.
        if self.epsilon > 0:
            pick_random = th.rand_like(agent_inputs[:, :, 0]) < self.epsilon
            random_actions = Categorical(avail_actions.float()).sample()

        picked_actions = masked_q_values.argmax(dim=2)
        if int_actions is not None:
            pick_int = th.rand_like(agent_inputs[:, :, 0]) < int_ratio
            picked_actions = th.where(pick_int, int_actions, picked_actions)
        if self.epsilon > 0:
            picked_actions = th.where(pick_random, random_actions, picked_actions)

        return picked_actions


class SoftPoliciesSelector:
    """Sample a masked categorical policy during training and optionally during evaluation.

    Args:
        args: Algorithm name and the test_greedy setting for controllers that
            delegate evaluation to this selector.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Keep the policy settings and identify HAPPO's extra log-probability output.

        Args:
            args: Merged algorithm and environment settings.

        Returns:
            None. This selector has no exploration schedule.
        """
        self.args = args
        self.algo_name: str = args.name
        # The runner logs a value only when COMA actually mixes its policy.
        self.epsilon: Optional[float] = None

    def select_action(
        self, agent_inputs: Tensor, avail_actions: Tensor, t_env: int, test_mode: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Choose legal actions from the controller's categorical policy.

        Training always samples. With test_greedy enabled, evaluation selects the
        first most probable legal action without consuming a random draw.

        Args:
            agent_inputs: Nonnegative policy weights of shape (batch, agents, actions).
                Each active row must have positive mass on at least one legal action.
            avail_actions: Matching mask on the same device. Zero excludes an action.
            t_env: Environment steps, unused by this selector.
            test_mode: Apply the configured evaluation rule when true.

        Returns:
            Long action indices of shape (batch, agents) on the input device.
            HAPPO returns a pair of indices and their log probabilities under
            the masked policy, including when evaluation selects the mode.
        """
        # Mask without changing the controller's tensor. HAPPO also scores
        # greedy evaluation actions under this same normalized distribution.
        policy = Categorical(agent_inputs.masked_fill(avail_actions == 0, 0.0))
        if test_mode and self.args.test_greedy:
            picked_actions = policy.probs.argmax(dim=-1)
        else:
            picked_actions = policy.sample()
        if self.algo_name == "happo":
            selected = policy.probs.gather(-1, picked_actions.unsqueeze(-1)).squeeze(-1)
            return picked_actions, policy_log_probabilities(selected)

        return picked_actions


REGISTRY = {
    "epsilon_greedy": EpsilonGreedyActionSelector,
    "soft_policies": SoftPoliciesSelector,
}
