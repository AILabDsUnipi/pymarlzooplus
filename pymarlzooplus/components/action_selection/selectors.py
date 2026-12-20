from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch as th
import torch.nn.functional as F
from torch.distributions import Categorical

from pymarlzooplus.components.action_selection.schedules import DecayThenFlatSchedule

if TYPE_CHECKING:
    from torch import Tensor


def legal_policy(logits: Tensor, available: Tensor, mask_before_softmax: bool) -> Tensor:
    """Normalize on legal actions for both sampling and policy-gradient scoring.

    Args:
        logits: Floating action scores, with arbitrary leading axes.
        available: Matching availability indicators, possibly with unflattened agent axes.
        mask_before_softmax: Mask logits directly or renormalize the legal probability mass.

    Returns:
        Tensor: Differentiable probabilities shaped like the logits. Empty padding rows
        are zero and have no gradient. Only live rows are submitted to a sampler.
    """
    legal = available.reshape_as(logits).bool()
    masked = logits.masked_fill(~legal, -th.inf)
    # Padded recurrent chunks can have no legal action. Avoid softmax of all -inf.
    masked = masked.masked_fill(~legal.any(dim=-1, keepdim=True), 0.0)
    if mask_before_softmax:
        return masked.softmax(dim=-1).masked_fill(~legal, 0.0)

    # Renormalizing after softmax cancels its original denominator. Shift by the legal
    # maximum so even very large illegal logits cannot underflow all legal weights.
    weights = (masked - masked.amax(dim=-1, keepdim=True)).exp().masked_fill(~legal, 0.0)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)


def _categorical_action(
    policy: Tensor, available: Tensor, greedy: bool
) -> Tuple[Tensor, Categorical]:
    """Sample or take the mode of the same legal distribution for both policy selectors.

    Args:
        policy: Nonnegative weights shaped (batch, agents, actions). Each live
            row must have positive mass on at least one available action.
        available: Same-shaped indicator on the policy device. Zero excludes an action.
        greedy: Choose the first maximum without advancing the random stream.

    Returns:
        Long indices shaped (batch, agents) and the masked distribution used
        for HAPPO's log probabilities. Neither input is modified.
    """
    distribution = Categorical(policy.masked_fill(available == 0, 0.0))
    actions = distribution.probs.argmax(dim=-1) if greedy else distribution.sample()
    return actions, distribution


class MultinomialActionSelector:
    """Select from the controller's categorical policy with optional greedy evaluation.

    Args:
        args: Algorithm identity and evaluation rule. The controller owns any
            exploration that changes the probabilities used for policy gradients.

    Attributes:
        epsilon: Optional runner diagnostic set by COMA when collecting a batch.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Store the evaluation rule without creating an epsilon-greedy schedule.

        Args:
            args: Merged settings including the required test_greedy flag.

        Returns:
            None. The selector has no independent exploration state.
        """
        self.args = args
        self.algo_name: str = args.name
        self.test_greedy: bool = args.test_greedy
        self.epsilon: Optional[float] = None

    def select_action(
        self, agent_inputs: Tensor, avail_actions: Tensor, t_env: int, test_mode: bool = False
    ) -> Tensor:
        """Draw from the masked policy or take its mode during greedy evaluation.

        Args:
            agent_inputs: Policy weights shaped (batch, agents, actions).
            avail_actions: Matching mask of available actions on the same device.
            t_env: Environment steps, unused by categorical sampling.
            test_mode: Apply the configured evaluation rule when true.

        Returns:
            Long action indices shaped (batch, agents) on the policy device.
        """
        greedy = test_mode and self.test_greedy
        actions, _ = _categorical_action(agent_inputs, avail_actions, greedy)
        return actions


class EpsilonGreedyActionSelector:
    """Combine available-action Q maximization with scheduled random exploration.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize the epsilon schedule and remember the algorithm name.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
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
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Choose actions from Q values, optionally mixing the ICES intrinsic policy.

        Args:
            agent_inputs (Tensor): Extrinsic action scores shaped [batch, agents, actions].
            avail_actions (Tensor): Same-shaped indicator of legal actions.
            t_env (int): Cumulative environment steps used by the epsilon schedule.
            test_mode (bool): Select the configured evaluation exploration rate. Defaults to
                ``False``.
            int_agent_inputs (Optional[Tensor]): ICES intrinsic-policy logits with the same
                action axes. Defaults to ``None``.
            int_ratio (float): Probability of using intrinsic actions before epsilon mixing.
                Defaults to ``0.0``.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: Selected integer actions of shape (batch,
                agents); with intrinsic-policy inputs, also return its categorical entropy on
                the same batch/agent axes.
        """

        # Assuming agent_inputs is a batch of Q-Values for each agent bav
        self.epsilon = self.schedule.eval(t_env)

        if test_mode:
            self.epsilon = self.args.evaluation_epsilon
            if self.algo_name == "ices":
                int_ratio = 0.0

        # mask actions that are excluded from selection
        masked_q_values = agent_inputs.clone()
        masked_q_values[avail_actions == 0.0] = -float("inf")  # should never be selected!

        if self.algo_name == "ices":
            if int_agent_inputs is None:
                raise ValueError("ICES requires intrinsic policy inputs.")
            masked_int_q_values = int_agent_inputs.clone()
            masked_int_q_values[avail_actions == 0.0] = -float("inf")
            masked_int_q_values = F.softmax(masked_int_q_values, dim=-1)
            int_policy = Categorical(masked_int_q_values)
            int_actions = int_policy.sample().long()

        random_numbers = th.rand_like(agent_inputs[:, :, 0])
        pick_random = (random_numbers < self.epsilon).long()
        random_actions = Categorical(avail_actions.float()).sample().long()

        behavior_actions = masked_q_values.max(dim=2)[1]
        if self.algo_name == "ices":
            random_numbers = th.rand_like(agent_inputs[:, :, 0])
            pick_int = (random_numbers < int_ratio).long()
            behavior_actions = pick_int * int_actions + (1 - pick_int) * behavior_actions

        picked_actions = pick_random * random_actions + (1 - pick_random) * behavior_actions

        # MASER retains its extra availability check before accepting a joint action.
        if self.algo_name == "maser":
            if not (
                th.gather(avail_actions, dim=2, index=picked_actions.unsqueeze(2)) > 0.99
            ).all():
                return self.select_action(
                    agent_inputs,
                    avail_actions,
                    t_env,
                    test_mode,
                    int_agent_inputs=int_agent_inputs,
                    int_ratio=int_ratio,
                )

        if self.algo_name == "ices":
            return picked_actions, int_policy.entropy()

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
        picked_actions, policy = _categorical_action(
            agent_inputs, avail_actions, test_mode and self.args.test_greedy
        )
        if self.algo_name == "happo":
            return picked_actions, policy.log_prob(picked_actions)

        return picked_actions


REGISTRY = {
    "epsilon_greedy": EpsilonGreedyActionSelector,
    "multinomial": MultinomialActionSelector,
    "soft_policies": SoftPoliciesSelector,
}
