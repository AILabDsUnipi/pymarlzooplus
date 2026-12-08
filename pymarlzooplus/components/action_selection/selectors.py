"""Translate controller outputs into discrete actions.

Inputs normally have shape [batch, agents, actions]. Availability masks come
from the environment batch. Return values retain algorithm-specific extras:
HAPPO receives behavior log probabilities and ICES receives intrinsic-policy
entropy. Controllers adapt those outputs to the runner's extras dictionary.
"""

import torch as th
from torch.distributions import Categorical
from .schedules import DecayThenFlatSchedule
import torch.nn.functional as F


class MultinomialActionSelector:
    """Sample available actions from policy probabilities, with optional greedy evaluation."""

    def __init__(self, args):
        """Initialize the logged exploration schedule and categorical-selection settings."""
        self.args = args

        self.schedule = DecayThenFlatSchedule(
            args.epsilon_start, args.epsilon_finish, args.epsilon_anneal_time, decay="linear"
        )
        self.epsilon = self.schedule.eval(0)
        self.test_greedy = getattr(args, "test_greedy", True)
        self.action_selector_strategy = args.action_selector_strategy

    def select_action(self, agent_inputs, avail_actions, t_env, test_mode=False):
        """Return [batch, agents] action indices from masked policy probabilities.

        Unavailable actions receive zero probability. Evaluation uses the maximum
        when ``test_greedy`` is enabled; otherwise sampling remains categorical.
        The epsilon schedule is updated for reporting, but is not mixed into this
        categorical policy by this selector.
        """
        masked_policies = agent_inputs.clone()
        masked_policies[avail_actions == 0.0] = 0.0

        self.epsilon = self.schedule.eval(t_env)

        if test_mode and self.test_greedy:
            picked_actions = masked_policies.max(dim=2)[1]
        else:
            picked_actions = Categorical(masked_policies).sample().long()

        if self.action_selector_strategy == "maser_selector_strategy":
            if not (
                th.gather(avail_actions, dim=2, index=picked_actions.unsqueeze(2)) > 0.99
            ).all():
                return self.select_action(agent_inputs, avail_actions, t_env, test_mode)

        return picked_actions


class EpsilonGreedyActionSelector:
    """Combine available-action Q maximization with scheduled random exploration."""

    def __init__(self, args):
        """Initialize the epsilon schedule and algorithm-specific selection strategy."""
        self.args = args
        self.algo_name = args.name

        self.schedule = DecayThenFlatSchedule(
            args.epsilon_start, args.epsilon_finish, args.epsilon_anneal_time, decay="linear"
        )
        self.epsilon = self.schedule.eval(0)
        self.action_selector_strategy = args.action_selector_strategy

    def select_action(
        self,
        agent_inputs,
        avail_actions,
        t_env,
        test_mode=False,
        *,
        int_agent_inputs=None,
        int_ratio=0.0,
    ):
        """Choose actions from Q values, optionally mixing the ICES intrinsic policy.

        Args:
            agent_inputs: Extrinsic action scores shaped [batch, agents, actions].
            avail_actions: Same-shaped indicator of legal actions.
            t_env: Cumulative environment steps used by the epsilon schedule.
            test_mode: Select the configured evaluation exploration rate.
            int_agent_inputs: ICES intrinsic-policy logits with the same action axes.
            int_ratio: Probability of using intrinsic actions before epsilon mixing.

        Returns:
            Action indices [batch, agents], or for ICES a pair containing those
            indices and the intrinsic categorical policy's entropy.
        """

        # Assuming agent_inputs is a batch of Q-Values for each agent bav
        self.epsilon = self.schedule.eval(t_env)

        if test_mode:
            # Greedy action selection only
            if self.algo_name == "ices":
                self.epsilon = getattr(self.args, "test_noise", 0.0)
                int_ratio = 0.0
            else:
                self.epsilon = self.args.evaluation_epsilon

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

        if self.action_selector_strategy == "maser_selector_strategy":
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
    """Sample controller-provided categorical policies and expose HAPPO behavior log probabilities."""

    def __init__(self, args):
        """Store the algorithm name used to select the return-value contract."""
        self.args = args
        self.algo_name = args.name

    def select_action(self, agent_inputs, avail_actions, t_env, test_mode=False):
        """Sample [batch, agents] action indices from the supplied probabilities.

        This selector relies on upstream policy processing rather than applying
        ``avail_actions`` itself. HAPPO additionally receives the selected actions'
        log probabilities, which are stored for its later importance-ratio update.
        """
        m = Categorical(agent_inputs)
        picked_actions = m.sample().long()

        if self.algo_name == "happo":
            log_probs = m.log_prob(picked_actions)
            return picked_actions, log_probs

        return picked_actions


REGISTRY = {
    "epsilon_greedy": EpsilonGreedyActionSelector,
    "multinomial": MultinomialActionSelector,
    "soft_policies": SoftPoliciesSelector,
}
