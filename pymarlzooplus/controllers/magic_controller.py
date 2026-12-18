from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Sequence, Tuple, Union

from pymarlzooplus.components.action_selection.selectors import legal_policy
from pymarlzooplus.controllers.basic_controller import basicController

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class magicController(basicController):
    """MAGIC controller carrying LSTM state and communication features for the critic.

    The runner calls select_actions during collection; learners call forward or evaluate_actions
    on stored batches. Controller state belongs to the current rollout or recurrent unroll and
    must be initialized at its start.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(
        self, scheme: Dict[str, Dict[str, Any]], groups: Dict[str, int], args: SimpleNamespace
    ) -> None:
        """Build the controller from the batch scheme, agent groups, and merged configuration.

        The scheme describes stored tensor shapes; args selects the agent implementation and its
        action-selection behavior.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        assert args.agent_output_type == "pi_logits", (
            "MAGIC requires agent_output_type='pi_logits'"
        )
        assert args.action_selector in ("soft_policies", "multinomial"), (
            "MAGIC requires a policy action selector"
        )
        super().__init__(scheme, groups, args)

    def select_actions(
        self,
        ep_batch: EpisodeBatch,
        t_ep: int,
        t_env: int,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        test_mode: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Record both graph draws before applying the behavior policy.

        Args:
            ep_batch: Rollout owning the per-episode graph noise.
            t_ep: Current observation index.
            t_env: Environment step for the action selector.
            bs: Rows still collecting actions.
            test_mode: Whether to use the evaluation action selector.

        Returns:
            Tuple: Selected action indices and runner metadata. Only the noise
            for active rows changes. Learner forwards reuse it without resampling.
        """
        noise = ep_batch["magic_noise"][:, t_ep]
        # If X is unit exponential then -log(X) is a standard Gumbel.
        selected = noise[bs]
        noise[bs] = selected.new_empty(selected.shape).exponential_().log_().neg_()
        return super().select_actions(ep_batch, t_ep, t_env, bs=bs, test_mode=test_mode)

    def forward(
        self,
        ep_batch: EpisodeBatch,
        t: int,
        test_mode: bool = False,
        return_critic_inputs: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tuple[Tensor, Tensor]]]:
        """Evaluate the communication policy and update its LSTM hidden and cell states.

        Return [batch, agents, actions] outputs; when return_critic_inputs is true, also return
        communication features consumed by the MAGIC critic.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``. Accepted for interface
                compatibility; this implementation does not read it directly.
            return_critic_inputs (bool): Whether to include the centralized critic feature
                tensor in the return value. Defaults to ``False``.

        Returns:
            Union[Tensor, Tuple[Tensor, Tuple[Tensor, Tensor]]]: Agent action outputs,
                optionally followed by the pair of recurrent and communicated critic features
                when return_critic_inputs is true.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        avail_actions = ep_batch["avail_actions"][:, t]

        agent_outs, self.hidden_states, critic_inputs = self.agent(
            agent_inputs, self.hidden_states, ep_batch["magic_noise"][:, t]
        )

        if self.agent_output_type == "pi_logits":
            agent_outs = legal_policy(agent_outs, avail_actions, self.args.mask_before_softmax)

        agent_outs = agent_outs.view(ep_batch.batch_size, self.n_agents, -1)
        if return_critic_inputs:
            return agent_outs, critic_inputs
        return agent_outs

    def init_hidden(self, batch_size: int) -> None:
        """Expand both LSTM hidden and cell states across the episode batch and agents.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """
        hidden_state, cell_state = self.agent.init_hidden()
        self.hidden_states = (
            hidden_state.unsqueeze(0).expand(batch_size, self.n_agents, -1),
            cell_state.unsqueeze(0).expand(batch_size, self.n_agents, -1),
        )
