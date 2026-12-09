from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

from pymarlzooplus.controllers.basic_controller import basicController

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class commformerController(basicController):
    """CommFormer controller adapting communication-transformer actions and values to the runner.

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
            "COMMFORMER requires agent_output_type='pi_logits'"
        )
        assert args.action_selector == "soft_policies", (
            "COMMFORMER requires action_selector='soft_policies'"
        )
        assert not args.obs_last_action, "COMMFORMER requires obs_last_action=False"
        assert not args.obs_agent_id, "CommFormer requires obs_agent_id=False"

        super().__init__(scheme, groups, args)

        self.n_agents = args.n_agents
        self.input_shape = self.agent.input_shape
        self.n_actions = args.n_actions
        self.n_embd = args.transformer_embed_dim

    def select_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t_ep: int,
        t_env: int,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        test_mode: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Return sampled actions and detached behavior log probabilities and values for active
        batch entries.

        ParallelRunner stores the statistics beside the actions so PPO-style updates can compare
        the current policy with the collection policy.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t_ep (int): Zero-based timestep within the current episode.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts. Accepted for interface
                compatibility; this implementation does not read it directly.
            bs (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous slice, or
                explicit index collection selecting batch/time entries. Defaults to
                ``slice(None)``.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Dict[str, Any]]: Chosen action indices of shape (selected_batch,
                agents), possibly with a final singleton axis, and extra rollout fields or ICES
                diagnostics. On-policy fields include behavior log probabilities and value
                estimates.
        """
        extra_returns = {}
        values, actions, action_log_probs = self.forward(ep_batch, t_ep, test_mode=test_mode)
        values, actions, action_log_probs = values[bs], actions[bs], action_log_probs[bs]
        extra_returns.update(
            {"log_probs": action_log_probs.clone().detach(), "values": values.clone().detach()}
        )
        return actions, extra_returns

    def forward(
        self, ep_batch: Union[EpisodeBatch, Dict[str, Any]], t: int, test_mode: bool = False
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Build timestep inputs and return (values, actions, action_log_probs) from the
        transformer.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Values, actions, and behavior action log
                probabilities, in that order, with batch/agent axes.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        avail_actions = ep_batch["avail_actions"][:, t]
        values, actions, action_log_probs = self.get_actions(
            ep_batch, t, agent_inputs, avail_actions, test_mode
        )
        return values, actions, action_log_probs

    def get_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        obs: Tensor,
        available_actions: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Reshape inputs to [batch, agents, features] and obtain autoregressive joint actions.

        The agent returns actions first; this controller reorders the result to (values,
        actions, action_log_probs). deterministic selects modal actions instead of sampling.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.
            deterministic (bool): Whether to choose the highest-probability action or exact
                graph instead of sampling. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Values, sampled action indices, and their log
                probabilities, in that order, with batch/agent axes and a trailing singleton
                axis.
        """
        obs = self.agent.encode_inputs(obs).reshape(-1, self.n_agents, self.input_shape)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.n_agents, self.n_actions)
        # Keep the agent API intact and reorder its result for the runner-facing
        # controller contract below.
        actions, action_log_probs, values = self.agent.get_actions(
            ep_batch, t, obs, available_actions, deterministic
        )
        return values, actions, action_log_probs

    def get_values(
        self, ep_batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tensor:
        """Return flattened batch/time/agent values using the deterministic communication graph.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tensor: Centralized value estimates flattened to (batch * agents, 1).
        """
        return self.agent.get_values(ep_batch, t).reshape(-1, 1)

    def evaluate_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        steps: int = 0,
        total_step: int = 0,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluate stored actions, flatten both agent outputs, and average their entropy.

        Reorder the agent's (action_log_probs, values, entropy) result to the learner's
        (values, action_log_probs, entropy) contract.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            steps (int): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``0``.
            total_step (int): Current or total environment-step budget used to schedule
                communication-graph learning. Defaults to ``0``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Values and recorded-action log probabilities, each
                flattened to (-1, 1), followed by mean policy entropy as a scalar tensor. This
                controller order differs from the underlying agent order.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        actions = ep_batch["actions"][:, t]
        available_actions = ep_batch["avail_actions"][:, t]
        agent_inputs = self.agent.encode_inputs(agent_inputs).reshape(
            -1, self.n_agents, self.input_shape
        )
        actions = actions.reshape(-1, self.n_agents, 1)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.n_agents, self.n_actions)
        action_log_probs, values, entropy = self.agent.evaluate_actions(
            ep_batch, t, agent_inputs, actions, available_actions, steps, total_step
        )
        action_log_probs = action_log_probs.view(-1, 1)
        values = values.view(-1, 1)
        entropy = entropy.view(-1, 1)
        entropy = entropy.mean()
        return values, action_log_probs, entropy

    def init_hidden(self, batch_size: int) -> None:
        """Satisfy the controller interface; this transformer maintains no rollout recurrent state.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch. Accepted for interface compatibility; this implementation does not read
                it directly.

        Returns:
            None: No value is returned.
        """
        return
