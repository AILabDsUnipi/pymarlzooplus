from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple, Union

import torch as th

from pymarlzooplus.components.action_selection.selectors import masked_policy_logits
from pymarlzooplus.controllers.basic_controller import basicController

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


# This multi-agent controller shares parameters between agents
class emcController(basicController):
    """EMC controller supporting recurrent sequence evaluation and optional individual action
    values.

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
        super().__init__(scheme, groups, args)

        self.use_individual_Q = self.args.use_individual_q_outputs

    def select_actions(
        self,
        ep_batch: EpisodeBatch,
        t_ep: int,
        t_env: int,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        test_mode: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Select available actions for batch indices bs at episode timestep t_ep.

        The selector uses t_env for exploration scheduling. Return (actions, extra_returns); the
        empty metadata dictionary preserves the runner interface when no behavior-policy
        statistics are needed.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t_ep (int): Zero-based timestep within the current episode.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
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

        avail_actions = ep_batch["avail_actions"][:, t_ep]

        if self.use_individual_Q is True:
            agent_outputs, _ = self.forward(ep_batch, t_ep, test_mode=test_mode)
        else:
            agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode)

        # Only select actions for the selected batch elements in bs
        chosen_actions = self.action_selector.select_action(
            agent_outputs[bs], avail_actions[bs], t_env, test_mode=test_mode
        )

        return chosen_actions, extra_returns

    def forward(
        self, ep_batch: EpisodeBatch, t: int, test_mode: bool = False, batch_inf: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Evaluate one timestep or the prefix ending before t when batch_inf is true.

        Update controller recurrent state. Return action values, or (action values, individual
        values) when use_individual_Q is enabled. The ordinary sequence path restores [batch,
        time, agents, actions] ordering.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.
            batch_inf (bool): Whether to evaluate an episode sequence in one call instead of a
                single timestep. Defaults to ``False``.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: Agent action values; when individual-Q heads
                are enabled, also return their values. Sequence inference retains the time axis.
        """

        epi_len = t if batch_inf else 1
        agent_inputs = self._build_inputs(ep_batch, t, batch_inf)

        avail_actions = (
            ep_batch["avail_actions"][:, :t]
            if batch_inf is True
            else ep_batch["avail_actions"][:, t : t + 1]
        )

        if self.use_individual_Q is True:
            agent_outs, self.hidden_states, individual_Q = self.agent(
                agent_inputs, self.hidden_states
            )
        else:
            agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)

        # Softmax the agent outputs if they're policy logits
        if self.agent_output_type == "pi_logits":
            if self.mask_before_softmax is True:
                # Make the logits for unavailable actions very negative to minimise their effect on the softmax
                reshaped_avail_actions = avail_actions.transpose(1, 2).reshape(
                    ep_batch.batch_size * self.n_agents, epi_len, -1
                )
                agent_outs = masked_policy_logits(agent_outs, reshaped_avail_actions)
            agent_outs = th.nn.functional.softmax(agent_outs, dim=-1)

            if not test_mode:
                # Epsilon floor
                epsilon_action_num = agent_outs.size(-1)
                if self.mask_before_softmax is True:
                    # With probability epsilon, we will pick an available action uniformly
                    epsilon_action_num = reshaped_avail_actions.sum(dim=-1, keepdim=True)
                    epsilon_action_num = epsilon_action_num.float().clamp_min(1)

                agent_outs = (1 - self.action_selector.epsilon) * agent_outs + th.ones_like(
                    agent_outs
                ) * self.action_selector.epsilon / epsilon_action_num

                if self.mask_before_softmax is True:
                    # Zero out the unavailable actions
                    agent_outs[reshaped_avail_actions == 0] = 0.0

        if self.use_individual_Q is True:
            return (
                agent_outs.view(ep_batch.batch_size, self.n_agents, -1),
                individual_Q.view(ep_batch.batch_size, self.n_agents, -1),
            )
        else:
            if batch_inf is False:
                return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)
            else:
                return agent_outs.view(ep_batch.batch_size, self.n_agents, epi_len, -1).transpose(
                    1, 2
                )

    def init_hidden(self, batch_size: int) -> None:
        """Initialize recurrent state for a new batch of episodes before stepping through time.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """
        if self.args.agent == "rnn_emc":
            self.hidden_states = (
                self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)
            )  # bav
        else:
            raise ValueError(f"self.args.agent: {self.args.agent}")

    def _build_inputs(
        self, batch: EpisodeBatch, t: int, batch_inf: bool
    ) -> Union[Tensor, List[Union[Tensor, List[Any]]]]:
        """Build observations and optional previous-action and ID features for a step or prefix.

        Sequence inputs group each agent's complete history before flattening batch and agent
        axes, so the recurrent network sees time in its original order.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            batch_inf (bool): Whether to evaluate an episode sequence in one call instead of a
                single timestep.

        Returns:
            Union[Tensor, List[Union[Tensor, List[Any]]]]: Concatenated observation,
                previous-action, and identity features; image paths return image tensors and a
                separate auxiliary-feature tensor or empty list. Leading dimensions follow the
                rollout or sequence-inference mode.
        """

        # Assumes homogenous agents.
        # Other MACs might want to, e.g., delegate building inputs to each agent
        bs = batch.batch_size

        if batch_inf is False:
            inputs = [batch["obs"][:, t]]

            if self.args.obs_last_action:
                if t == 0:
                    inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
                else:
                    inputs.append(batch["actions_onehot"][:, t - 1])
            if self.args.obs_agent_id:
                inputs.append(
                    th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1)
                )

            if self.is_image is False:
                inputs = th.cat([x.reshape(bs * self.n_agents, 1, -1) for x in inputs], dim=2)
            else:
                img_ch, img_h, img_w = inputs[0].shape[2:]
                inputs = [
                    inputs[0].reshape(bs * self.n_agents, 1, img_ch, img_h, img_w),
                    []
                    if len(inputs) == 1
                    else th.cat([x.reshape(bs * self.n_agents, 1, -1) for x in inputs[1:]], dim=-1),
                ]
        else:
            inputs = [batch["obs"][:, :t]]

            if self.args.obs_last_action:
                last_actions = th.zeros_like(batch["actions_onehot"][:, :t])
                last_actions[:, 1:] = batch["actions_onehot"][:, : t - 1]
                inputs.append(last_actions)
            if self.args.obs_agent_id:
                inputs.append(
                    th.eye(self.n_agents, device=batch.device)
                    .view(1, 1, self.n_agents, self.n_agents)
                    .expand(bs, t, -1, -1)
                )

            if self.is_image:
                images = (
                    inputs[0].transpose(1, 2).reshape(bs * self.n_agents, t, *inputs[0].shape[-3:])
                )
                extras = (
                    []
                    if len(inputs) == 1
                    else th.cat(
                        [x.transpose(1, 2).reshape(bs * self.n_agents, t, -1) for x in inputs[1:]],
                        dim=-1,
                    )
                )
                inputs = [images, extras]
            else:
                inputs = th.cat(
                    [x.transpose(1, 2).reshape(bs * self.n_agents, t, -1) for x in inputs], dim=2
                )

        return inputs
