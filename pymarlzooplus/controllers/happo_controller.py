from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import torch as th

from pymarlzooplus.components.action_selection.selectors import legal_policy
from pymarlzooplus.controllers.basic_controller import basicController
from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


# This multi-agent controller shares parameters between agents
class happoController(basicController):
    """HAPPO controller routing per-agent policies through the sequential-update learner.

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
        # HAPPO stores categorical log probabilities for its PPO importance ratio.
        assert args.agent_output_type == "pi_logits", (
            "HAPPO requires agent_output_type='pi_logits'"
        )
        assert args.action_selector == "soft_policies", (
            "HAPPO requires action_selector='soft_policies'"
        )
        super().__init__(scheme, groups, args)
        self.policy_id: int = 0

    def select_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t_ep: int,
        t_env: int,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        test_mode: bool = False,
        agent_id: Optional[int] = None,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Delegate joint collection to the learner, or select actions for one agent.

        Per-agent collection also evaluates its critic and returns detached log probabilities,
        values, and enabled recurrent states for storage by ParallelRunner.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t_ep (int): Zero-based timestep within the current episode.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts.
            bs (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous slice, or
                explicit index collection selecting batch/time entries. Defaults to
                ``slice(None)``.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.
            agent_id (Optional[int]): Zero-based index identifying the selected agent or player.
                Defaults to ``None``.

        Returns:
            Tuple[Tensor, Dict[str, Any]]: Chosen action indices of shape (selected_batch,
                agents) and a dictionary containing behavior log probabilities, values
                and any recurrent states needed for training.
        """

        extra_returns = {}

        if agent_id is None:
            return self.learner.select_actions(ep_batch, t_ep, t_env, bs, test_mode)

        # Only select actions for the selected batch elements in bs
        avail_actions = ep_batch["avail_actions"][:, t_ep, agent_id].unsqueeze(1)

        agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode, agent_id=agent_id)

        select_actions_returns = self.action_selector.select_action(
            agent_outputs[bs], avail_actions[bs], t_env, test_mode=test_mode
        )
        # Get actions, log probs, and hidden states
        chosen_actions, chosen_log_probs = select_actions_returns
        if self.agent.use_rnn is True:
            extra_returns.update({"hidden_states": self.hidden_states.clone().detach()})

        # Get values and critic hidden states
        critic_returns = self.critic(ep_batch, t_ep, hidden_states=self.critic.hidden_states)
        values = critic_returns[0]
        if self.critic.use_rnn_critic is True:
            self.critic.hidden_states = critic_returns[1]
            extra_returns.update(
                {"hidden_states_critic": self.critic.hidden_states.clone().detach()}
            )

        extra_returns.update(
            {
                "log_probs": chosen_log_probs.clone().detach(),
                "values": values[bs].clone().detach(),
            }
        )

        return chosen_actions, extra_returns

    def forward(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        test_mode: bool = False,
        batch_inf: bool = False,
        masks: Optional[Tensor] = None,
        agent_id: Optional[int] = None,
        hidden_states: Optional[Tensor] = None,
        boundaries: Optional[Tuple[int, ...]] = None,
    ) -> Tensor:
        """Evaluate a selected agent at one step or over a training sequence.

        Explicit hidden_states and masks let the learner initialize recurrent chunks from
        collection states and reset recurrence at episode boundaries. The resulting recurrent
        state is retained on the controller.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``. Accepted for interface
                compatibility; this implementation does not read it directly.
            batch_inf (bool): Whether to evaluate an episode sequence in one call instead of a
                single timestep. Defaults to ``False``.
            masks (Optional[Tensor]): Validity or recurrent-boundary indicators. Zero entries
                suppress padded transitions or reset the corresponding hidden state. Defaults to
                ``None``.
            agent_id (Optional[int]): Zero-based index identifying the selected agent or player.
                Defaults to ``None``.
            hidden_states (Optional[Tensor]): Recurrent state at the beginning of the step or
                chunk. The controller supplies batch/agent axes and the network uses hidden_dim
                features. Defaults to ``None``.
            boundaries: GRU segment endpoints shared across evaluations of these
                masks. Omitted during ordinary single-step rollout collection.

        Returns:
            Tensor: Per-agent action outputs of shape (batch, agents, actions), with an
                additional time axis for sequence inference. Outputs are Q values, logits, or
                probabilities according to agent_output_type.
        """

        if batch_inf is True:
            epi_len = t if batch_inf else 1

        agent_inputs = self._build_inputs(ep_batch, t, batch_inf, agent_id)

        if batch_inf is False:
            avail_actions = ep_batch["avail_actions"][:, t, agent_id].unsqueeze(2)
        else:
            avail_actions = ep_batch["avail_actions"][:, :t, agent_id].unsqueeze(2)

        # Create masks
        if masks is None:
            if batch_inf is False:
                masks = 1 - ep_batch["terminated"][:, t]
                assert len(masks.shape) == 2 and masks.shape[1] == 1, f"masks: {masks}"
                masks = masks.repeat(1, self.n_agents).view(-1, 1)
            else:
                raise NotImplementedError

        if batch_inf is False:
            masks = masks.reshape(-1, 1)

        # Get hidden states
        # Training can supply the state saved at a chunk boundary. Reusing the live
        # rollout state here would mix histories from unrelated recurrent chunks.
        if hidden_states is None:
            hidden_states = self.hidden_states

        agent_outs, self.hidden_states = self.agent(
            agent_inputs, hidden_states, masks, boundaries=boundaries
        )

        # Softmax the agent outputs if they're policy logits
        if self.agent_output_type == "pi_logits":
            if batch_inf:
                avail_actions = avail_actions.transpose(1, 2)
            agent_outs = legal_policy(agent_outs, avail_actions, self.args.mask_before_softmax)

        if batch_inf is False:
            return agent_outs.view(ep_batch["batch_size"], self.n_agents, -1)
        else:
            return agent_outs.view(
                ep_batch["batch_size"], self.n_agents, epi_len, -1
            ).transpose(1, 2)

    def init_hidden(self, batch_size: int) -> None:
        """Ask the learner to initialize all per-agent actor and critic recurrent states.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """
        self.learner.init_hidden(batch_size)
        return

    def _build_inputs(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        batch_inf: bool,
        agent_id: Optional[int],
    ) -> Union[Tensor, List[Union[Tensor, IndexedFrames, List[Any]]]]:
        """Select agent_id when provided and assemble one-step or time-sequence actor inputs.

        Sequence features are arranged as [batch * agents, time, features]; previous actions are
        shifted one step with zeros at the initial timestep.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            batch_inf (bool): Whether to evaluate an episode sequence in one call instead of a
                single timestep.
            agent_id: Zero-based index of the selected agent, or None for all slots.

        Returns:
            Vector inputs or a pair of dense or indexed frames and optional identity
            features. Indexed training rows already select this policy's observations.
            Full episode evaluation keeps the batch and time axes until the GRU.
        """
        bs = batch["batch_size"]
        if self.args.obs_agent_id:
            # The policy ID stays fixed even in a minibatch with a single agent slot.
            device = batch["actions_onehot"].device
            identity = th.eye(self.args.n_agents, device=device)[self.policy_id]

        if isinstance(batch["obs"], IndexedFrames):
            # HAPPO disables last-action inputs. The prepared coordinates already
            # match the flattened time-major rows, including recurrent padding.
            return [batch["obs"], identity.expand(bs, -1) if self.args.obs_agent_id else []]

        # Keep only the values corresponding to agent_id
        if agent_id is not None:
            batch_obs = batch["obs"][:, :, agent_id].unsqueeze(2)
            batch_actions_onehot = batch["actions_onehot"][:, :, agent_id].unsqueeze(2)
        else:
            batch_obs = batch["obs"]
            batch_actions_onehot = batch["actions_onehot"]

        if batch_inf is False:
            inputs = [batch_obs[:, t]]

            if self.args.obs_last_action:
                if t == 0:
                    inputs.append(th.zeros_like(batch_actions_onehot[:, t]))
                else:
                    inputs.append(batch_actions_onehot[:, t - 1])
            if self.args.obs_agent_id:
                inputs.append(identity.view(1, 1, -1).expand(bs, 1, -1))

            if self.is_image is False:
                inputs = th.cat([x.reshape(bs * self.n_agents, -1) for x in inputs], dim=1)
            else:
                img_ch, img_h, img_w = inputs[0].shape[2:]
                inputs = [
                    inputs[0].reshape(bs * self.n_agents, img_ch, img_h, img_w),
                    []
                    if len(inputs) == 1
                    else th.cat([x.reshape(bs * self.n_agents, -1) for x in inputs[1:]], dim=1),
                ]
        else:
            inputs = [batch_obs[:, :t]]

            if self.args.obs_last_action:
                last_actions = th.zeros_like(batch_actions_onehot[:, :t])
                last_actions[:, 1:] = batch_actions_onehot[:, : t - 1]
                inputs.append(last_actions)
            if self.args.obs_agent_id:
                inputs.append(identity.view(1, 1, 1, -1).expand(bs, t, 1, -1))

            if self.is_image:
                # Keep the sequence axis: each agent's CNN features feed its own recurrent history.
                if self.agent.cnn.microbatch and self.n_agents == 1:
                    # The bootstrap observation creates a gap between episodes.
                    # Flattening this view would copy every selected frame. Supply
                    # row coordinates into the single-agent view for both ratio passes.
                    rows = th.arange(bs * t, device=batch_obs.device).view(bs, t)
                    positions = th.stack((rows // t, rows % t, th.zeros_like(rows)), dim=-1)
                    images = IndexedFrames(batch_obs, positions)
                else:
                    images = (
                        inputs[0]
                        .transpose(1, 2)
                        .reshape(bs * self.n_agents, t, *inputs[0].shape[-3:])
                    )
                extras = (
                    []
                    if len(inputs) == 1
                    else th.cat(
                        [
                            x.transpose(1, 2).reshape(bs * self.n_agents, t, -1)
                            for x in inputs[1:]
                        ],
                        dim=-1,
                    )
                )
                inputs = [images, extras]
            else:
                inputs = th.cat(
                    [x.transpose(1, 2).reshape(bs * self.n_agents, t, -1) for x in inputs],
                    dim=2,
                )

        return inputs

    def get_hidden_states(self) -> Dict[str, Tensor]:
        """Return the learner's collection of actor and critic states for replay storage.

        Returns:
            Dict[str, Tensor]: Actor and critic recurrent states keyed by their rollout-buffer
                field names.
        """
        return self.learner.get_hidden_states()
