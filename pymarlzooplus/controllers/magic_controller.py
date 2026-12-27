from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import torch as th

from pymarlzooplus.components.action_selection.selectors import legal_policy
from pymarlzooplus.controllers.basic_controller import basicController
from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames
from pymarlzooplus.utils.runtime.config_utils import validate_magic_config

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class magicController(basicController):
    """MAGIC controller carrying LSTM state and communication features for the critic.

    In original mode, training rollouts retain differentiable policy and value outputs until
    the next on-policy update. Only indices and any detached Gumbel draws enter replay.
    In replay_noise mode the learner reconstructs both rounds, including deterministic
    complete graphs, with the same recurrent gradient boundaries.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.

    Attributes:
        graph_reuse_mode: How to preserve communication decisions across the update.
        detach_gap: Steps between LSTM gradient boundaries. Zero keeps the full history.
        critic: Value head shared with the learner for original-mode collection.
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

        Raises:
            AssertionError: Invalid selector, policy output, critic, interval or graph mode.
        """
        assert args.agent_output_type == "pi_logits", (
            "MAGIC requires agent_output_type='pi_logits'"
        )
        validate_magic_config(args)
        # The shared controller enforces soft_policies for all policy logits.
        super().__init__(scheme, groups, args)
        self.graph_reuse_mode: str = args.graph_reuse_mode
        self.detach_gap: int = args.detach_gap
        self._rollout_outputs: List[Tensor] = []
        self._output_base: int = 1  # Zero marks padding and restored transitions.
        self._output_rows: int = 0

    @th.no_grad()
    def select_actions(
        self,
        ep_batch: EpisodeBatch,
        t_ep: int,
        t_env: int,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        test_mode: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Sample the required communication links and select actions for active rows.

        The authors' trainer keeps the policy and value computations that produced
        the rollout. Both PyMARL runners normally disable gradients, so original mode
        enables them just for those computations. Sampling and batch writes remain
        detached. Evaluation never retains a graph or replaces pending training data.

        Args:
            ep_batch: Rollout owning the per-episode graph noise.
            t_ep: Current observation index.
            t_env: Environment step for the action selector.
            bs: Rows still collecting actions.
            test_mode: Whether to use the evaluation action selector.

        Returns:
            Tuple: Selected action indices and an empty runner metadata dictionary.
                Live outputs stay on the model device until the learner consumes them.
        """
        if self.args.communication_graph_mode != "complete":
            # The replay field has one scheduler axis entry per distinct draw.
            # If X is unit exponential then -log(X) is a standard Gumbel.
            noise = ep_batch["magic_noise"][:, t_ep]
            selected = noise[bs]
            noise[bs] = selected.new_empty(selected.shape).exponential_().log_().neg_()
        if test_mode or self.graph_reuse_mode == "replay_noise":
            return super().select_actions(ep_batch, t_ep, t_env, bs=bs, test_mode=test_mode)

        with th.enable_grad():
            policy, features = self.forward(ep_batch, t_ep, return_critic_inputs=True)
            values = self.critic(*features)
            self._rollout_outputs.append(th.cat((policy, values), dim=-1))

        # A minibatch can combine collections or reorder workers. Each live row
        # has a unique positive index that travels with its transition in memory.
        indices = ep_batch["magic_output_index"][:, t_ep, 0]
        rows = th.arange(ep_batch.batch_size, device=indices.device)
        indices[bs] = rows[bs] + self._output_base + self._output_rows
        self._output_rows += ep_batch.batch_size

        actions = self.action_selector.select_action(
            policy[bs], ep_batch["avail_actions"][bs, t_ep], t_env, test_mode=False
        )
        return actions, {}

    def clear_rollout_outputs(self) -> None:
        """Release references to collected graphs, including the recurrent state.

        Returns:
            None: Invalidates all rows of the previous policy, including any rows
                omitted from the sampled batch. The next rollout starts fresh.
        """
        self._output_base += self._output_rows
        self._rollout_outputs = []
        self._output_rows = 0
        self.hidden_states = None

    def take_rollout_outputs(
        self, batch: EpisodeBatch, mask: Tensor
    ) -> Optional[Tuple[Tensor, Tensor]]:
        """Consume the live outputs in the order of the learner's sampled transitions.

        Graphs cannot survive a replay checkpoint. If a valid transition predates
        this collection, reconstruct the batch from observations and any saved draws. Padding
        and final observation-only slots never require a live index.

        Args:
            batch: Sampled episodes, possibly sliced or shuffled by the replay buffer.
            mask: Valid transitions of shape (batch, time, 1) on the learner device.

        Returns:
            Policy probabilities (batch, time, agents, actions) and values (batch,
            time, agents) with gradients, or None when a fresh forward pass is needed.
        """
        if not self._rollout_outputs:
            return None
        indices = batch["magic_output_index"][:, :-1, 0] - self._output_base
        outputs, count = self._rollout_outputs, self._output_rows
        self.clear_rollout_outputs()
        valid = mask.squeeze(-1).bool()
        if (valid & ((indices < 0) | (indices >= count))).any():
            return None

        # Inactive workers have no recorded index. The loss masks those entries.
        selected = th.cat(outputs, dim=0)[indices.masked_fill(~valid, 0)]
        return selected[..., :-1], selected[..., -1]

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
        if self.is_image and th.is_grad_enabled() and self.graph_reuse_mode == "original":
            # The runner keeps writing to this rollout after we save the live
            # graph. Even checkpointed convolutions must recompute from a private
            # snapshot. The indexed view here contains just the current step.
            # replay_noise rebuilds the graph later from a stable training batch.
            frames, extras = agent_inputs
            if isinstance(frames, IndexedFrames):
                frames = IndexedFrames(frames.pixels.clone(), frames.indices)
            else:
                frames = frames.clone()
            agent_inputs = [frames, extras]
        avail_actions = ep_batch["avail_actions"][:, t]

        graph_noise = None
        if self.args.communication_graph_mode != "complete":
            graph_noise = ep_batch["magic_noise"][:, t]
        agent_outs, next_state, critic_inputs = self.agent(
            agent_inputs,
            self.hidden_states,
            graph_noise,
        )

        # Match Trainer.get_episode in CORE-Robotics-Lab/MAGIC. With a gap of
        # 10, t=9 finishes the first segment. Preserve h and c numerically for
        # t=10 while cutting both paths back into steps 0..9. The current policy
        # and critic still need the attached h, so never detach it in place.
        # Both live collection and reconstruction call this method with the
        # episode-relative timestep. Evaluation cannot shift the next boundary.
        if self.detach_gap and (t + 1) % self.detach_gap == 0:
            hidden, cell = next_state
            self.hidden_states = (hidden.detach(), cell.detach())
        else:
            self.hidden_states = next_state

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
