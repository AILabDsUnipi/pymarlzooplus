from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np
import torch as th

from pymarlzooplus.controllers.basic_controller import basicController
from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY
from pymarlzooplus.modules.agents.rnn_ices_agent import icesRnnAgent
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController


# This multi-agent controller shares parameters between agents
class icesController(basicController):
    """ICES controller maintaining separate extrinsic and intrinsic recurrent action-value
    networks.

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
        super(icesController, self).__init__(scheme, groups, args)

        self.t_max = args.t_max
        self.int_ratio = args.intrinsic_action_prob_start
        self.int_finish = args.intrinsic_action_prob_finish

    def select_actions(
        self,
        ep_batch: EpisodeBatch,
        t_ep: int,
        t_env: int,
        bs: Union[int, slice, Sequence[int], ndarray, Tensor] = slice(None),
        test_mode: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Mix extrinsic action selection with the scheduled intrinsic exploration policy.

        Evaluation sets the intrinsic mixing ratio to zero and restores both
        networks' previous training modes before returning. Training diagnostics
        include intrinsic entropy and the current mixing ratio.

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
        # Only select actions for the selected batch elements in bs
        avail_actions = ep_batch["avail_actions"][:, t_ep]
        # The evaluation runner uses the live networks. Both forward methods
        # switch to eval mode, even during replay warm-up before the first update.
        if test_mode:
            previous_modes = self.agent.training, self.int_agent.training
        try:
            qvals = self.forward(ep_batch, t_ep, test_mode=test_mode)
            int_qvals = self.int_forward(ep_batch, t_ep, test_mode=test_mode)
        finally:
            if test_mode:
                self.agent.train(previous_modes[0])
                self.int_agent.train(previous_modes[1])

        if test_mode:
            # Evaluation disables the learned intrinsic exploration mixture; the
            # action selector still applies its own configured evaluation behavior.
            int_ratio = 0.0
            log_info = {}
        else:
            int_ratio = self.int_ratio * (1.0 - t_env / self.t_max)
            int_ratio = max(int_ratio, self.int_finish)

        chosen_actions, int_entropy = self.action_selector.select_action(
            qvals[bs],
            avail_actions[bs],
            t_env,
            test_mode=test_mode,
            int_agent_inputs=int_qvals[bs],
            int_ratio=int_ratio,
        )
        if not test_mode:
            log_info = {
                "ext_value_estimation_m": qvals.detach().mean().item(),
                "ext_value_estimation_v": qvals.detach().var().item(),
                "int_entropy": int_entropy.detach().mean().item(),
                "int_ratio": int_ratio,
            }
        return chosen_actions, log_info

    def forward(self, ep_batch: EpisodeBatch, t: int, test_mode: bool = False) -> Tensor:
        """Return extrinsic action values [batch, agents, actions] and retain extrinsic recurrent
        state.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.

        Returns:
            Tensor: Per-agent action outputs of shape (batch, agents, actions), with an
                additional time axis for sequence inference. Outputs are Q values, logits, or
                probabilities according to agent_output_type.
        """
        if test_mode:
            self.agent.eval()

        agent_inputs = self._build_inputs(ep_batch, t)
        if not self.is_image:
            agent_inputs = agent_inputs.reshape(ep_batch.batch_size * self.n_agents, -1)
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)
        self.hidden_states = self.hidden_states.reshape(ep_batch.batch_size, self.n_agents, -1)

        return agent_outs.reshape(ep_batch.batch_size, self.n_agents, -1)

    def int_forward(self, ep_batch: EpisodeBatch, t: int, test_mode: bool = False) -> Tensor:
        """Return intrinsic action values [batch, agents, actions] using a separate recurrent
        state.

        Intrinsic inputs additionally contain the global state for the exploration policy.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.

        Returns:
            Tensor: Per-agent action outputs of shape (batch, agents, actions), with an
                additional time axis for sequence inference. Outputs are Q values, logits, or
                probabilities according to agent_output_type.
        """
        if test_mode:
            self.int_agent.eval()

        agent_inputs = self._build_int_inputs(ep_batch, t)
        if not self.is_image:
            agent_inputs = agent_inputs.reshape(ep_batch.batch_size * self.n_agents, -1)
        int_agent_outs, self.int_hidden_states = self.int_agent(
            agent_inputs, self.int_hidden_states
        )
        self.int_hidden_states = self.int_hidden_states.reshape(
            ep_batch.batch_size, self.n_agents, -1
        )

        return int_agent_outs.reshape(ep_batch.batch_size, self.n_agents, -1)

    def init_hidden(self, batch_size: int) -> None:
        """Initialize recurrent state for a new batch of episodes before stepping through time.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """
        self.hidden_states = self.agent.init_hidden()
        self.int_hidden_states = self.int_agent.init_hidden()
        if self.hidden_states is not None:
            self.hidden_states = self.hidden_states.unsqueeze(0).expand(
                batch_size, self.n_agents, -1
            )  # bav
        if self.int_hidden_states is not None:
            self.int_hidden_states = self.int_hidden_states.unsqueeze(0).expand(
                batch_size, self.n_agents, -1
            )  # bav

    def int_parameters(self) -> Iterable[Tensor]:
        """Return only the intrinsic agent parameters for its separate optimizer.

        Returns:
            Iterable[Tensor]: Trainable parameters owned by the corresponding policy networks,
                in optimizer iteration order.
        """
        return self.int_agent.parameters()

    def load_state(
        self, other_mac: Union[basicController, nonSharedController, maddpgController]
    ) -> None:
        """Copy both extrinsic and intrinsic agent weights from another ICES controller.

        Args:
            other_mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.agent.load_state_dict(other_mac.agent.state_dict())
        self.int_agent.load_state_dict(other_mac.int_agent.state_dict())

    def cuda(self) -> None:
        """Move both extrinsic and intrinsic agents to CUDA.

        Returns:
            None: No value is returned.
        """
        to_cuda(self.agent)
        to_cuda(self.int_agent)

    def save_models(self, path: str) -> None:
        """Save the extrinsic and intrinsic state dictionaries as agent.th and int_agent.th.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        th.save(self.agent.state_dict(), "{}/agent.th".format(path))
        th.save(self.int_agent.state_dict(), "{}/int_agent.th".format(path))

    def load_models(self, path: str) -> None:
        """Restore both extrinsic and intrinsic agent state dictionaries from the checkpoint.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.agent.load_state_dict(
            th.load("{}/agent.th".format(path), map_location=lambda storage, loc: storage)
        )
        self.int_agent.load_state_dict(
            th.load(
                "{}/int_agent.th".format(path),
                map_location=lambda storage, loc: storage,
            )
        )

    def _build_agents(self, input_shape: Union[int, Tuple[Any, ...]]) -> None:
        """Build extrinsic and intrinsic agents; append global-state features to the intrinsic
        input width.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.

        Returns:
            None: No value is returned.
        """
        self.agent = agent_REGISTRY[self.args.agent](input_shape, self.args)
        if self.is_image:
            self.int_agent = icesRnnAgent(input_shape, self.args)
        else:
            self.int_agent = agent_REGISTRY[self.args.agent](
                input_shape + int(np.prod(self.args.state_shape)), self.args
            )

    def _build_int_inputs(
        self, batch: EpisodeBatch, t: int
    ) -> Union[Tensor, List[Union[Tensor, List[Any]]]]:
        """Concatenate local observations, repeated global state, and optional previous actions and
        IDs.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.

        Returns:
            Union[Tensor, List[Union[Tensor, List[Any]]]]: Concatenated observation,
                previous-action, and identity features; image paths return image tensors and a
                separate auxiliary-feature tensor or empty list. Leading dimensions follow the
                rollout or sequence-inference mode.
        """
        if self.is_image:
            images, extras = super()._build_inputs(batch, t)
            images = images.reshape(batch.batch_size, self.n_agents, *images.shape[-3:])
            if len(extras) > 0:
                extras = extras.reshape(batch.batch_size, self.n_agents, -1)
            return [images, batch["state"][:, t], extras]

        # Assumes homogenous agents with flat observations.
        # Other MACs might want to e.g. delegate building inputs to each agent
        bs = batch.batch_size
        inputs = []
        inputs.append(batch["obs"][:, t])  # b1av
        inputs.append(batch["state"][:, t][:, None, :].expand(-1, self.n_agents, -1))
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])
        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1)
            )

        inputs = th.cat([x.reshape(bs, self.n_agents, -1) for x in inputs], dim=-1)
        return inputs

    def _build_inputs(
        self, batch: EpisodeBatch, t: int
    ) -> Union[Tensor, List[Union[Tensor, List[Any]]]]:
        """Assemble per-agent inputs at episode timestep t.

        Optional previous actions are zero at t=0; optional agent IDs distinguish agents sharing
        parameters. Vector observations are concatenated with these features, while
        image-capable paths retain a separate image tensor.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.

        Returns:
            Union[Tensor, List[Union[Tensor, List[Any]]]]: Concatenated observation,
                previous-action, and identity features; image paths return image tensors and a
                separate auxiliary-feature tensor or empty list. Leading dimensions follow the
                rollout or sequence-inference mode.
        """

        if self.is_image:
            return super()._build_inputs(batch, t)

        bs = batch.batch_size
        inputs = []

        # 1. Append raw observations
        inputs.append(batch["obs"][:, t])

        # 2. Append agent actions history
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])

        # 3. Append Agent ID
        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1)
            )

        inputs = th.cat([x.reshape(bs, self.n_agents, -1) for x in inputs], dim=-1)
        return inputs
