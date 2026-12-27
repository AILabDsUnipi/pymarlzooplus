from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, Sequence, Tuple, Union

import numpy as np
import torch as th

from pymarlzooplus.components.data_processing.agent_inputs import agent_frames
from pymarlzooplus.controllers.basic_controller import basicController
from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY
from pymarlzooplus.modules.agents.rnn_ices_agent import icesRnnAgent
from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames
from pymarlzooplus.utils.runtime.config_utils import validate_ices_intrinsic_schedule
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.components.data_processing.agent_inputs import AgentInputs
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
        """Validate intrinsic action mixing before building either recurrent network.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None. Stores the validated schedule for training rollouts.

        Raises:
            AssertionError: The intrinsic probabilities, action selector, agent
                output type or epsilon schedule are invalid.
        """
        validate_ices_intrinsic_schedule(args)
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

        Both recurrent states advance on each call. Evaluation disables intrinsic
        exploration and restores both networks' previous training modes. Neither
        runner consumes ICES diagnostics, so collection avoids reducing action
        scores and synchronizing the GPU to extract Python scalars.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t_ep (int): Zero-based timestep within the current episode.
            t_env (int): Total environment interactions used by both exploration schedules.
            bs (Union[int, slice, Sequence[int], ndarray, Tensor]): Index, contiguous slice, or
                explicit index collection selecting batch/time entries. Defaults to
                ``slice(None)``.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Dict[str, Any]]: Action indices of shape (selected_batch, agents)
                and an empty rollout metadata dictionary in both modes.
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
        else:
            # Decay toward zero over t_max and hold at the floor once reached.
            # Epsilon-random actions can still override the resulting choice,
            # so the probability of using the intrinsic policy is (1 - epsilon) * int_ratio.
            int_ratio = self.int_ratio * (1.0 - t_env / self.t_max)
            int_ratio = max(int_ratio, self.int_finish)

        chosen_actions = self.action_selector.select_action(
            qvals[bs],
            avail_actions[bs],
            t_env,
            test_mode=test_mode,
            int_agent_inputs=int_qvals[bs],
            int_ratio=int_ratio,
        )
        return chosen_actions, {}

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

    def _build_int_inputs(self, batch: EpisodeBatch, t: int) -> AgentInputs:
        """Build local and joint inputs for the intrinsic actor and critic.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t: Observation timestep within each episode.

        Returns:
            Vector features or [local frames, state frames, extras]. Local inputs
            retain (batch, agents) axes. Each state image is encoded once per
            environment at this step before its features are shared across agents.
        """
        if self.is_image:
            images, extras = super()._build_inputs(batch, t)
            # Restore the agent axis without gathering flattened observation rows.
            # State images may have a different count or storage from local images.
            shape = (batch.batch_size, self.n_agents)
            if isinstance(images, IndexedFrames):
                images = IndexedFrames(images.pixels, images.indices.view(*shape, 3))
            else:
                images = images.reshape(*shape, *images.shape[-3:])
            state = batch["state"][:, t]
            states = agent_frames(
                state.unsqueeze(1),
                state.shape[:2],
                self.args.cnn_microbatch_size,
            )
            if len(extras) > 0:
                extras = extras.reshape(batch.batch_size, self.n_agents, -1)
            return [images, states, extras]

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

    def _build_inputs(self, batch: EpisodeBatch, t: int) -> AgentInputs:
        """Assemble per-agent inputs at episode timestep t.

        At the first step, previous-action features are zero. Optional agent IDs
        distinguish agents sharing parameters. Images stay separate from these
        scalar features until the policy CNN encodes the frames.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t: Observation timestep within each episode.

        Returns:
            Vector features or a list of dense or indexed images and optional
            extras, with one row per episode and agent.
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
