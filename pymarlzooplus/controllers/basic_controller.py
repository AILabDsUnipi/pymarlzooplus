from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Sequence, Tuple, Union

import torch as th

from pymarlzooplus.components.action_selection.selectors import (
    REGISTRY as action_REGISTRY,
)
from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController


# This multi-agent controller shares parameters between agents
class basicController:
    """Shared-parameter controller linking EpisodeBatch observations, agents, and action selectors.

    The runner calls select_actions during collection; learners call forward or evaluate_actions
    on stored batches. Controller state belongs to the current rollout or recurrent unroll and
    must be initialized at its start.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents. Accepted for interface compatibility; this
            implementation does not read it directly.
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
                number of cooperating agents. Accepted for interface compatibility; this
                implementation does not read it directly.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        assert args.agent_output_type in ("q", "pi_logits"), (
            "agent_output_type must be q or pi_logits"
        )
        if args.agent_output_type == "q":
            assert args.action_selector == "epsilon_greedy", (
                "Q-values require action_selector='epsilon_greedy'"
            )
        else:
            assert args.action_selector in ("soft_policies", "multinomial"), (
                "Policy logits require a policy action selector"
            )
        self.n_agents = args.n_agents
        self.args = args
        self.is_image = False  # Image input
        input_shape = self._get_input_shape(scheme)
        self._build_agents(input_shape)
        self.agent_output_type = args.agent_output_type
        self.action_selector = action_REGISTRY[args.action_selector](args)
        self.algo_name = args.name
        self.scheme = scheme

        self.hidden_states = None
        self.learner = None
        self.critic = None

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

        # Just for compatibility
        extra_returns = {}

        avail_actions = ep_batch["avail_actions"][:, t_ep]

        agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode)

        # Only select actions for the selected batch elements in bs
        chosen_actions = self.action_selector.select_action(
            agent_outputs[bs], avail_actions[bs], t_env, test_mode=test_mode
        )

        return chosen_actions, extra_returns

    def forward(self, ep_batch: EpisodeBatch, t: int, test_mode: bool = False) -> Tensor:
        """Evaluate one timestep and retain the next recurrent state.

        Return [batch, agents, actions] outputs. For pi_logits agents, availability masking and
        softmax produce policy probabilities; value-based agents return action values.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``. Accepted for interface
                compatibility; this implementation does not read it directly.

        Returns:
            Tensor: Per-agent action outputs of shape (batch, agents, actions), with an
                additional time axis for sequence inference. Outputs are Q values, logits, or
                probabilities according to agent_output_type.
        """

        agent_inputs = self._build_inputs(ep_batch, t)
        avail_actions = ep_batch["avail_actions"][:, t]

        # The controller owns recurrent state across rollout steps. Learners reset it
        # before each replay unroll so unrelated episodes cannot share a history.
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)

        # Softmax the agent outputs if they're policy logits
        if self.agent_output_type == "pi_logits":
            # Mask logits before normalization so unavailable actions receive negligible
            # probability; value-based action masking is handled by the selector.
            if self.args.mask_before_softmax is True:
                # Make the logits for unavailable actions very negative to minimise their effect on the softmax
                reshaped_avail_actions = avail_actions.reshape(
                    ep_batch.batch_size * self.n_agents, -1
                )
                agent_outs[reshaped_avail_actions == 0] = -1e10

            agent_outs = th.nn.functional.softmax(agent_outs, dim=-1)
        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def init_hidden(self, batch_size: int) -> None:
        """Initialize recurrent state for a new batch of episodes before stepping through time.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """
        if self.args.agent == "rnn":
            self.hidden_states = (
                self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)
            )  # bav
        elif self.args.agent == "rnn_ns":
            self.hidden_states = (
                self.agent.init_hidden().unsqueeze(0).expand(batch_size, -1, -1)
            )
        else:
            raise ValueError(f"self.args.agent: {self.args.agent}")

    def parameters(self) -> Iterable[Tensor]:
        """Return agent parameters optimized by the learner.

        Returns:
            Iterable[Tensor]: Trainable parameters owned by the corresponding policy networks,
                in optimizer iteration order.
        """
        return self.agent.parameters()

    def load_state(
        self, other_mac: Union[basicController, nonSharedController, maddpgController]
    ) -> None:
        """Copy agent weights from another controller, as required by target-network updates.

        Args:
            other_mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.agent.load_state_dict(other_mac.agent.state_dict())

    def cuda(self) -> None:
        """Move the controller's agent network to CUDA.

        Returns:
            None: No value is returned.
        """
        self.agent.cuda()

    def to(self, *args: Any, **kwargs: Any) -> None:
        """Forward device and dtype conversion arguments to the agent network.

        Args:
            args (Any): Additional positional arguments forwarded to the wrapped implementation.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: No value is returned.
        """
        self.agent.to(*args, **kwargs)

    def save_models(self, path: str) -> None:
        """Write the agent state dictionary to agent.th in the checkpoint directory.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        th.save(self.agent.state_dict(), "{}/agent.th".format(path))

    def load_models(self, path: str) -> None:
        """Restore agent weights from agent.th, initially mapping tensors to CPU storage.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.agent.load_state_dict(
            th.load("{}/agent.th".format(path), map_location=lambda storage, loc: storage)
        )

    def _build_agents(self, input_shape: Union[int, Tuple[Any, ...]]) -> None:
        """Instantiate the configured agent class with the assembled observation input shape.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.

        Returns:
            None: No value is returned.
        """
        self.agent = agent_REGISTRY[self.args.agent](input_shape, self.args)

    def _build_inputs(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], t: int
    ) -> Union[Tensor, List[Union[Tensor, List[Any]]]]:
        """Assemble per-agent inputs at episode timestep t.

        Optional previous actions are zero at t=0; optional agent IDs distinguish agents sharing
        parameters. Vector observations are concatenated with these features, while
        image-capable paths retain a separate image tensor.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Episode fields or prepared on-policy
                minibatch, including the batch_size and max_seq_length metadata required by the
                input builder.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.

        Returns:
            Union[Tensor, List[Union[Tensor, List[Any]]]]: Concatenated observation,
                previous-action, and identity features; image paths return image tensors and a
                separate auxiliary-feature tensor or empty list. Leading dimensions follow the
                rollout or sequence-inference mode.
        """

        # Assumes homogenous agents.
        # Other MACs might want to, e.g., delegate building inputs to each agent
        bs = batch["batch_size"]

        inputs = [batch["obs"][:, t]]

        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])
        if self.args.obs_agent_id:
            inputs.append(
                th.eye(self.n_agents, device=batch["device"]).unsqueeze(0).expand(bs, -1, -1)
            )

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

        return inputs

    def _get_input_shape(
        self, scheme: Dict[str, Dict[str, Any]]
    ) -> Union[int, Tuple[Any, ...]]:
        """Compute the agent input specification from observations and optional previous actions
        and IDs.

        Vector inputs use a single feature count. Image inputs retain their spatial shape and a
        separate count for additional vector features.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            Union[int, Tuple[Any, ...]]: Flat feature width, or an image-shape tuple accompanied
                by the number of auxiliary scalar features.
        """
        input_shape = scheme["obs"]["vshape"]
        if isinstance(input_shape, int):  # vector input
            if self.args.obs_last_action:
                input_shape += scheme["actions_onehot"]["vshape"][0]
            if self.args.obs_agent_id:
                input_shape += self.n_agents
        elif isinstance(input_shape, tuple):  # image input
            self.is_image = True
            input_shape = [input_shape, 0]
            if self.args.obs_last_action:
                input_shape[1] += scheme["actions_onehot"]["vshape"][0]
            if self.args.obs_agent_id:
                input_shape[1] += self.n_agents
            input_shape = tuple(input_shape)  # list to tuple

        return input_shape
