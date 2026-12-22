from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch as th

from pymarlzooplus.components.action_selection.coma import ComaExploration
from pymarlzooplus.components.action_selection.selectors import (
    REGISTRY as action_REGISTRY,
    legal_policy,
)
from pymarlzooplus.components.data_processing.agent_inputs import (
    agent_input_shape,
    build_agent_inputs,
)
from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY
from pymarlzooplus.utils.torch_utils import to_cuda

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
            None. Initializes the controller and any COMA exploration clock.

        Raises:
            AssertionError: The output type, selector or COMA schedule is incompatible.
        """
        assert args.agent_output_type in ("q", "pi_logits"), (
            "agent_output_type must be q or pi_logits"
        )
        if args.agent_output_type == "q":
            assert args.action_selector == "epsilon_greedy", (
                "Q-values require action_selector='epsilon_greedy'"
            )
        else:
            assert args.action_selector == "soft_policies", (
                "Policy logits require action_selector='soft_policies'"
            )
        self.n_agents = args.n_agents
        self.args = args
        self.is_image = False  # Image input
        input_shape = self._get_input_shape(scheme)
        self._build_agents(input_shape)
        self.agent_output_type = args.agent_output_type
        self.action_selector = action_REGISTRY[args.action_selector](args)
        self.coma_exploration: Optional[ComaExploration] = (
            ComaExploration(args) if args.learner == "coma_learner" else None
        )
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

        COMA records each episode's mixing weight before the first training action.
        EOI auxiliary training stores each active agent's Q-vector before selection.
        Evaluation leaves the schedule and any stored training weights unchanged.
        Other selectors use t_env for their own exploration schedules.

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

        if self.coma_exploration is not None and not test_mode and t_ep == 0:
            self.action_selector.epsilon = self.coma_exploration.record(
                ep_batch["coma_epsilon"], t_env
            )
        agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode)
        if not test_mode and "eoi_q_values" in ep_batch.scheme:
            ep_batch["eoi_q_values"][bs, t_ep] = agent_outputs[bs].detach()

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
            test_mode (bool): Skip COMA's training mixture during evaluation.
                Training and learner unrolls use the recorded episode weights.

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
            agent_outs = legal_policy(agent_outs, avail_actions, self.args.mask_before_softmax)
            if self.coma_exploration is not None and not test_mode:
                agent_outs = self.coma_exploration.mix(
                    agent_outs, avail_actions, ep_batch["coma_epsilon"]
                )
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
            self.hidden_states = self.agent.init_hidden().unsqueeze(0).expand(batch_size, -1, -1)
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
        to_cuda(self.agent)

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
        return build_agent_inputs(
            batch,
            t,
            self.n_agents,
            last_action=self.args.obs_last_action,
            agent_id=self.args.obs_agent_id,
            is_image=self.is_image,
        )

    def _get_input_shape(self, scheme: Dict[str, Dict[str, Any]]) -> Union[int, Tuple[Any, ...]]:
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
        self.is_image = isinstance(scheme["obs"]["vshape"], tuple)
        return agent_input_shape(
            scheme,
            self.n_agents,
            last_action=self.args.obs_last_action,
            agent_id=self.args.obs_agent_id,
        )
