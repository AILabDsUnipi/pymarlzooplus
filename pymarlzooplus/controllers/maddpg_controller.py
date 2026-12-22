from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple, Type, Union

import torch as th
import torch.nn.functional as F

from pymarlzooplus.components.action_selection.selectors import masked_policy_logits
from pymarlzooplus.components.data_processing.agent_inputs import (
    agent_input_shape,
    build_agent_inputs,
)
from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY
from pymarlzooplus.utils.runtime.config_utils import validate_maddpg_target_action_mode
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController


class maddpgController:
    """Control shared or separate discrete MADDPG policies.

    The runner samples hard actions with select_actions. The learner uses forward for
    live actor logits and target_actions on a separate copy for critic bootstrapping.
    Each controller owns its hidden states and resets them at the start of an unroll.
    Only target_actions uses the configured target_action_mode.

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

        Raises:
            AssertionError: The policy output type or target action mode is unsupported.
        """
        assert args.agent_output_type == "pi_logits", (
            "MADDPG requires agent_output_type='pi_logits' for Gumbel-Softmax"
        )
        validate_maddpg_target_action_mode(args.target_action_mode)
        self._use_soft_targets: bool = args.target_action_mode == "gumbel_soft"
        self.n_agents = args.n_agents
        self.args = args
        self.is_image = False  # Image input
        input_shape = self._get_input_shape(scheme)
        self._build_agents(input_shape)
        self.agent_output_type = args.agent_output_type

        self.action_selector = None
        self.hidden_states = None

    def select_actions(
        self, ep_batch: EpisodeBatch, t_ep: int, t_env: int = 0, test_mode: bool = False
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Sample hard Gumbel-Softmax actions and return their indices with empty runner metadata.

        The current implementation uses this sampling path in both training and evaluation.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t_ep (int): Zero-based timestep within the current episode.
            t_env (int): Total environment interactions collected so far; used for schedules and
                logging rather than gradient-update counts. Defaults to ``0``. Accepted for
                interface compatibility; this implementation does not read it directly.
            test_mode (bool): Whether to use the configured evaluation policy instead of
                training-time exploration. Defaults to ``False``. Accepted for interface
                compatibility; this implementation does not read it directly.

        Returns:
            Tuple[Tensor, Dict[str, Any]]: Chosen action indices of shape (selected_batch,
                agents), possibly with a final singleton axis, and extra rollout fields or ICES
                diagnostics. On-policy fields include behavior log probabilities and value
                estimates.
        """

        # Just for compatibility
        extra_returns = {}

        # Only select actions for the selected batch elements in bs
        agent_outputs = self.forward(ep_batch, t_ep)
        chosen_actions = gumbel_softmax(agent_outputs, hard=True).argmax(dim=-1)
        return chosen_actions, extra_returns

    @th.no_grad()
    def target_actions(self, ep_batch: EpisodeBatch, t_ep: int) -> Tensor:
        """Advance the target policy and supply one next action per agent.

        The greedy rule follows EPyMARL and takes the first legal maximum without
        consuming randomness. OpenAI MADDPG's discrete SoftCategoricalPd.sample draws
        independent uniforms U and returns softmax(logits - log(-log(U))) at temperature
        one. The critic receives the entire sampled vector. Taking its argmax would
        instead produce a hard categorical action, as used for our live policies.

        Args:
            ep_batch: Episodes with per-agent availability masks and a final observation.
            t_ep: Successor timestep in the current target-policy unroll.

        Returns:
            Tensor: Detached (batch, agents, actions) vectors on the logits' device
                and dtype. Each legal row is one-hot or a soft sample summing to one.
        """
        logits = self.forward(ep_batch, t_ep)
        if not self._use_soft_targets:
            return onehot_from_logits(logits)

        samples = gumbel_softmax(logits, temperature=1.0, hard=False)
        # Forward masks illegal logits with a finite sentinel. If every action is
        # unavailable on a padded row, softmax would still assign it unit mass.
        return samples.masked_fill_(ep_batch["avail_actions"][:, t_ep] == 0, 0.0)

    def forward(self, ep_batch: EpisodeBatch, t: int) -> Tensor:
        """Return [batch, agents, actions] policy logits with unavailable actions set to a large
        negative value.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.

        Returns:
            Tensor: Per-agent action outputs of shape (batch, agents, actions), with an
                additional time axis for sequence inference. Outputs are Q values, logits, or
                probabilities according to agent_output_type.
        """
        agent_inputs = self._build_inputs(ep_batch, t)
        avail_actions = ep_batch["avail_actions"][:, t]
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)
        agent_outs = agent_outs.view(ep_batch.batch_size, self.n_agents, -1)
        return masked_policy_logits(agent_outs, avail_actions)

    def init_hidden(self, batch_size: int) -> None:
        """Initialize recurrent state for a new batch of episodes before stepping through time.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """
        self.hidden_states = (
            self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)
        )  # bav

    def init_hidden_one_agent(self, batch_size: int) -> None:
        """Initialize a single agent's recurrent state for the requested batch size.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None: No value is returned.
        """
        self.hidden_states = self.agent.init_hidden().unsqueeze(0).expand(batch_size, -1)  # bav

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
        # Assumes homogenous agents with flat observations.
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


def onehot_from_logits(logits: Tensor, eps: float = 0.0) -> Tensor:
    """Choose one action per row, breaking ties at the first maximal logit.

    Args:
        logits (Tensor): Per-action scores with the action axis last; controller selection
            usually uses shape (batch, agents, actions).
        eps (float): Small numerical stabilizer or exploration probability, as used in the
            expression below. Defaults to ``0.0``. Accepted for interface compatibility;
            this implementation does not read it directly.

    Returns:
        Tensor: Floating one-hot actions with the shape and device of the logits.
    """
    return th.zeros_like(logits).scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)


def sample_gumbel(
    shape: Tuple[int, ...],
    eps: float = 1e-20,
    tens_type: Type[Tensor] = th.FloatTensor,
    *,
    like: Optional[Tensor] = None,
) -> Tensor:
    """Draw independent Gumbel noise directly on the requested device.

    Args:
        shape: Dimensions of the noise tensor.
        eps: Stabilizer for the nested logarithms.
        tens_type: Constructor for standalone samples when no reference is supplied.
        like: Reference logits. Use their device and floating point dtype.

    Returns:
        Tensor: Detached samples from Gumbel(0, 1).
    """
    noise = tens_type(*shape) if like is None else like.new_empty(shape)
    # The stabilizer underflows in float16. Transform the uniform draws in float32.
    uniform = noise.uniform_()
    if noise.dtype == th.float16:
        uniform = uniform.float()
    return (-th.log(-th.log(uniform + eps) + eps)).to(noise.dtype)


# modified for PyTorch from https://github.com/ericjang/gumbel-softmax/blob/master/Categorical%20VAE.ipynb
def gumbel_softmax_sample(logits: Tensor, temperature: float) -> Tensor:
    """Draw a sample from the Gumbel-Softmax distribution

    Args:
        logits (Tensor): Per-action scores with the action axis last; controller selection
            usually uses shape (batch, agents, actions).
        temperature (float): Positive softmax temperature; lower values produce sharper
            categorical samples.

    Returns:
        Tensor: Draw a sample from the Gumbel-Softmax distribution
    """
    y = logits + sample_gumbel(logits.shape, like=logits)
    return F.softmax(y / temperature, dim=-1)


# modified for PyTorch from https://github.com/ericjang/gumbel-softmax/blob/master/Categorical%20VAE.ipynb
def gumbel_softmax(logits: Tensor, temperature: float = 1.0, hard: bool = False) -> Tensor:
    r"""Sample from the Gumbel-Softmax distribution and optionally discretize.

    .. math::

        y=\operatorname{softmax}((\ell+g)/\tau),\quad g=-\log(-\log U)

    U is uniform noise, ell denotes logits, and tau is the sampling temperature. Hard
    selections use the straight-through expression y_hard - stop_gradient(y) + y; the
    forward selection is discrete while gradients follow the soft sample.

    Args:
        logits (Tensor): Per-action scores with the action axis last; controller selection
            usually uses shape (batch, agents, actions).
        temperature (float): Positive softmax temperature; lower values produce sharper
            categorical samples. Defaults to ``1.0``.
        hard (bool): Whether to return a hard selection while retaining the differentiable
            soft-sample gradient. Defaults to ``False``.

    Returns:
        Tensor: [batch_size, n_class] sample from the Gumbel-Softmax distribution. If
            hard=True, then the returned sample will be one-hot, otherwise it will be a
            probability distribution that sums to 1 across classes
    """

    y = gumbel_softmax_sample(logits, temperature)
    if hard:
        y_hard = onehot_from_logits(y)
        # Use discrete actions in the forward pass while backpropagating through the
        # continuous Gumbel-Softmax sample (the straight-through estimator).
        y = (y_hard - y).detach() + y
    return y
