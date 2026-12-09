from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Tuple, Type, Union

import torch as th
import torch.nn.functional as F
from torch.autograd import Variable

from pymarlzooplus.modules.agents import REGISTRY as agent_REGISTRY

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController


# This multi-agent controller shares parameters between agents
class maddpgController:
    """Discrete MADDPG controller using Gumbel-Softmax actions and greedy target actions.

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
        assert args.agent_output_type == "pi_logits", (
            "MADDPG requires agent_output_type='pi_logits' for Gumbel-Softmax"
        )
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

    def target_actions(self, ep_batch: EpisodeBatch, t_ep: int) -> Tensor:
        """Return greedy one-hot action indicators for target-critic bootstrapping.

        Args:
            ep_batch (EpisodeBatch): Collected episodes with leading batch and time axes,
                including the final observation used for bootstrapping.
            t_ep (int): Zero-based timestep within the current episode.

        Returns:
            Tensor: Per-agent action outputs of shape (batch, agents, actions), with an
                additional time axis for sequence inference. Outputs are Q values, logits, or
                probabilities according to agent_output_type.
        """
        agent_outputs = self.forward(ep_batch, t_ep)
        return onehot_from_logits(agent_outputs)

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
        agent_outs[avail_actions == 0] = -1e10
        return agent_outs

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
        self.agent.cuda()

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
        bs = batch.batch_size
        inputs = [batch["obs"][:, t]]  # b1av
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


def onehot_from_logits(logits: Tensor, eps: float = 0.0) -> Tensor:
    """Mark every maximal logit with one and all other entries with zero.

    Tied maxima produce multiple ones. The eps argument is retained by the existing interface
    but is not used.

    Args:
        logits (Tensor): Per-action scores with the action axis last; controller selection
            usually uses shape (batch, agents, actions).
        eps (float): Small numerical stabilizer or exploration probability, as used in the
            expression below. Defaults to ``0.0``. Accepted for interface compatibility;
            this implementation does not read it directly.

    Returns:
        Tensor: Float indicator tensor with ones at all maximal logits, retaining the logits
            shape.
    """
    # get best (according to current policy) actions in one-hot form
    argmax_acs = (logits == logits.max(-1, keepdim=True)[0]).float()
    return argmax_acs


def sample_gumbel(
    shape: Tuple[int, ...], eps: float = 1e-20, tens_type: Type[Tensor] = th.FloatTensor
) -> Tensor:
    """Sample from Gumbel(0, 1)

    Args:
        shape (Tuple[int, ...]): Tensor dimensions excluding any batch/time axes added by
            the caller.
        eps (float): Small numerical stabilizer or exploration probability, as used in the
            expression below. Defaults to ``1e-20``.
        tens_type (Type[Tensor]): Tensor constructor determining the dtype/device family of
            the sampled noise. Defaults to ``th.FloatTensor``.

    Returns:
        Tensor: Sample from Gumbel(0, 1)
    """
    U = Variable(tens_type(*shape).uniform_(), requires_grad=False)
    return -th.log(-th.log(U + eps) + eps)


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
    y = logits + sample_gumbel(logits.shape, tens_type=type(logits.data)).to(logits.device)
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
