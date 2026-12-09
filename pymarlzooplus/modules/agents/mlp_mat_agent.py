from __future__ import annotations

from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from pymarlzooplus.utils.image_encoder_utils import (
    TrainableImageEncoder,
    encode_image_inputs,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class matMlpAgent(nn.Module):
    """MAT policy adapter with an MLP decoder and a separately attached centralized critic.

    Args:
        input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
            and appended scalar-feature widths for the image-capable path.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, input_shape: Union[int, Tuple[Any, ...]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        MAT policy adapter with an MLP decoder and a separately attached centralized critic.

        Args:
            input_shape (Union[int, Tuple[Any, ...]]): Flat feature width, or image dimensions
                and appended scalar-feature widths for the image-capable path.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(matMlpAgent, self).__init__()
        self.args = args

        # Currently, only vector-based input is supported
        self.is_image = False
        if isinstance(input_shape, tuple):
            self.cnn = TrainableImageEncoder(input_shape, args)
            input_shape = self.cnn.features_dim + input_shape[1]
            self.is_image = True

        self.n_agent = args.n_agents
        self.input_shape = input_shape
        self.decoder = matDecoder(input_shape, args.n_actions, args.transformer_embed_dim)
        self.critic = None
        self.device = None

    def model_parameters(self) -> Iterable[nn.Parameter]:
        """Return the MAT policy and attached critic parameters optimized together.

        The learner attaches the critic before requesting this group. CommFormer
        provides the same interface but excludes its separately optimized edges.

        Returns:
            Iterable[nn.Parameter]: Parameters used by the policy/value optimizer.
        """
        return self.parameters()

    def encode_inputs(self, inputs: Union[Tensor, List[Any]]) -> Tensor:
        """Prepare observation features before the controller restores the agent axis.

        Args:
            inputs (Union[Tensor, List[Any]]): Controller inputs: a vector tensor or a
                pair of channel-first images and optional action/identity features.

        Returns:
            Tensor: Features with final width ``input_shape``. In image mode, gradients
                update this policy's NatureCNN through the policy loss.
        """
        return encode_image_inputs(self.cnn, inputs) if self.is_image else inputs

    def forward(
        self, obs: Tensor, action: Tensor, available_actions: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Return action log probabilities and entropy for the supplied actions and policy inputs.

        Args:
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
            action (Tensor): Recorded action indices or shifted one-hot action features, in the
                representation expected by this decoder.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.

        Returns:
            Tuple[Tensor, Tensor]: Recorded-action log probabilities and policy entropy, each
                retaining batch and agent axes.
        """
        # obs: (batch, n_agent, obs_dim)
        # action: (batch, n_agent, 1)
        # available_actions: (batch, n_agent, act_dim)

        action = action.long()
        action_log, entropy = self.discrete_parallel_act(obs, action, available_actions)

        return action_log, entropy

    def discrete_parallel_act(
        self, obs: Tensor, action: Tensor, available_actions: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Compute stored-action log probabilities and categorical entropy for a policy update.

        Apply availability masks before building the action distribution.

        Args:
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
            action (Tensor): Recorded action indices or shifted one-hot action features, in the
                representation expected by this decoder.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.

        Returns:
            Tuple[Tensor, Tensor]: Recorded-action log probabilities and categorical entropy,
                both shaped (batch, agents, 1).
        """

        logit = self.decoder(obs)
        if available_actions is not None:
            logit[available_actions == 0] = -1e10

        distri = Categorical(logits=logit)
        action_log = distri.log_prob(action.squeeze(-1)).unsqueeze(-1)
        entropy = distri.entropy().unsqueeze(-1)

        return action_log, entropy

    def get_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        obs: Tensor,
        available_actions: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluate the attached critic and return (actions, action_log_probs, values) for
        collection.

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
            Tuple[Tensor, Tensor, Tensor]: Action indices, action log probabilities, and
                centralized values, each shaped (batch, agents, 1). The controller reorders
                these into its rollout interface.
        """

        batch_size = np.shape(obs)[0]
        v_loc = self.critic(ep_batch, t)
        output_action, output_action_log = self.discrete_autoregreesive_act(
            obs, batch_size, available_actions, deterministic
        )

        return output_action, output_action_log, v_loc

    def discrete_autoregreesive_act(
        self,
        obs: Tensor,
        batch_size: int,
        available_actions: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Generate discrete actions and their log probabilities in agent order.

        Availability masks remove invalid actions; deterministic selects the categorical mode,
        otherwise actions are sampled.

        Args:
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.
            available_actions (Optional[Tensor]): Legal-action indicator with the same leading
                axes and final action axis as the policy scores; zero marks an unavailable
                action. Defaults to ``None``.
            deterministic (bool): Whether to choose the highest-probability action or exact
                graph instead of sampling. Defaults to ``False``.

        Returns:
            Tuple[Tensor, Tensor]: Autoregressively sampled action indices and their conditional
                log probabilities, both shaped (batch, agents, 1).
        """

        output_action = torch.zeros(
            (batch_size, self.n_agent, 1), dtype=torch.long, device=self.device
        )
        output_action_log = torch.zeros_like(output_action, dtype=torch.float32)

        for i in range(self.n_agent):
            logit = self.decoder(obs)[:, i, :]
            if available_actions is not None:
                logit[available_actions[:, i, :] == 0] = -1e10

            distri = Categorical(logits=logit)
            action = distri.probs.argmax(dim=-1) if deterministic else distri.sample()
            action_log = distri.log_prob(action)

            output_action[:, i, :] = action.unsqueeze(-1)
            output_action_log[:, i, :] = action_log.unsqueeze(-1)

        return output_action, output_action_log

    def get_values(
        self, ep_batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tensor:
        """Return centralized values from the same episode inputs used during policy evaluation.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tensor: Centralized values of shape (batch, agents, 1), using the critic without
                sampling actions.
        """
        return self.critic(ep_batch, t)

    def evaluate_actions(
        self,
        ep_batch: Union[EpisodeBatch, Dict[str, Any]],
        t: int,
        agent_inputs: Tensor,
        actions: Tensor,
        available_actions: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return (action_log_probs, values, entropy) for stored actions under the current
        parameters.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.
            agent_inputs (Tensor): Per-action scores with the action axis last; controller
                selection usually uses shape (batch, agents, actions).
            actions (Tensor): Joint or per-agent actions aligned with the sampled episode and
                time axes.
            available_actions (Tensor): Legal-action indicator with the same leading axes and
                final action axis as the policy scores; zero marks an unavailable action.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Recorded-action log probabilities, centralized
                values, and per-agent entropy, in that order. Each retains the batch/agent axes
                and trailing singleton value axis.
        """

        v_loc = self.critic(ep_batch, t)
        action_log, entropy = self.forward(agent_inputs, actions, available_actions)

        return action_log, v_loc, entropy


class matDecoder(nn.Module):
    """Feed-forward action-logit decoder applied to each agent observation.

    Args:
        obs_dim (int): Number of scalar features in one agent observation.
        action_dim (int): Number of discrete actions available to each agent.
        n_embd (int): Width of the hidden or embedding feature dimension.
    """

    def __init__(self, obs_dim: int, action_dim: int, n_embd: int) -> None:
        """Construct the layers and configuration for this network.

        Feed-forward action-logit decoder applied to each agent observation.

        Args:
            obs_dim (int): Number of scalar features in one agent observation.
            action_dim (int): Number of discrete actions available to each agent.
            n_embd (int): Width of the hidden or embedding feature dimension.

        Returns:
            None: Initializes the instance in place.
        """

        super(matDecoder, self).__init__()

        self.action_dim = action_dim
        self.n_embd = n_embd

        self.mlp = nn.Sequential(
            nn.LayerNorm(obs_dim),
            init_(nn.Linear(obs_dim, n_embd), activate=True),
            nn.GELU(),
            nn.LayerNorm(n_embd),
            init_(nn.Linear(n_embd, n_embd), activate=True),
            nn.GELU(),
            nn.LayerNorm(n_embd),
            init_(nn.Linear(n_embd, action_dim)),
        )

    def forward(self, obs: Tensor) -> Tensor:
        """Map per-agent observation features to unnormalized action logits.

        Args:
            obs (Tensor): Agent observations with an agent axis and final observation-feature
                axis.

        Returns:
            Tensor: Transformed features or action logits with the same leading sample/token
                axes and the output feature dimension last.
        """

        logit = self.mlp(obs)

        return logit


def init(
    module: Module,
    weight_init: Callable[..., Tensor],
    bias_init: Callable[..., Tensor],
    gain: float = 1,
) -> Module:
    """Apply the supplied weight and bias initializers to a module, then return that module.

    Args:
        module (Module): Layer whose weight and bias tensors are initialized in place.
        weight_init (Callable[..., Tensor]): In-place initializer applied to the layer's
            weight or bias tensor.
        bias_init (Callable[..., Tensor]): In-place initializer applied to the layer's
            weight or bias tensor.
        gain (float): Multiplicative gain supplied to the weight initialization rule.
            Defaults to ``1``.

    Returns:
        Module: The same module instance, with its weight and bias tensors initialized in
            place.
    """
    weight_init(module.weight.data, gain=gain)
    if module.bias is not None:
        bias_init(module.bias.data)
    return module


def init_(m: Module, gain: float = 0.01, activate: bool = False) -> Module:
    """Initialize a layer with the local orthogonal/Xavier and activation-gain conventions.

    Args:
        m (Module): Layer whose weight and bias tensors are initialized in place.
        gain (float): Multiplicative gain supplied to the weight initialization rule.
            Defaults to ``0.01``.
        activate (bool): Whether the initialized linear layer uses the activation-dependent
            gain. Defaults to ``False``.

    Returns:
        Module: The same module instance, with its weight and bias tensors initialized in
            place.
    """
    if activate:
        gain = nn.init.calculate_gain("relu")
    return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain=gain)
