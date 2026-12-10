# code adapted from https://github.com/oxwhirl/facmac/

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Sequence, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.modules.critics.mlp_critic import mlpCritic

if TYPE_CHECKING:
    from torch import Tensor


class maddpgCritic(nn.Module):
    """Centralized MADDPG action-value network conditioning on joint actions.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        Centralized MADDPG action-value network conditioning on joint actions.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(maddpgCritic, self).__init__()
        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        self.input_shape = self._get_input_shape(scheme)
        self.output_type = "q"

        self.critic = mlpCritic(self.input_shape, self.args, 1)

    def forward(self, inputs: Union[Tensor, Sequence[Any]], actions: Tensor) -> Tensor:
        """Concatenate joint-action features with centralized inputs and return action-value
        estimates.

        Image inputs retain their state/observation tensors while actions join the auxiliary
        vector features.

        Args:
            inputs (Union[Tensor, Sequence[Any]]): Input features on the model device.
                Image-capable paths accept image tensors plus appended scalar features.
            actions (Tensor): Joint or per-agent actions aligned with the sampled episode and
                time axes.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
        """

        # Actions supply the complete joint action, shape (B, T, N, N*A).
        # Concatenation keeps a focal-agent row, so the scalar output is (B, T, N, 1).
        if self.is_image is False:  # Vector observation
            # action concat
            inputs = th.cat((inputs, actions), dim=-1)
            # get q-values
            q = self.critic(inputs)
        else:  # Image observation
            # action concat
            extra_input_index = 2 if self.args.obs_individual_obs else 1
            if (
                len(inputs) > extra_input_index
            ):  # There are already some extra inputs, so concatenate them
                inputs[extra_input_index] = th.cat([inputs[extra_input_index], actions], dim=-1)
            else:  # There is no extra input to concatenate with, so add the actions as a new input
                inputs.append(actions)
            # get q-values
            q = self.critic(inputs)

        return q

    def _get_input_shape(self, scheme: Dict[str, Dict[str, Any]]) -> Union[int, Tuple[Any, ...]]:
        """Derive network input dimensions from the batch scheme and enabled auxiliary features.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            Union[int, Tuple[Any, ...]]: Flat critic feature width, or image shapes and
                auxiliary-feature widths for the image-capable path.
        """
        # state
        input_shape = scheme["state"]["vshape"]
        if isinstance(input_shape, int):  # vector input
            # observation
            if self.args.obs_individual_obs:
                input_shape += scheme["obs"]["vshape"]
            # actions
            input_shape += self.n_actions * self.n_agents
            # last actions
            if self.args.obs_last_action:
                input_shape += self.n_actions
            # agent id
            if self.args.obs_agent_id:
                input_shape += self.n_agents
        elif isinstance(input_shape, tuple):  # image input
            self.is_image = True
            # state
            input_shape = [
                input_shape,
                (),
                0,
            ]  # state, individual obs, actions / last actions / agent id
            # observations
            if self.args.obs_individual_obs:
                input_shape[1] = scheme["obs"]["vshape"]
                assert input_shape[0][1:] == input_shape[1], (
                    f"Image input shape mismatch: {input_shape}"
                )
            # actions
            input_shape[2] += self.n_actions * self.n_agents
            # last actions
            if self.args.obs_last_action:
                input_shape[2] += self.n_actions
            # agent id
            if self.args.obs_agent_id:
                input_shape[2] += self.n_agents
            input_shape = tuple(input_shape)  # list to tuple

        return input_shape
