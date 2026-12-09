# code adapted from https://github.com/oxwhirl/facmac/

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple, Union

import torch as th
import torch.nn as nn

from pymarlzooplus.modules.critics.mlp_critic import mlpCritic

if TYPE_CHECKING:
    from torch import Tensor


class maddpgNonSharedCritic(nn.Module):
    """Independent centralized MADDPG critics conditioning on each agent's supplied joint-action
    context.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        Independent centralized MADDPG critics conditioning on each agent's supplied
        joint-action context.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(maddpgNonSharedCritic, self).__init__()
        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        self.input_shape = self._get_input_shape(scheme)
        self.output_type = "q"
        self.critics = [mlpCritic(self.input_shape, self.args, 1) for _ in range(self.n_agents)]

        assert self.args.obs_agent_id is False, "MADDPG-NS does not support 'obs_agent_id'"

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

        qs = []
        for i in range(self.n_agents):
            if self.is_image is False:  # Vector observation
                # action concat
                agent_inputs = th.cat((inputs[:, :, i], actions[:, :, i]), dim=-1)
                # get q-values
                q = self.critics[i](agent_inputs).unsqueeze(2)
            else:  # Image observation
                bs, max_t, *_ = inputs[0].shape
                # state
                agent_inputs = [inputs[0]]
                # observation
                if self.args.obs_individual_obs is True:
                    agent_inputs.append(inputs[1][:, :, i].unsqueeze(2))
                # action concat
                extra_input_index = 2 if self.args.obs_individual_obs else 1
                if (
                    len(inputs) > extra_input_index
                ):  # There are already some extra inputs, so concatenate them
                    agent_inputs.append(
                        th.cat(
                            [
                                inputs[extra_input_index][:, :, i].unsqueeze(2),
                                actions[:, :, i].unsqueeze(2),
                            ],
                            dim=-1,
                        )
                    )
                else:  # There is no extra input to concatenate with, so add the actions as a new input
                    agent_inputs.append(actions[:, :, i].unsqueeze(2))
                # get q-values
                q = self.critics[i](agent_inputs).view(bs, max_t, 1, 1)

            qs.append(q)

        return th.cat(qs, dim=2)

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
                self.input_shape += self.n_actions
        elif isinstance(input_shape, tuple):  # image input
            self.is_image = True
            # state: Change the number of agents to 1 for compatibility with the way that CNN infer the input shape
            input_shape = list(input_shape)  # tuple to list
            input_shape[0] = 1
            input_shape = tuple(input_shape)  # list to tuple
            input_shape = [input_shape, (), 0]  # state, individual obs, actions / last actions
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
            input_shape = tuple(input_shape)  # list to tuple

        return input_shape

    def parameters(self) -> List[Tensor]:
        """Return parameters from every independent critic for joint optimizer construction.

        Returns:
            List[Tensor]: Parameters concatenated across the independently parameterized
                per-agent critics.
        """
        params = list(self.critics[0].parameters())
        for i in range(1, self.n_agents):
            params += list(self.critics[i].parameters())
        return params

    def state_dict(self) -> List[Dict[str, Tensor]]:
        """Return one state dictionary per independent critic, preserving agent order.

        Returns:
            List[Dict[str, Tensor]]: One parameter/buffer mapping for each independent critic,
                in agent order.
        """
        return [a.state_dict() for a in self.critics]

    def load_state_dict(
        self, state_dict: Union[Dict[str, Tensor], List[Dict[str, Tensor]]]
    ) -> None:
        """Restore each independent critic from the corresponding state dictionary.

        Args:
            state_dict (Union[Dict[str, Tensor], List[Dict[str, Tensor]]]): Saved parameter
                tensors, either one module mapping or one mapping per independently
                parameterized agent.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        for i, c in enumerate(self.critics):
            c.load_state_dict(state_dict[i])

    def cuda(self) -> None:
        """Move each independently stored network to the requested CUDA device.

        Returns:
            None: No value is returned.
        """
        for c in self.critics:
            c.cuda()
