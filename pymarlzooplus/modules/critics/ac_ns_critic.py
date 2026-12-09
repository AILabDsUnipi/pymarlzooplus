from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.modules.critics.mlp_critic import mlpCritic

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class acNonSharedCritic(nn.Module):
    """Independent local value networks, one per agent.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        Independent local value networks, one per agent.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(acNonSharedCritic, self).__init__()

        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        input_shape = self._get_input_shape(scheme)
        self.output_type = "v"

        # Set up network layers
        self.critics = [mlpCritic(input_shape, args, 1) for _ in range(self.n_agents)]

    def forward(self, batch: EpisodeBatch, t: Optional[int] = None) -> Tensor:
        """Return per-agent scalar value estimates for one timestep or the full episode batch.

        A supplied t retains a singleton time dimension; t=None evaluates all stored timesteps,
        including the final bootstrap slot.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
        """
        inputs, bs, max_t = self._build_inputs(batch, t=t)
        qs = []
        for i in range(self.n_agents):
            if self.is_image:
                agent_inputs = [inputs[:, :, i].view(bs, max_t, 1, *inputs.shape[3:])]
            else:
                agent_inputs = inputs[:, :, i]

            q = self.critics[i](agent_inputs)
            qs.append(q.view(bs, max_t, 1, -1))

        q = th.cat(qs, dim=2)

        return q

    def _build_inputs(
        self, batch: EpisodeBatch, t: Optional[int] = None
    ) -> Tuple[Union[Tensor, List[Tensor]], int, int]:
        """Assemble local observations for one timestep or the full episode.

        Keep batch and time axes and return (inputs, batch_size, selected_timesteps). Image
        features remain separate until the forward pass encodes them.

        Args:
            batch (EpisodeBatch): Sampled episode fields with batch, time, agent, and feature
                axes; the final observation is reserved for bootstrapping.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Tuple[Union[Tensor, List[Tensor]], int, int]: Critic input features, batch size, and
                number of selected time positions. Image inputs remain separate from appended
                scalar features until encoding.
        """
        bs = batch.batch_size
        max_t = batch.max_seq_length if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)
        inputs = batch["obs"][:, ts]

        return inputs, bs, max_t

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
        # observations
        input_shape = scheme["obs"]["vshape"]

        if isinstance(input_shape, tuple):  # image input
            # Change the number of agents to 1 for compatibility with the way that CNN infer the input shape
            input_shape = ([1, *input_shape],)
            self.is_image = True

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
        for i, a in enumerate(self.critics):
            a.load_state_dict(state_dict[i])

    def cuda(self) -> None:
        """Move each independently stored network to the requested CUDA device.

        Returns:
            None: No value is returned.
        """
        for c in self.critics:
            c.cuda()
