from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Tuple, Union

import torch as th
import torch.nn as nn

from pymarlzooplus.utils.runtime.config_utils import validate_critic_observations

if TYPE_CHECKING:
    from torch import Tensor


class magicCritic(nn.Module):
    """MAGIC value head combining an agent's recurrent state with communicated features.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        MAGIC value head combining an agent's recurrent state with communicated features.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: An obsolete obs_individual_obs override was supplied.
        """
        super(magicCritic, self).__init__()
        validate_critic_observations(args)

        self.args = args
        self.n_agents = args.n_agents
        self.is_image = False  # Image input
        self.input_shape = self._get_input_shape(scheme)
        self.output_type = "v"

        self.fc1 = nn.Linear(self.input_shape, 1)

    def forward(self, hidden_state: Tensor, communicated_state: Tensor) -> Tensor:
        """Predict scalar values from recurrent and communicated features supplied by the MAGIC
        agent.

        Args:
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.
            communicated_state (Tensor): Agent communication features concatenated with the
                centralized critic input.

        Returns:
            Tensor: Predicted values or action values. Centralized heads retain batch, time, and
                agent axes; the final axis is one for V or the action count for
                action-conditioned heads.
        """
        inputs = self._build_inputs(hidden_state, communicated_state)
        # Concatenated local and communicated features give (B, N, 2H).
        # The shared linear head preserves B and N, producing one value per agent.
        v = self.fc1(inputs)
        return v

    def _build_inputs(self, hidden_state: Tensor, communicated_state: Tensor) -> Tensor:
        """Concatenate recurrent state and communicated messages along the feature axis.

        Args:
            hidden_state (Tensor): Recurrent state at the beginning of the step or chunk. The
                controller supplies batch/agent axes and the network uses hidden_dim features.
            communicated_state (Tensor): Agent communication features concatenated with the
                centralized critic input.

        Returns:
            Tensor: Hidden and communicated features concatenated along the final feature axis.
        """
        return th.cat([hidden_state, communicated_state], dim=-1)

    def _get_input_shape(self, scheme: Dict[str, Dict[str, Any]]) -> Union[int, Tuple[Any, ...]]:
        """Derive network input dimensions from the batch scheme and enabled auxiliary features.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode. Accepted for interface compatibility; this implementation does not read
                it directly.

        Returns:
            Union[int, Tuple[Any, ...]]: Flat critic feature width, or image shapes and
                auxiliary-feature widths for the image-capable path.
        """
        return 2 * self.args.hidden_dim
