from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Tuple, Union

from pymarlzooplus.controllers.transformer_controller import TransformerController
from pymarlzooplus.utils.runtime.config_utils import validate_rnn_mode

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class matController(TransformerController):
    """MAT controller adapting autoregressive transformer policies to PyMARL episode batches.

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
        """Build the controller from the batch scheme, agent groups, and merged configuration.

        The scheme describes stored tensor shapes; args selects the agent implementation and its
        action-selection behavior.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The output, selector, observation or recurrence mode is invalid.
        """
        validate_rnn_mode(args.use_rnn, required=False)
        assert args.agent_output_type == "pi_logits", "MAT requires agent_output_type='pi_logits'"
        assert args.action_selector == "soft_policies", (
            "MAT requires action_selector='soft_policies'"
        )
        assert not args.obs_last_action, "MAT requires obs_last_action=False"

        super().__init__(scheme, groups, args)

        self.n_agents = args.n_agents
        self.input_shape = self.agent.input_shape
        self.n_actions = args.n_actions
        self.n_embd = args.transformer_embed_dim
        self.use_rnn = args.use_rnn

    def evaluate_actions(
        self, ep_batch: Union[EpisodeBatch, Dict[str, Any]], t: int
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluate the stored actions under the current policy for a learner update.

        Return flattened values, flattened action log probabilities, and mean action entropy.
        Availability masks exclude invalid actions from the policy distribution.

        Args:
            ep_batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout episode batch or prepared
                on-policy minibatch with matching tensor fields and batch-size/time metadata.
            t (int): Timestep within the episode or step counter used by the containing
                operation; None selects the complete sequence where supported.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Values and recorded-action log probabilities, each
                flattened to (-1, 1), followed by mean policy entropy as a scalar tensor. This
                controller order differs from the underlying agent order.
        """

        return self._evaluate_actions(ep_batch, t)
