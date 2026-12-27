from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Union

from pymarlzooplus.components.data_processing.agent_inputs import agent_frames
from pymarlzooplus.controllers.basic_controller import basicController

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
    from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames


class updetController(basicController):
    """UPDeT controller converting observations to agent-relative transformer tokens.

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
        """
        assert not args.obs_agent_id, "UPDeTMAC does not support obs_agent_id"
        assert not args.obs_last_action, "UPDeTMAC does not support obs_last_action"
        assert not args.obs_individual_obs, "UPDeTMAC does not support obs_individual_obs"
        super().__init__(scheme, groups, args)

    def forward(self, ep_batch: EpisodeBatch, t: int, test_mode: bool = False) -> Tensor:
        """Evaluate agent-relative observation tokens and retain the transformer memory token.

        Return action values reshaped to [batch, agents, actions].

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
        boxes = None
        if "updet_boxes" in ep_batch.scheme:
            # Match the observation's batch-major, then agent-major row order.
            boxes = ep_batch["updet_boxes"][:, t].flatten(0, 1)
        agent_outs, self.hidden_states = self.agent(
            agent_inputs,
            self.hidden_states.reshape(-1, 1, self.args.transformer_embed_dim),
            boxes,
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
        # shape: (batch, n_agents, 1, emb)
        self.hidden_states = (
            self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, 1, -1).clone()
        )

    def _build_inputs(self, batch: EpisodeBatch, t: int) -> Union[Tensor, IndexedFrames]:
        """Supply one private observation per acting agent for local tokenization.

        Args:
            batch: Rollout with vector or channel-first pixel observations.
            t: Timestep within each episode.

        Returns:
            Local observations or indexed frames with leading axes (batch * agents, 1).
            These rows match the flattened visual boxes and private memory tokens.
            Keeping observers in the batch dimension prevents cross-agent attention.
        """
        obs = batch["obs"][:, t]
        if self.is_image:
            return agent_frames(
                obs.unsqueeze(1),
                (batch.batch_size * self.n_agents, 1),
                self.args.cnn_microbatch_size,
            )
        return obs.reshape(batch.batch_size * self.n_agents, 1, *obs.shape[2:])
