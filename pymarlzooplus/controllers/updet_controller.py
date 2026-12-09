from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Union

import torch as th

from pymarlzooplus.controllers.basic_controller import basicController

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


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
        agent_outs, self.hidden_states = self.agent(
            agent_inputs, self.hidden_states.reshape(-1, 1, self.args.transformer_embed_dim)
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

    def _build_inputs(
        self, batch: EpisodeBatch, t: int
    ) -> Union[Tensor, List[Union[Tensor, List[Any]]]]:
        """Create one token sequence per agent, placing its own observation first.

        The remaining agents follow in circular order. Return [batch * agents, agents,
        observation_features].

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
        bs = batch.batch_size
        n = self.n_agents
        raw_obs = batch["obs"][:, t]  # (bs, n_agents, obs_dim)
        obs_shape = raw_obs.shape[2:]

        # Token = each agent's full observation. For agent i, own obs is placed at index 0
        # (the self-token); other agents fill indices 1..n-1 in circular order.
        agent_idx = th.arange(n, device=raw_obs.device)
        idx = (agent_idx.unsqueeze(1) + agent_idx.unsqueeze(0)) % n  # (n_agents, n_agents)
        return raw_obs[:, idx].reshape(bs * n, n, *obs_shape)
