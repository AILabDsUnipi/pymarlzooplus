"""Build local policy features and their declared shapes from the same feature flags."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Union

import torch as th

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


def agent_input_shape(
    scheme: Dict[str, Dict[str, Any]], n_agents: int, *, last_action: bool, agent_id: bool
) -> Union[int, Tuple[Tuple[int, ...], int]]:
    """Derive network input dimensions from the same flags used during collection.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Batch schema containing local ``obs``
            shape and, when enabled, the ``actions_onehot`` shape.
        n_agents (int): Number of agent identities available for one-hot encoding.
        last_action (bool): Append the previous action's one-hot vector.
        agent_id (bool): Append the acting agent's identity vector.

    Returns:
        Union[int, Tuple[Tuple[int, ...], int]]: Total width for vector observations,
        or ``(image_shape, extra_vector_width)`` for tuple-shaped observations.
        Image channels/spatial dimensions are kept separate from vector features.
    """
    observation = scheme["obs"]["vshape"]
    extra = scheme["actions_onehot"]["vshape"][0] if last_action else 0
    extra += n_agents if agent_id else 0
    return (observation, extra) if isinstance(observation, tuple) else observation + extra


def build_agent_inputs(
    batch: Union[EpisodeBatch, Dict[str, Any]],
    t: int,
    n_agents: int,
    *,
    last_action: bool,
    agent_id: bool,
    is_image: bool,
) -> Union[th.Tensor, List[Union[th.Tensor, List[th.Tensor]]]]:
    """Build per-agent policy inputs while preserving the original batch storage.

    Args:
        batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout/minibatch with ``obs``,
            optional ``actions_onehot``, and ``batch_size``/``device`` metadata.
        t (int): Observation timestep. At zero, previous-action features are zeros.
        n_agents (int): Agent count used to flatten batch/agent axes and encode IDs.
        last_action (bool): Include the action stored at timestep ``t - 1``.
        agent_id (bool): Include an identity matrix expanded across the batch.
        is_image (bool): Keep observation images separate for a downstream encoder.

    Returns:
        Union[Tensor, List]: Vector inputs shaped ``[batch * agents, features]``;
        for images, ``[images, extra_features]`` with images shaped
        ``[batch * agents, channels, height, width]``. If no extra features are
        enabled, the second list entry remains the existing empty-list sentinel.
        Inputs share the batch device; no data are detached or modified in place.
    """
    # EpisodeBatch exposes the same metadata keys as minibatch dictionaries.
    bs = batch["batch_size"]
    inputs = [batch["obs"][:, t]]
    if last_action:
        inputs.append(
            th.zeros_like(batch["actions_onehot"][:, t])
            if t == 0
            else batch["actions_onehot"][:, t - 1]
        )
    if agent_id:
        inputs.append(th.eye(n_agents, device=batch["device"]).unsqueeze(0).expand(bs, -1, -1))
    if not is_image:
        return th.cat([value.reshape(bs * n_agents, -1) for value in inputs], dim=1)
    image = inputs[0].reshape(bs * n_agents, *inputs[0].shape[2:])
    features = (
        []
        if len(inputs) == 1
        else th.cat([value.reshape(bs * n_agents, -1) for value in inputs[1:]], dim=1)
    )
    return [image, features]
