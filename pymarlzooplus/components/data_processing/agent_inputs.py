from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Union

import torch as th

from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames, select_frame_steps
from pymarlzooplus.utils.runtime.config_utils import validate_agent_observations

if TYPE_CHECKING:
    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch

AgentInputs = Union[th.Tensor, List[Union[th.Tensor, IndexedFrames, List[th.Tensor]]]]


def agent_input_shape(
    scheme: Dict[str, Dict[str, Any]],
    n_agents: int,
    *,
    last_action: bool,
    agent_id: bool,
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

    Raises:
        AssertionError: An observation switch is not a boolean.
    """
    validate_agent_observations(agent_id=agent_id, last_action=last_action)
    observation = scheme["obs"]["vshape"]
    extra = scheme["actions_onehot"]["vshape"][0] if last_action else 0
    extra += n_agents if agent_id else 0
    return (observation, extra) if isinstance(observation, tuple) else observation + extra


def agent_frames(
    pixels: th.Tensor,
    leading_shape: Tuple[int, ...],
    cnn_microbatch_size: int,
) -> Union[th.Tensor, IndexedFrames]:
    """Arrange a rollout view in episode, agent, then time order for a policy CNN.

    Args:
        pixels: Raw (B, T, N, C, H, W) episode view. A single step keeps T=1.
            Leave these pixels unchanged until backward finishes.
        leading_shape: Requested feature axes, typically (B * N,) for a step,
            (B * N, T) for a recurrent prefix, or (B, N) for a joint input.
        cnn_microbatch_size: Existing frame limit. Zero keeps dense input assembly.

    Returns:
        Images with the requested leading axes and trailing CHW dimensions, or
        device-local coordinates with the same leading axes. The encoder splits
        the coordinates before gathering pixels inside each checkpoint.
    """
    ordered = pixels.transpose(1, 2)
    if not cnn_microbatch_size or ordered.is_contiguous():
        return ordered.reshape(*leading_shape, *pixels.shape[-3:])

    # Different episodes' frames at one step are separated by the intervening
    # timesteps. Flattening that view here would copy a whole step and each
    # checkpoint would keep its backing storage alive. EMC also needs each
    # agent's full history together. Reorder only coordinates in both cases.
    batch, steps, agents = pixels.shape[:3]
    episode = th.arange(batch, device=pixels.device).view(-1, 1, 1)
    step = th.arange(steps, device=pixels.device).view(1, 1, -1)
    agent = th.arange(agents, device=pixels.device).view(1, -1, 1)
    rows = th.stack(th.broadcast_tensors(episode, step, agent), dim=-1)
    return IndexedFrames(pixels, rows.reshape(*leading_shape, 3))


def build_agent_inputs(
    batch: Union[EpisodeBatch, Dict[str, Any]],
    t: int,
    n_agents: int,
    *,
    last_action: bool,
    agent_id: bool,
    is_image: bool,
    cnn_microbatch_size: int = 0,
) -> AgentInputs:
    """Build per-agent policy inputs while preserving the original batch storage.

    Args:
        batch (Union[EpisodeBatch, Dict[str, Any]]): Rollout/minibatch with ``obs``,
            optional ``actions_onehot``, and ``batch_size``/``device`` metadata.
        t (int): Observation timestep. At zero, previous-action features are zeros.
        n_agents (int): Agent count used to flatten batch/agent axes and encode IDs.
        last_action (bool): Include the action stored at timestep ``t - 1``.
        agent_id (bool): Include an identity matrix expanded across the batch.
        is_image (bool): Keep observation images separate for a downstream encoder.
        cnn_microbatch_size: A positive limit defers strided pixel copies to the CNN.

    Returns:
        Vector inputs shaped (B * N, features), or [frames, extra_features] for
        images. Frames are dense (B * N, C, H, W) images or indexed rows in the
        same order. An empty list denotes no extras. All inputs stay on the
        batch device and retain their original gradient paths.
    """
    # EpisodeBatch exposes the same metadata keys as minibatch dictionaries.
    bs = batch["batch_size"]
    obs = batch["obs"]
    inputs = [select_frame_steps(obs, t) if is_image else obs[:, t]]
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
    if isinstance(inputs[0], IndexedFrames):
        # Flatten the selected teams in exactly the order used for agent IDs.
        image = IndexedFrames(inputs[0].pixels, inputs[0].indices.reshape(bs * n_agents, 3))
    else:
        image = agent_frames(inputs[0].unsqueeze(1), (bs * n_agents,), cnn_microbatch_size)
    features = (
        []
        if len(inputs) == 1
        else th.cat([value.reshape(bs * n_agents, -1) for value in inputs[1:]], dim=1)
    )
    return [image, features]
