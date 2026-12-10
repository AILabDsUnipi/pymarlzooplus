"""Build local policy features and their declared shapes from the same feature flags."""

import torch as th


def agent_input_shape(scheme, n_agents, *, last_action, agent_id):
    """Describe vector inputs or an image plus its vector feature width."""
    observation = scheme["obs"]["vshape"]
    extra = scheme["actions_onehot"]["vshape"][0] if last_action else 0
    extra += n_agents if agent_id else 0
    return (observation, extra) if isinstance(observation, tuple) else observation + extra


def build_agent_inputs(batch, t, n_agents, *, last_action, agent_id, is_image):
    """Build B*A policy inputs without modifying EpisodeBatch or dictionary data."""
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
