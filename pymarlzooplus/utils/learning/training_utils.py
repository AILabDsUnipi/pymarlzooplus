from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import torch as th

from pymarlzooplus.components.data_processing.transforms import OneHot

# The replay planner needs the same first edge epoch as the learner to know
# whether a rollout can be split between the model and graph optimizers.
COMMFORMER_EDGE_UPDATE_INTERVAL = 5


def commformer_graph_episodes(episodes: int, fraction: float) -> int:
    """Count episodes reserved for CommFormer graph updates in separate mode.

    Args:
        episodes: Usable training episodes, or the full batch at planning time.
        fraction: Fraction allocated to the graph, strictly between zero and one.

    Returns:
        The nearest count, with ties rounded up and at least one episode left
        per group. A batch smaller than two cannot be split. The learner checks
        that condition when scheduling an edge update.
    """
    if episodes < 2:
        return 0
    return min(episodes - 1, max(1, int(episodes * fraction + 0.5)))


def build_episode_scheme(
    args: SimpleNamespace, env_info: Dict[str, Any]
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], Dict[str, Tuple[str, List[OneHot]]]]:
    """Declare rollout/replay fields shared by runners, controllers, and learners.

    Args:
        args (SimpleNamespace): Merged configuration with ``n_agents``, explorer
            settings, ``extra_in_buffer``, and policy/critic recurrence settings.
            Unsupported recurrent-state entries are removed from
            ``args.extra_in_buffer`` in place for feed-forward networks.
        env_info (Dict[str, Any]): Environment-provided observation/state shapes
            and action count. Integer shapes describe vectors; tuples describe
            raw images or other structured observations.

    Returns:
        Tuple: Field schema, agent-group sizes, and the action-to-one-hot transform
        mapping. The batch constructor adds batch/time axes, the ``filled`` mask,
        and derived ``actions_onehot`` storage; this helper does not allocate data.
        Actions use long indices, availability uses integers, and termination uses
        uint8. Floating-point fields use EpisodeBatch's default dtype.
    """
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.int,
        },
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    # Only the image wrapper guarantees that state is the ordered observation
    # stack. Matching dimensions in unrelated vector environments are insufficient.
    layout = env_info.get("image_layout")
    if layout == "features":
        if env_info["state_shape"] != args.n_agents * env_info["obs_shape"]:
            raise ValueError("Frozen feature state must concatenate agent observations")
        scheme["obs"]["image_layout"] = layout
    elif layout == "pixels":
        shape = env_info["obs_shape"]
        if tuple(env_info["state_shape"]) != (args.n_agents, *shape):
            raise ValueError("Raw image state must stack agent observations")
        height, width = env_info.get("image_content_shape", shape[-2:])
        if not (0 < height <= shape[-2] and 0 < width <= shape[-1]):
            raise ValueError("Invalid image content dimensions")
        scheme["obs"].update(
            image_layout=layout,
            storage_shape=(shape[0], height, width),
            dtype=th.uint8,
        )
        scheme["state"]["dtype"] = th.uint8

    if "updet_boxes" in env_info:
        # A separate, replayable field keeps the original observation and QMIX state
        # layouts intact for raw pixels as well as frozen features.
        scheme["updet_boxes"] = {
            "vshape": env_info["updet_boxes"],
            "group": "agents",
            "dtype": th.uint8,
        }

    # In the case of MAVEN, we need to add the noise vector dimension to the scheme
    if args.has_explorer is True and args.explorer == "maven":
        scheme["noise"] = {"vshape": (args.num_latent_skills,)}

    add_policy_fields(scheme, args)

    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

    # Add the optional fields consumed by on-policy learners.
    # These fields connect on-policy collection to later updates. Old log
    # probabilities and values are stored at collection time; recurrent states
    # allow HAPPO to initialize sampled training chunks.
    if "log_probs" in args.extra_in_buffer:
        scheme["log_probs"] = {"vshape": (1,), "group": "agents"}
    if "values" in args.extra_in_buffer:
        scheme["values"] = {"vshape": (1,), "group": "agents"}
    if "hidden_states" in args.extra_in_buffer:
        if args.use_rnn is True:
            scheme["hidden_states"] = {"vshape": (args.hidden_dim,), "group": "agents"}
        else:
            args.extra_in_buffer = [
                item for item in args.extra_in_buffer if item != "hidden_states"
            ]
    if "hidden_states_critic" in args.extra_in_buffer:
        if args.use_rnn_critic is True:
            scheme["hidden_states_critic"] = {"vshape": (args.hidden_dim,), "group": "agents"}
        else:
            args.extra_in_buffer = [
                item for item in args.extra_in_buffer if item != "hidden_states_critic"
            ]

    return scheme, groups, preprocess


def add_policy_fields(scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
    """Add rollout fields needed to reconstruct behavior-policy decisions.

    Args:
        scheme: Mutable episode schema shared by collection and replay.
        args: Learner, algorithm preset, agent count and any algorithm-specific mode.

    Returns:
        None. Adds COMA's per-episode exploration probability, MAGIC's optional
        Gumbel draws and live output indices, or EOI's override flags or Q-vectors.
    """
    if args.learner == "coma_learner":
        # A learning batch can span several collections. Keep the actual mixing
        # weight with each row through replay sampling, trimming and checkpoints.
        scheme["coma_epsilon"] = {"vshape": (1,), "episode_const": True}
    elif args.name == "magic":
        # Save one pair of Gumbel draws per directed edge and learned scheduler.
        # Even original mode needs these for partial replay checkpoints, which
        # cannot retain autograd history. Complete graphs are deterministic.
        if args.communication_graph_mode != "complete":
            schedulers = 2 if args.communication_graph_mode == "independent" else 1
            scheme["magic_noise"] = {"vshape": (schedulers, args.n_agents, args.n_agents, 2)}
        if args.graph_reuse_mode == "original":
            # One integer follows each transition through replay sampling and slicing.
            # The differentiable policy and value tensors stay on the controller.
            scheme["magic_output_index"] = {
                "vshape": (1,),
                "dtype": th.long,
                "transient": True,
            }
    elif (
        args.name == "eoi"
        and args.learner == "actor_critic_learner"
        and args.eoi_mode == "exploration"
    ):
        # Only the on-policy actor needs to exclude explorer-selected actions.
        scheme["eoi_override"] = {"vshape": (1,), "group": "agents", "dtype": th.bool}
    elif args.name == "eoi" and args.eoi_mode == "auxiliary_gradient":
        # The scalar intrinsic critic fits the entire vector produced at collection.
        # Recomputing it with today's policy would change the replayed input.
        scheme["eoi_q_values"] = {"vshape": (args.n_actions,), "group": "agents"}
