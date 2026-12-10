"""Experiment schema construction independent of runners and environments."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import torch as th

from pymarlzooplus.components.data_processing.transforms import OneHot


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
    # In the case of MAVEN, we need to add the noise vector dimension to the scheme
    if args.has_explorer is True and args.explorer == "maven":
        scheme["noise"] = {"vshape": (args.num_latent_skills,)}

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
