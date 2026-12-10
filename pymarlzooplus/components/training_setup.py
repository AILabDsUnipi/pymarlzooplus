"""Experiment schema construction independent of runners and environments."""

import torch as th
from pymarlzooplus.components.data_processing.transforms import OneHot


def build_episode_scheme(args, env_info):
    """Return the standard PyMARL scheme, groups, and preprocessing transforms."""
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

    # Add extra filed in buffer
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

    # Define buffer
    return scheme, groups, preprocess
