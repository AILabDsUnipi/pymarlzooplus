from __future__ import annotations

import argparse
import sys
import time
import traceback
import unittest
from typing import Any, Dict, Optional, Sequence

from pymarlzooplus import pymarlzooplus
from tests.helpers.environment_configs import algorithms

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument(
    "--algo", help="Comma-separated list of algorithm names to test", default="QMIX"
)
parser.add_argument("--env", help="Comma-separated list of environment types to test")
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0]] + remaining
FILTER_ALGOS = [a.strip().upper() for a in args.algo.split(",")] if args.algo else None
FILTER_ENVS = [e.strip().lower() for e in args.env.split(",")] if args.env else None


def generate_training_configs(
    env_type: str,
    keys: Sequence[str],
    common_args: Dict[str, Any],
    algo_names: Sequence[str],
    variants: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Expand environment keys, algorithms, and optional variants into training smoke-test
    configurations.

    Args:
        env_type (str): Environment configuration name, such as ``pettingzoo`` or ``gymma``.
        keys (Sequence[str]): Dictionary field names to select, validate, or exclude from
            the operation.
        common_args (Dict[str, Any]): Shared test configuration or per-algorithm overrides
            used to construct training cases.
        algo_names (Sequence[str]): Names selecting algorithms, environments, output files,
            or labels in the supplied order.
        variants (Optional[Dict[str, Any]]): Shared test configuration or per-algorithm
            overrides used to construct training cases. Defaults to ``None``.

    Returns:
        Dict[str, Any]: Expand environment keys, algorithms, and optional variants into
            training smoke-test configurations.
    """
    if variants is None:
        variants = {"": {}}
    configs = {}
    for algo_name in algo_names:
        algo_conf = algorithms[algo_name]
        for key in keys:
            for suffix, override in variants.items():
                test_name = f"{env_type}_{key}_{algo_name}"
                if suffix:
                    test_name += suffix

                config = {}
                config.update(algo_conf)
                config["env-config"] = env_type
                config["env_args"] = {**common_args, "key": key, **override}
                configs[test_name] = config
    return configs


class TestsTrainingFramework(unittest.TestCase):
    """Exercise configured algorithm/environment combinations through the public training entry
    point.
    """

    @classmethod
    def setUpClass(self) -> None:
        """Build algorithm/environment combinations for training smoke tests.

        Returns:
            None: No value is returned.
        """
        self.train_framework_params_dict = {}

        all_algos = list(algorithms.keys())
        common = {"time_limit": 12, "seed": 2024}
        pettingzoo_common = {
            "time_limit": 12,
            "render_mode": "human",
            "image_encoder": "ResNet18",
            "image_encoder_use_cuda": False,
            "image_encoder_batch_size": 2,
            "kwargs": "",
            "seed": 2024,
        }
        fully_coop_variants = {
            "_encoded": {"trainable_cnn": False},
            "_raw": {
                "trainable_cnn": True,
                "centralized_image_encoding": False,
                # Four agents still exercise communication and joint image states while
                # bounding memory for independent HAPPO CNNs and pixel world models.
                "kwargs": "('n_pistons',4),",
            },
        }
        fc_configs = generate_training_configs(
            env_type="pettingzoo",
            keys=["pistonball_v6"],
            common_args=pettingzoo_common,
            variants=fully_coop_variants,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(fc_configs)

        partial_obs_variants = {
            "_partial_observation_encoded": {"trainable_cnn": False, "partial_observation": True},
            "_partial_observation_raw": {
                "trainable_cnn": True,
                "partial_observation": True,
                "centralized_image_encoding": False,
            },
        }
        partial_configs = generate_training_configs(
            env_type="pettingzoo",
            keys=[
                "entombed_cooperative_v3",
            ],
            common_args=pettingzoo_common,
            variants=partial_obs_variants,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(partial_configs)

        # Exercise the two remaining cooperative visual layouts with each encoding.
        # The Pistonball fixture's n_pistons option is specific to that simulator.
        for game, partial in (("cooperative_pong_v5", False), ("space_invaders_v2", True)):
            self.train_framework_params_dict.update(
                generate_training_configs(
                    env_type="pettingzoo",
                    keys=[game],
                    common_args={
                        **pettingzoo_common,
                        "partial_observation": partial,
                        "centralized_image_encoding": False,
                        "render_mode": "rgb_array",
                    },
                    variants={
                        "_encoded": {"trainable_cnn": False},
                        "_raw": {"trainable_cnn": True},
                    },
                    algo_names=["UPDET"],
                )
            )

        overcooked_variants = {
            "_sparse": {"reward_type": "sparse"},
            "_shaped": {"reward_type": "shaped"},
        }
        overcooked_configs = generate_training_configs(
            env_type="overcooked",
            keys=["coordination_ring"],
            common_args=common,
            variants=overcooked_variants,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(overcooked_configs)

        pressureplate_configs = generate_training_configs(
            env_type="pressureplate",
            keys=["pressureplate-linear-4p-v0"],
            common_args=common,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(pressureplate_configs)

        lbf_v2_configs = generate_training_configs(
            env_type="gymma",
            keys=["lbforaging:Foraging-4s-11x11-3p-2f-coop-v2"],
            common_args=common,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(lbf_v2_configs)

        lbf_v3_configs = generate_training_configs(
            env_type="gymma",
            keys=["lbforaging:Foraging-4s-11x11-3p-2f-coop-v3"],
            common_args=common,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(lbf_v3_configs)

        rware_configs = generate_training_configs(
            env_type="gymma",
            keys=["rware:rware-small-4ag-hard-v1"],
            common_args=common,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(rware_configs)

        mpe_configs = generate_training_configs(
            env_type="gymma",
            keys=["mpe:SimpleSpread-3-v0"],
            common_args=common,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(mpe_configs)

        # All first moves capture the prey from this seed. The next episode
        # fills the two-episode batch with a mix of capture and timeout.
        self.train_framework_params_dict.update(
            generate_training_configs(
                env_type="gymma",
                keys=["mpe:CooperativePredatorPrey-v0"],
                common_args={**common, "seed": 76257},
                algo_names=["QMIX", "UPDET"],
            )
        )

        # RWARE v2 changes the self prefix. Speaker/listener pads unequal local roles.
        self.train_framework_params_dict.update(
            generate_training_configs(
                env_type="gymma",
                keys=["rware:rware-tiny-2ag-hard-v2", "mpe:SimpleSpeakerListener-v0"],
                common_args=common,
                algo_names=["UPDET"],
            )
        )

        capturetarget_variants = {
            "": {},
            "_obs_one_hot": {"obs_one_hot": True},
            "_wo_tgt_avoid_agent": {"tgt_avoid_agent": False},
        }
        capturetarget_configs = generate_training_configs(
            env_type="capturetarget",
            keys=["CaptureTarget-6x6-1t-2a-v0"],
            common_args=common,
            variants=capturetarget_variants,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(capturetarget_configs)

        boxpushing_configs = generate_training_configs(
            env_type="boxpushing",
            keys=["BoxPushing-6x6-2a-v0"],
            common_args=common,
            algo_names=all_algos,
        )
        self.train_framework_params_dict.update(boxpushing_configs)

        if FILTER_ALGOS:
            # Match catalog entries, not substrings in case names: QMIX must not
            # silently include QMIX_ns when CI runs each algorithm independently.
            selected_configs = {
                config["config"]
                for algorithm, config in algorithms.items()
                if algorithm.upper() in FILTER_ALGOS
            }
            self.train_framework_params_dict = {
                name: cfg
                for name, cfg in self.train_framework_params_dict.items()
                if cfg["config"] in selected_configs
            }
        if FILTER_ENVS:
            self.train_framework_params_dict = {
                name: cfg
                for name, cfg in self.train_framework_params_dict.items()
                if name.split("_", 1)[0] in FILTER_ENVS
            }

    def test_training_framework(self) -> None:
        """Run selected algorithm/environment cases through the public training API.

        Each case exercises short rollouts and learner updates using real simulators.
        Record every failed subtest so a failure in one environment does not prevent
        the remaining cases from running. Reject an empty filter result to prevent
        a misspelled algorithm or environment from producing a false CI success.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        completed = []
        failed = {}
        self.assertTrue(self.train_framework_params_dict, "No training cases match the filters")
        print(f"Number of tests to run: {len(self.train_framework_params_dict)}")
        for name, params in self.train_framework_params_dict.items():
            print(
                "\n\n###########################################"
                "\n###########################################"
                f"\nRunning test for: {name}\n"
            )
            with self.subTest(environment=name):
                try:
                    pymarlzooplus(params)
                    completed.append(name)
                except (Exception, SystemExit) as e:
                    tb_str = "".join(traceback.format_exc())
                    failed[name] = tb_str
                    # Show the cause immediately, even if a later simulator hangs.
                    print(tb_str, flush=True)
                    self.fail(f"Test for '{name}' failed with exception: {e}")
                time.sleep(5)
        if failed:
            msg = "Some tests failed:\n"
            for name, tb_str in failed.items():
                msg += f"\n=== {name} ===\n{tb_str}\n"
            self.fail(msg)


if __name__ == "__main__":
    unittest.main()
