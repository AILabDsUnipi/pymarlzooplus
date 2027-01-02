from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple
from unittest import mock

import click
import yaml
from click import utils as click_utils
from click.testing import CliRunner, Result

from pymarlzooplus import search
from tests.helpers.paths import REPO_ROOT, TEST_ROOT
from tests.helpers.search_launcher_child import load_child_presets


class TestSearchPreflight(unittest.TestCase):
    """Check the shipped grid and the real training presets at the launcher boundary."""

    def test_example_pairs_each_algorithm_with_its_own_widths(self) -> None:
        """Expand the example through Click and inspect every command before training.

        Returns:
            None. All six architecture choices share 24 settings and three seeds.
            Shuffling the launches preserves the configured plot order.
        """
        example = REPO_ROOT / "pymarlzooplus" / "config" / "search.config.example.yaml"
        plots = ModuleType("pymarlzooplus.utils.plotting.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock()
        settings = yaml.safe_load(example.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as output, mock.patch.dict(
            sys.modules, {plots.__name__: plots}
        ), mock.patch.object(search, "_run_commands", return_value=[0] * 432) as launch:
            settings["plotting"]["base_save_path"] = output
            result = CliRunner().invoke(
                search.cli,
                ["run", "--config", "-", "--yes", "--plot", "locally"],
                input=yaml.safe_dump(settings, sort_keys=False),
            )
        self.assertEqual(result.exit_code, 0, result.output + repr(result.exception))
        launch.assert_called_once()
        commands = launch.call_args.args[0]
        self.assertEqual(len(commands), 432)
        seeds_by_group: Dict[str, List[int]] = {}
        widths = Counter()
        for command in commands:
            values = dict(arg.split("=", 1) for arg in command[2:] if arg != "with")
            self.assertEqual(values["--env-config"], "gymma")
            self.assertEqual(values["env_args.key"], settings["plotting"]["env_name"])
            self.assertEqual(values["env_args.time_limit"], "25")
            algorithm = values["--config"]
            if algorithm == "updet":
                self.assertNotIn("hidden_dim", values)
                self.assertNotIn("use_rnn", values)
                width = values["transformer_embed_dim"]
            else:
                self.assertEqual(values["use_rnn"], "False")
                self.assertNotIn("transformer_embed_dim", values)
                width = values["hidden_dim"]
            widths[algorithm, width] += 1
            seeds_by_group.setdefault(values["hypergroup"], []).append(int(values["seed"]))
        self.assertEqual(len(seeds_by_group), 144)
        for seeds in seeds_by_group.values():
            self.assertEqual(sorted(seeds), [0, 1, 2])
        self.assertEqual(
            widths,
            {
                ("iql", "64"): 72,
                ("iql", "128"): 72,
                ("iql_ns", "64"): 72,
                ("iql_ns", "128"): 72,
                ("updet", "32"): 72,
                ("updet", "64"): 72,
            },
        )
        plots.plot_multiple_experiment_results.assert_called_once()
        self.assertEqual(
            plots.plot_multiple_experiment_results.call_args.kwargs["algo_names"],
            ["IQL", "IQL_ns", "UPDeT"],
        )

    def test_example_exclusions_keep_complete_seed_groups_and_stable_indices(self) -> None:
        """Apply overlapping rules across the shared grid and the architecture groups.

        Returns:
            None. Every remaining setting gets all three seeds and a consecutive
            label. Both CLI modes select the same experiment after shuffling.
        """
        example = REPO_ROOT / "pymarlzooplus" / "config" / "search.config.example.yaml"
        settings = yaml.safe_load(example.read_text(encoding="utf-8"))
        settings["exclude"] = [
            {"--config": "updet", "lr": 0.0005},
            {"--config": "iql", "hidden_dim": 128, "evaluation_epsilon": 0.05},
            {"transformer_embed_dim": 64, "lr": 0.0005},
        ]
        # The third rule is already covered by the first. Remove 16 UPDeT
        # and 12 IQL settings from the original 144, counting each only once.
        source = yaml.safe_dump(settings, sort_keys=False)
        runner = CliRunner()
        args = ["run", "--config", "-", "--yes", "--no-plot"]
        with mock.patch.object(search, "_run_commands", return_value=[]) as launch:
            result = runner.invoke(search.cli, [*args, "locally"], input=source)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Excluded 28 settings (84 runs)", result.output)
        commands = launch.call_args.args[0]
        self.assertEqual(len(commands), 348)
        groups = {}
        for command in commands:
            options = dict(arg.split("=", 1) for arg in command[2:] if arg != "with")
            group = options.pop("hypergroup")
            seed = options.pop("seed")
            options.pop("search_id")
            if options["--config"] == "updet":
                self.assertNotEqual(options["lr"], "0.0005")
            if options["--config"] == "iql" and options["hidden_dim"] == "128":
                self.assertEqual(options["evaluation_epsilon"], "0.0")
            values, seeds = groups.setdefault(group, (options, []))
            self.assertEqual(options, values)
            seeds.append(seed)
        self.assertEqual(set(groups), {f"hp_grp_{index}" for index in range(116)})
        for _, seeds in groups.values():
            self.assertEqual(sorted(seeds), ["0", "1", "2"])

        with mock.patch.object(search, "work", return_value=0) as single:
            result = runner.invoke(search.cli, [*args, "single", "347"], input=source)
            self.assertEqual(result.exit_code, 0, result.output)
            single.assert_called_once_with(commands[347][:-1])  # Only locally adds search_id.
            result = runner.invoke(search.cli, [*args, "single", "348"], input=source)
            self.assertEqual(result.exit_code, 2, result.output)
            self.assertIn("below 348", result.output)
            single.assert_called_once()

    def test_excluded_settings_are_removed_before_preset_validation(self) -> None:
        """Exclude an incompatible algorithm before checking the remaining settings.

        Returns:
            None. Both commands permit IQL. The unsupported UPDeT settings would
            otherwise stop the entire grid before either command could run.
        """
        settings = {
            "grid-search": {"--config": ["updet", "iql"], "hidden_dim": 64, "use_rnn": False},
            "grid-search-groups": {},
            "exclude": [{"--config": "updet"}],
        }
        source = yaml.safe_dump(settings)
        args = ["run", "--config", "-", "--no-shuffle", "--yes", "--no-plot"]
        with mock.patch.object(search, "work", return_value=0) as single, mock.patch.object(
            search, "_run_commands", return_value=[]
        ) as launch:
            for command in (["locally"], ["single", "0"]):
                result = CliRunner().invoke(search.cli, [*args, *command], input=source)
                self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(launch.call_args.args[0]), 3)
        self.assertIn("--config=iql", single.call_args.args[0])
        self.assertIn("hypergroup=hp_grp_0", single.call_args.args[0])

    def test_mixed_grid_reports_both_unsupported_keys_before_launch(self) -> None:
        """Reproduce the original search with a valid IQL entry preceding UPDeT.

        Returns:
            None. Both CLI modes check the whole grid before launching a child, even
            if the selected index belongs to the compatible IQL preset.
        """
        settings = {
            "grid-search": {
                "--config": ["iql", "iql_ns", "updet"],
                "hidden_dim": [64, 128],
                "use_rnn": False,
            },
            "grid-search-groups": {"environment": [{"--env-config": "gymma"}]},
        }
        with mock.patch.object(search, "work", return_value=0) as single, mock.patch.object(
            search, "_run_commands", return_value=[]
        ) as launch:
            for command in (["locally"], ["single", "0"], ["single", "12"]):
                with self.subTest(command=command):
                    result = CliRunner().invoke(
                        search.cli,
                        ["run", "--config", "-", "--no-shuffle", "--yes", *command],
                        input=yaml.safe_dump(settings),
                    )
                    self.assertEqual(result.exit_code, 2, result.output)
                    error = result.output.split("Error:")[-1]
                    for item in ("updet", "hidden_dim", "use_rnn"):
                        self.assertIn(item, error)
            launch.assert_not_called()
            single.assert_not_called()

    def test_invalid_training_setting_stops_the_whole_grid(self) -> None:
        """Check later combinations before either command launches a child.

        Returns:
            None. Even selecting the valid first entry reports the second entry
            and the offending configuration field. This includes mixed MPE
            grids where only one task needs a combined reward opt-in.
        """
        per = {"--config": "qmix", "prioritized_buffer": True}
        pixels = {
            "--env-config": "pettingzoo",
            "env_args.key": "pistonball_v6",
            "env_args.trainable_cnn": True,
        }
        cases = (
            ({"--config": "qmix"}, "t_max", [100, -1]),
            (
                {"--config": "qmix", "--env-config": "gymma"},
                "env_args.key",
                ["mpe:SimpleSpread-3-v0", "mpe:SimpleTag-v0"],
            ),
            (
                {"--config": "updet", "--env-config": "gymma"},
                "env_args.key",
                ["mpe:CooperativePredatorPrey-v0", "mpe:SparsePredatorPrey-v0"],
            ),
            (
                {"--config": "qmix", "mpe_predator_prey_progress": True},
                "env_args.key",
                ["mpe:CooperativePredatorPrey-v0", "mpe:SimpleSpread-3-v0"],
            ),
            (
                {"--config": "updet", "env_args.key": "mpe:CooperativePredatorPrey-v0"},
                "env_args.mpe_predator_prey_avoid_initial_capture",
                [True, 1],
            ),
            (
                {"--config": "qmix", "env_args.key": "mpe:SimplePush-v0"},
                "allow_mpe_combined_reward",
                [True, False],
            ),
            (
                {"--config": "updet", "env_args.key": "mpe:SparsePredatorPrey-v0"},
                "allow_mpe_combined_reward",
                [True, False],
            ),
            ({"--config": "qmix"}, "env_args.msg_bits", [0, 1]),
            (
                {
                    "--config": "qmix",
                    "--env-config": "capturetarget",
                    "env_args.key": "CaptureTarget-6x6-1t-2a-v0",
                },
                "env_args.avoid_initial_capture",
                [True, 1],
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "capturetarget",
                    "env_args.key": "CaptureTarget-6x6-1t-2a-v0",
                },
                "env_args.tgt_wrapped_distance",
                [True, 0],
            ),
            (
                {
                    "--config": "updet",
                    "--env-config": "capturetarget",
                    "env_args.key": "CaptureTarget-6x6-1t-2a-v0",
                },
                "env_args.tgt_avoid_all_agents",
                [False, 1],
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "capturetarget",
                    "env_args.key": "CaptureTarget-6x6-1t-2a-v0",
                },
                "env_args.tgt_trans_noise",
                [0.1, 1.1],
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "boxpushing",
                    "env_args.key": "BoxPushing-6x6-2a-v0",
                },
                "env_args.random_init",
                [False, 1],
            ),
            (
                {
                    "--config": "updet",
                    "--env-config": "boxpushing",
                    "env_args.key": "BoxPushing-6x6-2a-v0",
                },
                "env_args.observe_initial_cell",
                [True, 0],
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "boxpushing",
                    "env_args.key": "BoxPushing-6x6-2a-v0",
                },
                "env_args.avoid_initial_overlap",
                [True, 1],
            ),
            (
                {
                    "--config": "updet",
                    "--env-config": "boxpushing",
                    "env_args.key": "BoxPushing-6x6-2a-v0",
                },
                "env_args.simultaneous_moves",
                [True, 0],
            ),
            (
                {"--config": "qmix", "env_args.mpe_double_spread_avoid_positive_start": True},
                "env_args.key",
                ["mpe:DoubleSpread-2ag-v0", "mpe:ClimbingSpread-v0"],
            ),
            (
                {"--config": "updet", "env_args.key": "mpe:ClimbingSpread-v0"},
                "env_args.mpe_climbing_spread_avoid_positive_start",
                [True, 0],
            ),
            (
                {"--config": "qmix", "env_args.key": "mpe:MultiSpeakerListener-v0"},
                "env_args.mpe_multi_speaker_listener_linear_cutoff",
                [True, 1],
            ),
            (
                {
                    "--config": "updet",
                    "env_args.mpe_multi_speaker_listener_avoid_initial_bonus": True,
                },
                "env_args.key",
                ["mpe:MultiSpeakerListener-v0", "mpe:SimpleSpeakerListener-v0"],
            ),
            (
                {"--config": "qmix", "env_args.mpe_climbing_spread_require_overlap": True},
                "env_args.key",
                ["mpe:ClimbingSpread-v0", "mpe:SimpleSpread-v0"],
            ),
            (
                {"--config": "updet", "env_args.mpe_climbing_spread_prefer_shared": True},
                "env_args.key",
                ["mpe:ClimbingSpread-v0", "mpe:DoubleSpread-4ag-v0"],
            ),
            (
                {"--config": "qmix", "env_args.mpe_double_spread_unique_agents": True},
                "env_args.key",
                ["mpe:DoubleSpread-4ag-v0", "mpe:SimpleSpread-4-v0"],
            ),
            (
                {"--config": "qmix", "env_args.mpe_spread_exclude_self_collisions": True},
                "env_args.key",
                ["mpe:SimpleSpread-4-v0", "mpe:DoubleSpread-4ag-v0"],
            ),
            (
                {
                    "--config": "qmix",
                    "env_args.key": "mpe:SimpleWorldComm-v0",
                    "allow_mpe_combined_reward": True,
                },
                "env_args.mpe_world_comm_food_proximity",
                [True, 1],
            ),
            ({"--config": "qmix"}, "env_args.lbf_action_mask", ["native", "invalid"]),
            ({"--config": "qmix"}, "env_args.lbf_food_placement", ["exact", "invalid"]),
            ({"--config": "qmix"}, "env_args.lbf_v3_loading", ["native", "joint"]),
            (
                {"--config": "qmix", "env_args.key": "lbforaging:Foraging-5x5-3p-2f-coop-v3"},
                "env_args.lbf_v3_loading",
                ["joint", "invalid"],
            ),
            (
                {"--config": "qmix", "env_args.key": "lbforaging:Foraging-5x5-4p-3f-coop-v2"},
                "env_args.lbf_food_placement",
                ["native", "exact"],
            ),
            (
                {"--config": "qmix", "env_args.key": "rware:rware-tiny-2ag-hard-v1"},
                "env_args.lbf_food_placement",
                ["native", "exact"],
            ),
            (
                {"--config": "qmix", "env_args.key": "rware:rware-tiny-2ag-hard-v2"},
                "env_args.rware_request_replacement",
                ["original", "invalid"],
            ),
            ({"--config": "qmix"}, "env_args.rware_request_replacement", ["off_goal", "original"]),
            (
                {"--config": "qmix", "env_args.key": "rware:rware-tiny-2ag-hard-v1"},
                "env_args.lbf_action_mask",
                ["all", "native"],
            ),
            (
                {"--config": "qmix", "env_args.key": "rware:rware-tiny-2ag-hard-v1"},
                "env_args.msg_bits",
                [2, -1],
            ),
            ({"--config": "qmix"}, "gamma", [0.99, 1.01]),
            ({"--config": "ia2c"}, "q_nstep", [5, 1.5]),
            ({"--config": "mappo"}, "add_value_last_step", [True, 1]),
            ({"--config": "ices"}, "td_lambda", [0.95, -0.1]),
            ({"--config": "ices"}, "q_lambda", [False, 1]),
            ({"--config": "ices"}, "extrinsic_step_penalty", [0.0, -1e-50]),
            ({"--config": "happo"}, "gae_lambda", [1, False]),
            ({"--config": "happo"}, "ppo_num_minibatches", [1, 0]),
            ({"--config": "mat_dec"}, "ppo_num_minibatches", [1, 1.5]),
            ({"--config": "mat_dec"}, "transformer_num_heads", [1, 3]),
            ({"--config": "mat_dec"}, "obs_last_action", [False, 0]),
            ({"--config": "qmix"}, "obs_agent_id", [True, 1]),
            ({"--config": "mappo"}, "obs_individual_obs", [False, 1]),
            ({"--config": "commformer"}, "transformer_embed_dim", [64, 1]),
            ({**pixels, "--config": "commformer"}, "cnn_features_dim", [2, 1]),
            ({**pixels, "--config": "happo"}, "obs_individual_obs", [False, True]),
            ({**pixels, "--config": "mat_dec", "obs_agent_id": False}, "cnn_features_dim", [2, 1]),
            ({"--config": "updet"}, "transformer_num_blocks", [2, 0]),
            (
                {"--config": "updet", "env_args.key": "mpe:ClimbingSpread-v0"},
                "climbing_spread_landmark_ids",
                [True, 1],
            ),
            (
                {"--config": "updet", "climbing_spread_landmark_ids": True},
                "env_args.key",
                ["mpe:ClimbingSpread-v0", "mpe:SimpleSpread-3-v0"],
            ),
            ({"--config": "commformer"}, "ppo_num_minibatches", [1, True]),
            ({"--config": "happo"}, "data_chunk_length", [3, 1.5]),
            ({"--config": "happo"}, "use_huber_loss", [False, 1]),
            ({"--config": "happo"}, "use_rnn_critic", [True, 1]),
            ({"--config": "happo"}, "use_orthogonal_init_rnn", [True, 1]),
            ({"--config": "happo"}, "use_feature_normalization_critic", [True, 0]),
            ({"--config": "commformer"}, "use_clipped_value_loss", [False, 0]),
            ({"--config": "mat_dec"}, "ppo_clip_epsilon", [0.2, -0.1]),
            ({"--config": "mappo"}, "huber_delta", [10.0, 1e-50]),
            ({"--config": "coma_ns"}, "entropy_coef", [0.0, True]),
            ({"--config": "ices"}, "intrinsic_entropy_coef", [0.1, 1e-50]),
            ({"--config": "magic"}, "value_loss_coef", [0.01, -1.0]),
            ({"--config": "magic"}, "gat_num_heads_out", [2, 0]),
            ({"--config": "magic"}, "graph_encoder_output_dim", [7, 0]),
            ({"--config": "magic"}, "message_encoder", [False, 1]),
            ({"--config": "magic"}, "message_decoder", [True, 0]),
            ({"--config": "magic"}, "second_scheduler_input", ["first_round_messages", "bad"]),
            ({"--config": "magic"}, "standardise_advantages", [True, 0]),
            ({"--config": "magic"}, "standardise_rewards", [False, 1]),
            ({"--config": "magic"}, "standardise_returns", [False, 1]),
            ({"--config": "qmix"}, "standardise_returns", [True, 0]),
            ({"--config": "emc"}, "standardise_rewards", [False, 1]),
            ({"--config": "mat_dec"}, "standardise_returns", [False, 0]),
            ({"--config": "commformer"}, "value_loss_coef", [1.0, 1e40]),
            ({"--config": "eoi", "eoi_mode": "exploration"}, "ivf_gamma", [1, 1.01]),
            ({"--config": "qmix"}, "load_step", [0, 50]),
            ({"--config": "qmix"}, "save_model", [False, 1]),
            ({"--config": "qmix"}, "use_cuda", [False, 1]),
            ({"--config": "qmix"}, "use_cuda_cnn_modules", [True, 0]),
            ({"--config": "qmix"}, "buffer_cpu_only", [True, 1]),
            ({"--config": "qmix"}, "save_replay_buffer", [False, True]),
            ({"--config": "qmix"}, "wandb.enable", [False, 1]),
            ({"--config": "qmix", "checkpoint_path": "models"}, "evaluate", [False, 1]),
            (
                {"--config": "qmix", "checkpoint_path": "models", "save_video": True},
                "video_fps",
                [30, 0],
            ),
            ({"--config": "qmix", "checkpoint_path": "models"}, "load_step", [100, -1]),
            ({"--config": "qmix"}, "test_interval", [10, 0]),
            ({"--config": "qmix"}, "test_nepisode", [10, 1.5]),
            ({"--config": "qmix"}, "test_nepisode", [10, -1]),
            ({"--config": "qmix"}, "log_interval", [10, -1]),
            ({"--config": "qmix"}, "runner_log_interval", [10, False]),
            ({"--config": "qmix"}, "learner_log_interval", [10, -1]),
            ({"--config": "qmix", "save_model": True}, "save_model_interval", [100, -1]),
            ({"--config": "qmix"}, "batch_size", [2, True]),
            ({"--config": "qmix"}, "buffer_size", [64, 64.5]),
            ({"--config": "qmix"}, "replay_burn_in_episodes", [0, 0.5]),
            ({"--config": "emc"}, "training_updates_per_collection", [2, 1.5]),
            ({"--config": "qmix"}, "lr", [0.0, 1e-50]),
            ({"--config": "mat_dec"}, "weight_decay", [0.0, 1e40]),
            ({"--config": "ices"}, "world_lr", [0.0001, True]),
            ({"--config": "commformer"}, "edge_lr", [0.0001, -0.01]),
            ({"--config": "qmix"}, "optim_eps", [1e-8, 0.0]),
            ({"--config": "qplex"}, "optim_eps", [1e-5, 1e-50]),
            ({"--config": "ices"}, "optim_eps", [1e-5, False]),
            ({"--config": "ices"}, "learner_optim_eps", [1e-8, 1e40]),
            ({"--config": "qplex"}, "optim_alpha", [0, 1.01]),
            ({"--config": "magic"}, "optim_alpha", [0.97, True]),
            ({"--config": "qmix", "optimizer": "rmsprop"}, "optim_alpha", [0.99, 1.0]),
            ({"--config": "qmix"}, "grad_norm_clip", [10, -1]),
            ({"--config": "qmix"}, "grad_norm_clip", [10, 1e-50]),
            ({"--config": "happo"}, "grad_norm_clip", [1.0, 0]),
            ({"--config": "iql"}, "use_grad_norm_clip", [True, 0]),
            ({"--config": "mat_dec"}, "use_grad_norm_clip", [True, 0]),
            ({"--config": "commformer"}, "use_grad_norm_clip", [False, 1]),
            ({"--config": "ices"}, "world_grad_clip", [0.1, 0.0]),
            ({"--config": "ices"}, "world_grad_clip", [0.1, 1e40]),
            ({"--config": "ices"}, "world_lr_decay_factor", [1.0, 0.0]),
            ({"--config": "ices"}, "world_train_steps", [0, -1]),
            ({"--config": "ices"}, "world_action_embed_dim", [4, False]),
            ({"--config": "ices"}, "world_latent_dim", [16, 0]),
            ({"--config": "ices"}, "intrinsic_action_prob_start", [0.1, 0.0]),
            ({"--config": "ices"}, "intrinsic_action_prob_finish", [0.0, 0.2]),
            ({"--config": "maven"}, "bandit_log_prob_mode", ["logits", "unknown"]),
            ({"--config": "maven"}, "num_latent_skills", [1, 0]),
            ({"--config": "maven"}, "bandit_buffer_size", [1, 0]),
            ({"--config": "maven"}, "bandit_batch_size", [2, False]),
            ({"--config": "maven"}, "bandit_update_epochs", [1, 0]),
            ({"--config": "maven"}, "bandit_entropy_coef", [0.0, 1e40]),
            ({"--config": "maven"}, "hidden_dim", [8, 0]),
            ({"--config": "qmix_ns"}, "hidden_dim", [8, 0]),
            ({"--config": "happo"}, "hidden_dim", [8, 1]),
            ({"--config": "maven"}, "mixing_embed_dim", [16, 0]),
            ({"--config": "maven"}, "trajectory_encoder_hidden_dim", [8, 0]),
            ({"--config": "maven"}, "discriminator_hidden_dim", [8, 0]),
            ({"--config": "maven"}, "discriminator_num_layers", [1, 0]),
            ({"--config": "maven"}, "mutual_information_loss_coef", [0, 1e40]),
            ({"--config": "eoi"}, "eoi_log_prob_mode", ["logits", "unknown"]),
            ({"--config": "eoi"}, "eoi_intrinsic_reward_coef", [0.0, 1e40]),
            (
                {"--config": "ices", "world_lr_decay_mode": "env_steps"},
                "world_prediction_horizon",
                [1, 0],
            ),
            ({"--config": "qmix"}, "epsilon_start", [1.0, 0.0]),
            ({"--config": "qmix"}, "double_q", [False, 1]),
            ({"--config": "qmix"}, "use_rnn", [False, 1]),
            ({"--config": "emc"}, "use_rnn", [True, 1]),
            ({"--config": "commformer"}, "use_rnn", [False, True]),
            ({"--config": "maven"}, "double_q", [True, 0]),
            ({"--config": "cds"}, "double_q", [True, 1]),
            ({"--config": "maser"}, "maser_individual_td_loss_coef", [0.0, 1e-50]),
            ({"--config": "maser"}, "maser_exploration_loss_coef", [0.1, 1e40]),
            ({"--config": "maser"}, "maser_distance_loss_coef", [0.1, 1e-50]),
            ({"--config": "maser"}, "maser_intrinsic_reward_coef", [0.0, True]),
            ({"--config": "maser"}, "distance_embed_dim", [12, 0]),
            ({"--config": "maser"}, "maser_subgoal_individual_q_weight", [1.0, 1.1]),
            ({"--config": "iql"}, "epsilon_finish", [0.05, -0.1]),
            ({"--config": "qplex"}, "epsilon_anneal_time", [50000, 0]),
            ({"--config": "ices"}, "evaluation_epsilon", [0.0, 1.5]),
            ({"--config": "qplex"}, "target_update_interval_episodes", [200, 0]),
            ({"--config": "qplex"}, "advantage_attention_heads", [10, 0]),
            ({"--config": "qplex"}, "advantage_hypernet_hidden_dim", [64, 0]),
            ({"--config": "cds"}, "mixer_attention_heads", [4, 0]),
            ({"--config": "emc"}, "attention_key_mode", ["selected_q", "max_q"]),
            ({"--config": "emc"}, "adv_hypernet_layers", [3, 4]),
            ({"--config": "maddpg"}, "target_update_interval_or_tau", [0.01, -1]),
            ({"--config": "mappo"}, "prioritized_buffer", [False, True]),
            ({"--config": "qmix"}, "prioritized_buffer", [False, 1]),
            (per, "prioritized_buffer_alpha", [0.6, 1.5]),
            (per, "prioritized_buffer_beta", [0.4, -0.1]),
            ({**per, "prioritized_buffer_beta": 0.8}, "prioritized_buffer_beta_finish", [1, 0.4]),
        )
        args = ["run", "--config", "-", "--no-shuffle", "--yes", "--no-plot"]
        with mock.patch.object(search, "work", return_value=0) as single, mock.patch.object(
            search, "_run_commands", return_value=[]
        ) as launch:
            for base, key, values in cases:
                grid = {**base, key: values}
                settings = {"grid-search": grid, "grid-search-groups": {}, "seeds": 1}
                for command in (["locally"], ["single", "0"]):
                    with self.subTest(grid=grid, command=command):
                        result = CliRunner().invoke(
                            search.cli,
                            [*args, *command],
                            input=yaml.safe_dump(settings),
                        )
                        self.assertEqual(result.exit_code, 2, result.output)
                        error = result.output.split("Error:")[-1]
                        self.assertIn("Combination 1", error)
                        self.assertIn(key, error)
            launch.assert_not_called()
            single.assert_not_called()

    def test_observation_grid_checks_the_critic_before_launching_any_run(self) -> None:
        """Validate all critic choices even when only the first run was requested.

        Returns:
            None. A later incompatible critic or ineffective observation flag
            rejects the entire grid. Centralized critics support both settings.
        """
        args = ["run", "--config", "-", "--no-shuffle", "--yes", "--no-plot"]
        invalid = (
            ({"--config": "coma", "critic_type": ["coma_critic", "cv_critic"]}, "critic_type"),
            ({"--config": "ippo", "critic_type": ["ac_critic", "coma_critic"]}, "critic_type"),
            ({"--config": "eoi", "critic_type": ["cv_critic", "typo"]}, "critic_type"),
            ({"--config": "commformer", "obs_individual_obs": True}, "obs_individual_obs"),
            ({"--config": "magic", "obs_individual_obs": False}, "obs_individual_obs"),
            ({"--config": "ippo", "obs_individual_obs": [False, True]}, "obs_individual_obs"),
            (
                {
                    "--config": "mappo",
                    "critic_type": ["cv_critic", "ac_critic_ns"],
                    "obs_individual_obs": True,
                },
                "obs_individual_obs",
            ),
        )
        with mock.patch.object(search, "work", return_value=0) as single, mock.patch.object(
            search, "_run_commands", return_value=[]
        ) as launch:
            for grid, field in invalid:
                settings = {"grid-search": grid, "grid-search-groups": {}, "seeds": 1}
                for command in (["locally"], ["single", "0"]):
                    with self.subTest(grid=grid, command=command):
                        result = CliRunner().invoke(
                            search.cli,
                            [*args, *command],
                            input=yaml.safe_dump(settings),
                        )
                        self.assertEqual(result.exit_code, 2, result.output)
                        self.assertIn(field, result.output.split("Error:")[-1])
            launch.assert_not_called()
            single.assert_not_called()

            for grid in (
                {"--config": "ippo", "critic_type": "cv_critic"},
                {"--config": "mat_dec"},
            ):
                with self.subTest(grid=grid):
                    settings = {
                        "grid-search": {**grid, "obs_individual_obs": [False, True]},
                        "grid-search-groups": {},
                        "seeds": 1,
                    }
                    launch.reset_mock()
                    result = CliRunner().invoke(
                        search.cli,
                        [*args, "locally"],
                        input=yaml.safe_dump(settings),
                    )
                    self.assertEqual(result.exit_code, 0, result.output)
                    launch.assert_called_once()
                    commands = launch.call_args.args[0]
                    self.assertEqual(len(commands), 2)
                    self.assertIn("obs_individual_obs=False", commands[0])
                    self.assertIn("obs_individual_obs=True", commands[1])

    def test_qmix_grid_accepts_architecture_overrides_on_iql_and_vdn(self) -> None:
        """Build commands for both hypernetwork depths on all four alternative presets.

        Returns:
            None. The launcher must accept the declared widths and forward each override.
        """
        grid = {
            "--config": ["iql", "iql_ns", "vdn", "vdn_ns"],
            "mixer": "qmix",
            "mixing_embed_dim": 16,
            "hypernet_layers": [1, 2],
            "hypernet_hidden_dim": 8,
        }
        settings = {"grid-search": grid, "grid-search-groups": {}, "seeds": 1}
        with mock.patch.object(search, "_run_commands", return_value=[]) as launch:
            result = CliRunner().invoke(
                search.cli,
                ["run", "--config", "-", "--yes", "--no-plot", "locally"],
                input=yaml.safe_dump(settings),
            )
            self.assertEqual(result.exit_code, 0, result.output)
            commands = launch.call_args.args[0]
            self.assertEqual(len(commands), 8)
            pairs = set()
            for command in commands:
                values = dict(arg.split("=", 1) for arg in command[2:] if arg != "with")
                pairs.add((values["--config"], int(values["hypernet_layers"])))
                self.assertIn("mixer=qmix", command)
                self.assertIn("mixing_embed_dim=16", command)
                self.assertIn("hypernet_hidden_dim=8", command)
            expected = {(name, depth) for name in grid["--config"] for depth in (1, 2)}
            self.assertEqual(pairs, expected)

    def test_gymma_reward_scalarisation_is_scoped_to_gymma(self) -> None:
        """Check implicit and explicit Gymma presets and another environment.

        Returns:
            None. Both Gymma routes sum rewards, disable messages, keep new
            requests off goals, offer all LBF actions and accept the native food
            count and loading rules. All MPE corrections are opt-in. Other
            presets receive only their own options.
        """
        reset_fields = (
            "mpe_double_spread_avoid_positive_start",
            "mpe_climbing_spread_avoid_positive_start",
            "mpe_simple_adversary_avoid_positive_start",
            "mpe_simple_tag_avoid_positive_start",
            "mpe_world_comm_avoid_positive_start",
            "mpe_sparse_predator_prey_avoid_initial_capture",
        )
        for selectors in ([], ["--env-config=gymma"]):
            settings = search.load_presets(["--config=qmix", *selectors])
            for field in reset_fields:
                self.assertIs(settings["env_args"][field], False)
            self.assertNotIn("avoid_initial_capture", settings["env_args"])
            self.assertEqual(settings["env_args"]["reward_scalarisation"], "sum")
            self.assertIs(settings["env_args"]["mpe_spread_exclude_self_collisions"], False)
            self.assertIs(settings["env_args"]["mpe_world_comm_food_proximity"], False)
            self.assertIs(settings["env_args"]["mpe_multi_speaker_listener_linear_cutoff"], False)
            self.assertIs(
                settings["env_args"]["mpe_multi_speaker_listener_avoid_initial_bonus"],
                False,
            )
            self.assertIs(settings["env_args"]["mpe_climbing_spread_require_overlap"], False)
            self.assertIs(settings["env_args"]["mpe_climbing_spread_prefer_shared"], False)
            self.assertIs(settings["env_args"]["mpe_double_spread_unique_agents"], False)
            self.assertIs(settings["env_args"]["mpe_predator_prey_avoid_initial_capture"], False)
            self.assertEqual(settings["env_args"]["msg_bits"], 0)
            self.assertEqual(settings["env_args"]["lbf_action_mask"], "all")
            self.assertEqual(settings["env_args"]["lbf_food_placement"], "native")
            self.assertEqual(settings["env_args"]["lbf_v3_loading"], "native")
            self.assertEqual(settings["env_args"]["rware_request_replacement"], "off_goal")
        other = search.load_presets(["--config=qmix", "--env-config=pettingzoo"])
        capture = search.load_presets(["--config=qmix", "--env-config=capturetarget"])
        self.assertIs(capture["env_args"]["avoid_initial_capture"], False)
        boxes = search.load_presets(["--config=qmix", "--env-config=boxpushing"])
        for field in ("tgt_wrapped_distance", "tgt_avoid_all_agents"):
            self.assertIs(capture["env_args"][field], False)
            self.assertNotIn(field, boxes["env_args"])
            self.assertNotIn(field, other["env_args"])
        for field in ("observe_initial_cell", "avoid_initial_overlap", "simultaneous_moves"):
            self.assertIs(boxes["env_args"][field], False)
            self.assertNotIn(field, capture["env_args"])
            self.assertNotIn(field, other["env_args"])
        for field in reset_fields:
            self.assertNotIn(field, boxes["env_args"])
            self.assertNotIn(field, other["env_args"])
            self.assertNotIn(field, capture["env_args"])
        self.assertNotIn("reward_scalarisation", other["env_args"])
        self.assertNotIn("mpe_spread_exclude_self_collisions", other["env_args"])
        self.assertNotIn("mpe_world_comm_food_proximity", other["env_args"])
        self.assertNotIn("mpe_multi_speaker_listener_linear_cutoff", other["env_args"])
        self.assertNotIn("mpe_multi_speaker_listener_avoid_initial_bonus", other["env_args"])
        self.assertNotIn("mpe_climbing_spread_require_overlap", other["env_args"])
        self.assertNotIn("mpe_climbing_spread_prefer_shared", other["env_args"])
        self.assertNotIn("mpe_double_spread_unique_agents", other["env_args"])
        self.assertNotIn("mpe_predator_prey_avoid_initial_capture", other["env_args"])
        self.assertNotIn("msg_bits", other["env_args"])
        self.assertNotIn("lbf_action_mask", other["env_args"])
        self.assertNotIn("lbf_food_placement", other["env_args"])
        self.assertNotIn("lbf_v3_loading", other["env_args"])
        self.assertNotIn("rware_request_replacement", other["env_args"])

    def test_pettingzoo_grid_resolves_each_setting_before_validation(self) -> None:
        """Check both launch modes with episode and parallel presets and repeated seeds.

        Returns:
            None. Each distinct setting reaches validation once. Raw images and
            single environments disable sharing without changing the next preset.
        """
        grid = {
            "--config": ["qmix", "mappo"],
            "--env-config": "pettingzoo",
            "env_args.key": "pistonball_v6",
            "env_args.trainable_cnn": [True, False],
        }
        settings = {"grid-search": grid, "grid-search-groups": {}, "seeds": 2}
        for command in (["locally"], ["single", "0"]):
            with self.subTest(command=command), mock.patch.object(
                search, "validate_algorithm_config", wraps=search.validate_algorithm_config
            ) as check, mock.patch.object(
                search, "_run_commands", return_value=[0] * 8
            ), mock.patch.object(search, "work", return_value=0), self.assertLogs(
                search.__name__, level="WARNING"
            ) as warnings:
                result = CliRunner().invoke(
                    search.cli,
                    ["run", "--config", "-", "--no-shuffle", "--yes", "--no-plot", *command],
                    input=yaml.safe_dump(settings),
                )
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(len(warnings.records), 3)
                self.assertEqual(check.call_count, 4)
                resolved = [call.args[0] for call in check.call_args_list]
                self.assertCountEqual(
                    [
                        (
                            args.name,
                            args.env_args["trainable_cnn"],
                            args.env_args["centralized_image_encoding"],
                        )
                        for args in resolved
                    ],
                    [
                        ("qmix", True, False),
                        ("qmix", False, False),
                        ("mappo", True, False),
                        ("mappo", False, True),
                    ],
                )

    def test_preflight_validates_environment_schema_and_algorithm_contracts(self) -> None:
        """Reject unknown nested overrides and incompatible values on later settings.

        Returns:
            None. A selected environment replaces the default environment arguments.
            A valid first setting cannot hide a later incompatible combination.
        """
        cases = (
            ({"--config": "updet", "obs_last_action": [False, True]}, "obs_last_action"),
            ({"--config": "iql", "mixer": "qmix", "hypernet_layers": [1, 3]}, "hypernet_layers"),
            ({"--config": "vdn", "mixer": "qmix", "mixing_embed_dim": [32, 0]}, "mixing_embed_dim"),
            (
                {"--config": "iql_ns", "mixer": "qmix", "hypernet_hidden_dim": [64, -1]},
                "hypernet_hidden_dim",
            ),
            ({"--config": "magic", "critic_type": ["magic_critic", "cv_critic"]}, "magic_critic"),
            (
                {
                    "--config": "qplex",
                    "mixer": "qplex_qatten",
                    "use_advantage_attention": [True, False],
                },
                "adv_hypernet_layers",
            ),
            ({"--config": "qmix", "env_args": {"typo": 1}}, "env_args.typo"),
            (
                {"--config": "qmix", "env_args.reward_scalarisation": ["mean", "max"]},
                "env_args.reward_scalarisation",
            ),
            (
                {"--config": "mappo", "--env-config": "pettingzoo", "env_args.trainable_cnn": 1},
                "env_args.trainable_cnn",
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "pettingzoo",
                    "env_args.trainable_cnn": True,
                    "cnn_features_dim": [8, 0],
                },
                "cnn_features_dim",
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "pettingzoo",
                    "env_args.trainable_cnn": True,
                    "cnn_microbatch_size": [0, -1],
                },
                "cnn_microbatch_size",
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "pettingzoo",
                    "env_args.centralized_image_encoding": 0,
                },
                "env_args.centralized_image_encoding",
            ),
            ({"--config": "iql", "wandb.typo": 1}, "wandb.typo"),
            (
                {
                    "--config": "qmix",
                    "--env-config": "pettingzoo",
                    "env_args.image_encoder_batch_size": [1, 0],
                },
                "env_args.image_encoder_batch_size",
            ),
            (
                {
                    "--config": "qmix",
                    "--env-config": "pettingzoo",
                    "env_args.image_encoder_use_cuda": 1,
                },
                "env_args.image_encoder_use_cuda",
            ),
            ({"--config": "unknown_algorithm"}, "unknown_algorithm"),
            ({"lr": 0.0001}, "--config"),
            (
                {
                    "--config": "iql",
                    "--env-config": ["gymma", "pettingzoo"],
                    "env_args.render": True,
                },
                "env_args.render",
            ),
        )
        with mock.patch.object(search, "_run_commands", return_value=[]) as launch:
            for grid, expected in cases:
                with self.subTest(grid=grid):
                    settings = {"grid-search": grid, "grid-search-groups": {}}
                    result = CliRunner().invoke(
                        search.cli,
                        ["run", "--config", "-", "--no-shuffle", "--yes", "locally"],
                        input=yaml.safe_dump(settings),
                    )
                    self.assertEqual(result.exit_code, 2, result.output)
                    self.assertIn(expected, result.output.split("Error:")[-1])
            launch.assert_not_called()


class TestSearchLauncher(unittest.TestCase):
    """Run actual CLI subprocesses without requiring simulators or pretrained models.

    Attributes:
        root: Owned temporary directory whose name contains spaces.
        child: Training stand-in copied to a script path containing spaces.
        output: Directory where real children record argv, statuses and lifetimes.
        config: YAML file consumed by the production Click entry point.
    """

    def setUp(self) -> None:
        """Prepare isolated configuration and child-script paths for each test.

        Returns:
            None: Registers temporary-directory cleanup and the training-entry replacement.
        """
        temporary = tempfile.TemporaryDirectory(prefix="search launcher ")
        self.addCleanup(temporary.cleanup)
        self.root: Path = Path(temporary.name)
        self.child: Path = self.root / "training child.py"
        shutil.copyfile(TEST_ROOT / "helpers" / "search_launcher_child.py", self.child)
        self.output: Path = self.root / "experiment results"
        self.config: Path = self.root / "search config.yaml"
        patcher = mock.patch.object(search, "MAIN_PY_PATH", str(self.child))
        patcher.start()
        self.addCleanup(patcher.stop)
        presets = mock.patch.object(search, "load_presets", load_child_presets)
        presets.start()
        self.addCleanup(presets.stop)
        self.write_config()

    def write_config(self, **grid: Any) -> Dict[str, Any]:
        """Write a small grid with real CLI flags and a deliberately awkward string value.

        Args:
            **grid: Overrides for grid-search values, including scalar or list parameters.

        Returns:
            Dict[str, Any]: The serialized search mapping for optional plotting changes.
        """
        settings = {
            "grid-search": {
                "--config": ["qmix", "vdn"],
                "output": str(self.output),
                "label": 'agent "A" & B; $(literal) / path with spaces',
                **grid,
            },
            "grid-search-groups": {
                "environment": [{"--env-config": "gymma"}, {"env_args.key": "fixture"}],
            },
        }
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        return settings

    def invoke(
        self, arguments: Sequence[str], seeds: Optional[int] = 2, plot: bool = False
    ) -> Result:
        """Invoke the real Click tree with deterministic grid ordering.

        Args:
            arguments: Subcommand and any command-specific options.
            seeds: Requested CLI count. None leaves the option out for YAML/default tests.
            plot: Enable optional plotting in this invocation.

        Returns:
            Result: Click output, exit status and any exception raised by the command.
        """
        return CliRunner().invoke(
            search.cli,
            [
                "run",
                "--config",
                str(self.config),
                "--no-shuffle",
                "--yes",
                *(["--seeds", str(seeds)] if seeds is not None else []),
                "--plot" if plot else "--no-plot",
                *arguments,
            ],
        )

    def records(self) -> List[Dict[str, Any]]:
        """Read records written by the actual child processes.

        Returns:
            List[Dict[str, Any]]: Complete per-experiment JSON records in filename order.
        """
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.output.glob("*.json"))
        ]

    def child_command(self, name: str, *overrides: str) -> List[str]:
        """Prepare one executable argument vector for scheduler lifecycle checks.

        Args:
            name: Unique hypergroup used to identify this child record.
            *overrides: Additional fixture options such as delay, exit_code or hang.

        Returns:
            List[str]: Production argv with an explicit interpreter and an intact output path.
        """
        return search._build_command(
            ["output=" + str(self.output), "hypergroup=" + name, *overrides]
        )

    def test_single_selects_first_and_last_combinations(self) -> None:
        """Select a combination from the context's list, preserving options and seed ordering.

        Returns:
            None: Only the two requested experiments execute; spaces, quotes and shell
                metacharacters survive literally, using the current interpreter without PATH.
        """
        with mock.patch.dict(os.environ, {"PATH": ""}):
            for index in (0, 3):
                result = self.invoke(["single", str(index)])
                self.assertEqual(result.exit_code, 0, result.output)
        records = self.records()
        self.assertEqual(len(records), 2)
        for record, algorithm, seed in zip(records, ("qmix", "vdn"), (0, 1)):
            arguments = record["arguments"]
            self.assertEqual(arguments[:3], ["--config=" + algorithm, "--env-config=gymma", "with"])
            self.assertIn("seed=" + str(seed), arguments)
            self.assertIn('label=agent "A" & B; $(literal) / path with spaces', arguments)
            self.assertIn("output=" + str(self.output), arguments)
            self.assertEqual(
                os.path.realpath(record["executable"]),
                os.path.realpath(sys.executable),
            )

    def test_local_search_runs_all_combinations_with_bounded_parallelism(self) -> None:
        """Observe real child overlap while enforcing the configured concurrent-job limit.

        Returns:
            None: Four combinations execute exactly once; two overlap, none exceed the cap,
                and all children finish before locally returns success.
        """
        self.write_config(delay=1)
        result = self.invoke(["locally", "--cpus", "2"])
        self.assertEqual(result.exit_code, 0, result.output)
        records = self.records()
        self.assertEqual(len(records), 4)
        events = sorted(
            event
            for record in records
            for event in ((record["started"], 1), (record["ended"], -1))
        )
        active = maximum = 0
        for _, change in events:
            active += change
            maximum = max(maximum, active)
        self.assertEqual(active, 0)
        self.assertEqual(maximum, 2)
        self.assertIn("Experiment exit codes: [0, 0, 0, 0]", result.output)

    def test_local_failures_are_reported_before_plotting(self) -> None:
        """Finish the selected grid and report failed indices without plotting incomplete data.

        Returns:
            None: The CLI exits unsuccessfully, retains each child status and omits plotting.
        """
        settings = self.write_config(**{"--config": "qmix", "exit_code": [0, 7]})
        settings["plotting"] = {"env_name": "fixture"}
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        plots = ModuleType("pymarlzooplus.utils.plotting.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock()
        with mock.patch.dict(sys.modules, {plots.__name__: plots}):
            result = self.invoke(["locally", "--cpus", "2"], seeds=1, plot=True)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Failed combinations: 1 (exit 7)", result.output)
        self.assertEqual(len(self.records()), 2)
        plots.plot_multiple_experiment_results.assert_not_called()

    def test_single_failure_returns_nonzero_with_child_status(self) -> None:
        """Expose a failed single experiment to callers and CI.

        Returns:
            None: The reported status belongs to the selected child rather than Click success.
        """
        self.write_config(exit_code=9)
        result = self.invoke(["single", "0"])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Combination 0 failed with exit status 9", result.output)
        self.assertEqual(len(self.records()), 1)

    def test_stdin_configuration_remains_open_during_execution(self) -> None:
        """Read search YAML from stdin without taking ownership of the caller's input.

        Returns:
            None: The selected real child runs after YAML loading while stdin remains open.
        """
        real_work = search.work

        def check_stdin(command: Sequence[str]) -> int:
            """Check input ownership before starting the selected experiment.

            Args:
                command: The original training argument vector prepared by the launcher.

            Returns:
                int: The real subprocess exit status after confirming stdin is open.
            """
            self.assertFalse(sys.stdin.closed)
            return real_work(command)

        with mock.patch.object(search, "work", side_effect=check_stdin):
            result = CliRunner().invoke(
                search.cli,
                ["run", "--config", "-", "--no-shuffle", "--seeds", "1", "single", "0"],
                input=self.config.read_text(encoding="utf-8"),
            )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(self.records()), 1)

    def test_scheduler_preserves_input_order_when_completion_order_differs(self) -> None:
        """Associate exit statuses with search indices rather than completion order.

        Returns:
            None: A slow failing child remains result zero even when result one finishes first.
        """
        statuses = search._run_commands(
            [
                self.child_command("slow", "delay=1", "exit_code=7"),
                self.child_command("fast", "delay=0", "exit_code=0"),
            ],
            cpus=2,
        )
        self.assertEqual(statuses, [7, 0])
        records = self.records()
        self.assertLess(records[0]["ended"], records[1]["ended"])

    def test_single_core_and_unknown_cpu_count_choose_one_process(self) -> None:
        """Keep the default valid even when there is no CPU left to reserve.

        Returns:
            None: Both operating-system boundary values run real searches successfully.
        """
        for count in (1, None):
            with self.subTest(cpu_count=count), mock.patch.object(
                search.os,
                "cpu_count",
                return_value=count,
            ):
                self.assertEqual(search._default_cpus(), 1)
                result = self.invoke(["locally"], seeds=1)
                self.assertEqual(result.exit_code, 0, result.output)

    def test_invalid_cli_values_never_launch_children(self) -> None:
        """Reject nonpositive counts and out-of-range indices before creating any processes.

        Returns:
            None: Click identifies invalid arguments, no search work is submitted, and
                opened YAML streams close before the rejected invocation returns.
        """
        cases = [
            (["locally", "--cpus", "0"], 1),
            (["locally", "--cpus", "-2"], 1),
            (["single", "0"], 0),
            (["single", "0"], -1),
            (["single", "--", "-1"], 1),
            (["single", "2"], 1),
        ]
        real_open_stream = click_utils.open_stream
        streams: List[TextIO] = []

        def tracked_open_stream(
            filename: str,
            *args: Any,
            **kwargs: Any,
        ) -> Tuple[TextIO, bool]:
            """Record real Click file handles without changing their ownership or lifecycle.

            Args:
                filename: Configuration path supplied by Click's file parameter.
                *args: Positional open-stream settings passed through unchanged.
                **kwargs: Encoding, mode and other settings passed through unchanged.

            Returns:
                Tuple[TextIO, bool]: The original stream and Click's ownership flag.
            """
            stream, owned = real_open_stream(filename, *args, **kwargs)
            if owned:
                streams.append(stream)
                self.addCleanup(stream.close)
            return stream, owned

        with mock.patch.object(search, "_run_commands") as launch, mock.patch.object(
            click_utils,
            "open_stream",
            side_effect=tracked_open_stream,
        ), mock.patch("click.types.open_stream", side_effect=tracked_open_stream):
            for arguments, seeds in cases:
                with self.subTest(arguments=arguments, seeds=seeds):
                    streams.clear()
                    result = self.invoke(arguments, seeds=seeds)
                    self.assertEqual(result.exit_code, 2, result.output)
                    if seeds > 0:
                        self.assertTrue(streams)
                    self.assertTrue(all(stream.closed for stream in streams))
            launch.assert_not_called()

    def test_declined_confirmation_never_launches_children(self) -> None:
        """Preserve the existing interactive launch confirmation.

        Returns:
            None: Declining the prompt aborts before allocating any subprocess resources.
        """
        with mock.patch.object(search, "_run_commands") as launch:
            result = CliRunner().invoke(
                search.cli,
                ["run", "--config", str(self.config), "--no-plot", "locally", "--cpus", "1"],
                input="n\n",
            )
            self.assertNotEqual(result.exit_code, 0)
            launch.assert_not_called()

    def test_seed_sources_share_one_group_per_setting(self) -> None:
        """Check custom ordering, counts and backward-compatible defaults via Click."""
        for yaml_seeds, cli_count, expected in (
            ([42, 0, 123, 4294967295], None, [42, 0, 123, 4294967295]),
            (2, None, [0, 1]),
            (None, 5, [0, 1, 2, 3, 4]),
            (None, None, [0, 1, 2]),
        ):
            with self.subTest(yaml_seeds=yaml_seeds, cli_count=cli_count):
                settings = self.write_config()
                if yaml_seeds is not None:
                    settings["seeds"] = yaml_seeds
                self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
                with mock.patch.object(search, "_run_commands", return_value=[]) as launch:
                    result = self.invoke(["locally"], seeds=cli_count)
                self.assertEqual(result.exit_code, 0, result.output)
                commands = launch.call_args.args[0]
                self.assertEqual(len(commands), 2 * len(expected))
                for index, command in enumerate(commands):
                    group, offset = divmod(index, len(expected))
                    self.assertIn(f"hypergroup=hp_grp_{group}", command)
                    flags = [value for value in command if value.startswith("seed=")]
                    self.assertEqual(flags, [f"seed={expected[offset]}"])

    def test_single_uses_explicit_yaml_seed_at_selected_index(self) -> None:
        """Verify the actual child receives its custom seed after the setting expands."""
        settings = self.write_config()
        settings["seeds"] = [9001, 17]
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        result = self.invoke(["single", "3"], seeds=None)
        self.assertEqual(result.exit_code, 0, result.output)
        (record,) = self.records()
        self.assertIn("seed=17", record["arguments"])
        self.assertIn("hypergroup=hp_grp_1", record["arguments"])

    def test_seed_errors_stop_before_launch(self) -> None:
        """Reject conflicting sources, invalid integers and hidden grid overrides."""
        with mock.patch.object(search, "_run_commands") as launch:
            for value in (None, 0, -1, True, 2.5, "3", [], [False], [-1], [2**32], [42, 42]):
                with self.subTest(seeds=value):
                    settings = self.write_config()
                    settings["seeds"] = value
                    self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
                    result = self.invoke(["locally"], seeds=None)
                    self.assertEqual(result.exit_code, 2, result.output)
                    self.assertIn("seeds", result.output)

            for value in (3, [0, 1, 2]):
                settings = self.write_config()
                settings["seeds"] = value
                self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
                result = self.invoke(["locally"], seeds=3)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn("--seeds", result.output)

            for key, value in (("seed", 7), ("env_args.seed", [7, 8]), ("env_args", {"seed": 7})):
                for grouped in (False, True):
                    with self.subTest(key=key, grouped=grouped):
                        settings = self.write_config()
                        if grouped:
                            settings["grid-search-groups"]["environment"].append({key: value})
                        else:
                            settings["grid-search"][key] = value
                        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
                        result = self.invoke(["locally"], seeds=None)
                        self.assertEqual(result.exit_code, 2, result.output)
                        self.assertIn("top-level seeds", result.output)
            launch.assert_not_called()

    def test_exclusion_errors_and_empty_search_stop_before_launch(self) -> None:
        """Reject malformed rules, unknown keys and searches with no survivors.

        Returns:
            None. Each CLI command reports the cause without starting any process.
        """
        settings = self.write_config()
        cases = (
            (False, "exclude"),
            ({"--config": "qmix"}, "exclude"),
            (["qmix"], "exclude"),
            ([{}], "exclude"),
            ([{12: "qmix"}], "exclude"),
            ([{"--config": "vdn"}, {"env_args.typo": 1}], "env_args.typo"),
            ([{"seed": 0}], "seed"),
            ([{"env_args.key": "fixture"}], "No valid combinations"),
        )
        with mock.patch.object(search, "_run_commands") as launch, mock.patch.object(
            search, "work"
        ) as single:
            for rules, message in cases:
                settings["exclude"] = rules
                self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
                for command in (["locally"], ["single", "0"]):
                    with self.subTest(rules=rules, command=command):
                        result = self.invoke(command)
                        self.assertNotEqual(result.exit_code, 0, result.output)
                        self.assertIn(message, result.output.split("Error:")[-1])
            launch.assert_not_called()
            single.assert_not_called()

    def test_exclusions_preserve_exact_values_and_missing_group_keys(self) -> None:
        """Keep absent options distinct from null and boolean values distinct from zero.

        Returns:
            None. Disabled filters preserve order. Filtering applies to whole
            settings while keeping literal strings and custom seeds intact.
        """
        settings = {
            "grid-search": {"label": "a=b", "flag": [False, 0]},
            "grid-search-groups": {
                "first": [{"--config": "qmix"}, {"mixer": None}],
                "second": [{"--config": "vdn"}],
            },
            "seeds": [17, 3],
        }
        original = search._compute_combinations(settings, False)
        for disabled in (None, []):
            settings["exclude"] = disabled
            self.assertEqual(search._compute_combinations(settings, False), original)
        settings["exclude"] = [{"mixer": None}, {"flag": False, "label": "a=b"}]
        self.assertEqual(
            search._compute_combinations(settings, False),
            [
                ["hypergroup=hp_grp_0", "label=a=b", "flag=0", "--config=vdn", f"seed={seed}"]
                for seed in (17, 3)
            ],
        )

    def test_grid_only_repeats_each_setting_for_every_seed(self) -> None:
        """Omitting grouped alternatives leaves the independent grid intact."""
        settings = {"grid-search": {"lr": [0.1, 0.2]}, "grid-search-groups": {}}
        combinations = search._compute_combinations(settings, False, 2)
        self.assertEqual(len(combinations), 4)
        for index, value in enumerate((0.1, 0.2)):
            for seed in range(2):
                self.assertEqual(
                    combinations[index * 2 + seed],
                    [f"hypergroup=hp_grp_{index}", f"lr={value}", f"seed={seed}"],
                )

    def test_invalid_yaml_and_empty_grid_never_launch_children(self) -> None:
        """Report unreadable configuration and empty products before launching experiments.

        Returns:
            None: Invalid YAML/schema and a grid with no combinations all return errors.
        """
        for contents in (
            "[invalid",
            "[]",
            "grid-search: {}\n",
            "grid-search: {}\ngrid-search-groups: {}\n",
        ):
            with self.subTest(contents=contents), mock.patch.object(
                search,
                "_run_commands",
            ) as launch:
                self.config.write_text(contents, encoding="utf-8")
                result = self.invoke(["locally"])
                self.assertNotEqual(result.exit_code, 0)
                launch.assert_not_called()

    def test_excluded_algorithm_is_absent_from_children_and_plots(self) -> None:
        """Filter a shared algorithm selector using a dotted option from a group.

        Returns:
            None. Only VDN runs in the child processes and reaches the plotter.
        """
        settings = self.write_config()
        settings["exclude"] = [{"--config": "qmix", "env_args.key": "fixture"}]
        settings["plotting"] = {
            "env_name": "fixture",
            "base_save_path": str(self.root / "plots"),
        }
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        plots = ModuleType("pymarlzooplus.utils.plotting.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock()
        with mock.patch.dict(sys.modules, {plots.__name__: plots}):
            result = self.invoke(["locally", "--cpus", "1"], plot=True)
        self.assertEqual(result.exit_code, 0, result.output)
        records = self.records()
        self.assertEqual(len(records), 2)
        for seed, record in enumerate(records):
            self.assertIn("--config=vdn", record["arguments"])
            self.assertIn("hypergroup=hp_grp_0", record["arguments"])
            self.assertIn(f"seed={seed}", record["arguments"])
        plots.plot_multiple_experiment_results.assert_called_once()
        kwargs = plots.plot_multiple_experiment_results.call_args.kwargs
        self.assertEqual(kwargs["algo_names"], ["VDN"])

    def test_plotting_uses_scalar_algorithm_only_after_success(self) -> None:
        """Keep aggregate plotting functional for a scalar algorithm selection.

        Returns:
            None: Plotting receives one algorithm and the configured paths after children exit.
        """
        settings = self.write_config(**{"--config": "qmix"})
        settings["plotting"] = {
            "env_name": "lbforaging:fixture",
            "base_sacred_path": str(self.root / "sacred"),
            "base_save_path": str(self.root / "plots"),
        }
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        plots = ModuleType("pymarlzooplus.utils.plotting.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock()
        with mock.patch.dict(sys.modules, {plots.__name__: plots}):
            result = self.invoke(["locally", "--cpus", "1"], seeds=1, plot=True)
        self.assertEqual(result.exit_code, 0, result.output)
        plots.plot_multiple_experiment_results.assert_called_once()
        kwargs = plots.plot_multiple_experiment_results.call_args.kwargs
        self.assertEqual(kwargs["algo_names"], ["QMIX"])
        for record in self.records():
            self.assertIn("search_id=" + kwargs["search_id"], record["arguments"])
            self.assertIn("search_sacred_path=" + str(self.root / "sacred"), record["arguments"])
        self.assertEqual(
            kwargs["paths_to_results"],
            [str(self.root / "sacred" / "qmix" / "lbforaging%3Afixture")],
        )

    def test_plotting_uses_each_explicit_training_root(self) -> None:
        """Share grid output overrides with the children and the aggregate plotter.

        Returns:
            None. Absolute paths containing spaces or equals signs survive as one
            argument, and distinct roots never overwrite the same plot directory.
        """
        roots = [str(self.root / "trial one"), str(self.root / "trial=two")]
        settings = self.write_config(local_results_path=roots)
        settings["plotting"] = {
            "env_name": "fixture",
            "base_sacred_path": "./results/sacred",
            "base_save_path": str(self.root / "plots"),
        }
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        plots = ModuleType("pymarlzooplus.utils.plotting.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock()
        with mock.patch.dict(sys.modules, {plots.__name__: plots}):
            result = self.invoke(["locally", "--cpus", "2"], seeds=1, plot=True)
        self.assertEqual(result.exit_code, 0, result.output)
        calls = plots.plot_multiple_experiment_results.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({call.kwargs["path_to_save"] for call in calls}), 2)
        for root, call in zip(roots, calls):
            self.assertEqual(
                call.kwargs["paths_to_results"],
                [str(Path(root) / "sacred" / name / "fixture") for name in ("qmix", "vdn")],
            )
        records = self.records()
        self.assertEqual(len(records), 4)
        for record in records:
            options = dict(a.split("=", 1) for a in record["arguments"] if "=" in a)
            self.assertEqual(
                Path(options["search_sacred_path"]), Path(options["local_results_path"]) / "sacred"
            )

    def test_plot_errors_propagate_after_successful_training(self) -> None:
        """A successful child cannot mask a failure to read the requested results."""
        settings = self.write_config(**{"--config": "qmix"})
        settings["plotting"] = {
            "env_name": "lbforaging:fixture",
            "base_sacred_path": str(self.root / "sacred"),
            "base_save_path": str(self.root / "plots"),
        }
        self.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        plots = ModuleType("pymarlzooplus.utils.plotting.plot_utils")
        plots.plot_multiple_experiment_results = mock.Mock(side_effect=OSError("bad plot"))
        with mock.patch.dict(sys.modules, {plots.__name__: plots}):
            result = self.invoke(["locally", "--cpus", "1"], seeds=1, plot=True)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Plotting failed: bad plot", result.output)

    def test_spawn_failure_reaps_an_already_started_experiment(self) -> None:
        """Clean up active experiments when a later executable cannot start.

        Returns:
            None: The launch error names its combination and the existing direct child is reaped.
        """
        real_start = search._start_process
        children: List[search._Experiment] = []

        def tracked_start(arguments: Sequence[str]) -> search._Experiment:
            """Record real children created by the production scheduler.

            Args:
                arguments: Executable and argument list forwarded without alteration.

            Returns:
                search._Experiment: Real child retained for a post-failure assertion.
            """
            process = real_start(arguments)
            children.append(process)
            return process

        with mock.patch.object(search, "_start_process", side_effect=tracked_start):
            with self.assertRaisesRegex(click.ClickException, "Cannot start combination 1"):
                search._run_commands(
                    [
                        self.child_command("active", "hang=True"),
                        [str(self.root / "missing executable")],
                    ],
                    cpus=2,
                )
        self.assertTrue(children)
        self.assertTrue(all(child.poll() is not None for child in children))

    def test_interrupt_stops_training_and_descendant_worker(self) -> None:
        """Stop stubborn training and worker processes before propagating an interruption.

        Returns:
            None: The parent is reaped and both live listening sockets disappear; POSIX
                requires group escalation and Windows requires descendant-aware termination.
        """
        real_start = search._start_process
        children: List[search._Experiment] = []
        records: List[Dict[str, Any]] = []

        def interrupt_after_ready(arguments: Sequence[str]) -> search._Experiment:
            """Interrupt the second launch only after the first experiment's worker is ready.

            Args:
                arguments: Production argv or the deliberate interruption marker.

            Returns:
                search._Experiment: Real process handle when the launch is not interrupted.

            Raises:
                KeyboardInterrupt: Both parent and descendant are alive at the second launch.
                AssertionError: The controlled fixture fails to start within its bounded deadline.
            """
            if arguments[0] == "interrupt-after-ready":
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    records[:] = self.records()
                    if len(records) == 2:
                        raise KeyboardInterrupt
                    time.sleep(0.02)
                self.fail("Training and descendant worker did not both become ready")
            process = real_start(arguments)
            children.append(process)
            return process

        started = time.monotonic()
        with mock.patch.object(search, "_start_process", side_effect=interrupt_after_ready):
            with self.assertRaises(KeyboardInterrupt):
                search._run_commands(
                    [
                        self.child_command("parent", "hang=True", "spawn_worker=True"),
                        ["interrupt-after-ready"],
                    ],
                    cpus=2,
                )
        self.assertLess(time.monotonic() - started, 20)
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertEqual(len(records), 2)
        for record in records:
            with self.assertRaises(OSError):
                with socket.create_connection(("127.0.0.1", record["port"]), timeout=0.2):
                    self.fail("A stopped training process or worker still accepts connections")

    @unittest.skipUnless(os.name == "nt", "Windows job assignment is platform-specific")
    def test_denied_job_assignment_reaps_child_before_training_starts(self) -> None:
        """Verify rollback when a Windows host refuses to isolate the training process.

        Returns:
            None: The real child is stopped without executing the training script. A
            duplicate handle lets the test verify termination after launcher cleanup.
        """
        import _winapi
        import ctypes

        owner = _winapi.GetCurrentProcess()
        observed: List[int] = []

        def deny_assignment(job: int, child: int) -> int:
            """Keep an independent child handle and simulate a refused assignment.

            Args:
                job: Private Windows job created by the launcher.
                child: Suspended process handle whose lifetime the launcher owns.

            Returns:
                int: Zero with the Windows access-denied error set.
            """
            duplicate = _winapi.DuplicateHandle(
                owner,
                child,
                owner,
                0,
                False,
                _winapi.DUPLICATE_SAME_ACCESS,
            )
            self.addCleanup(_winapi.CloseHandle, duplicate)
            observed.append(duplicate)
            ctypes.set_last_error(5)
            return 0

        with mock.patch.object(
            search._kernel,
            "AssignProcessToJobObject",
            side_effect=deny_assignment,
        ):
            with self.assertRaisesRegex(click.ClickException, "Cannot start combination 0"):
                search._run_commands([self.child_command("denied")], cpus=1)
        self.assertEqual(len(observed), 1)
        self.assertEqual(_winapi.WaitForSingleObject(observed[0], 5000), _winapi.WAIT_OBJECT_0)
        self.assertEqual(self.records(), [])

    @unittest.skipUnless(os.name == "nt", "Windows job handles are platform-specific")
    def test_abrupt_launcher_exit_stops_job_and_releases_inherited_pipes(self) -> None:
        """Stop a live experiment even if the launcher exits without running cleanup.

        Returns:
            None: Both output streams reach the outer process, and the child cannot
            survive the loss of the launcher's private job handle. A finite fallback
            lifetime prevents the deliberately orphaned fixture from hanging CI.
        """
        child = (
            "import pathlib, sys, time\n"
            "print('child stdout', flush=True)\n"
            "print('child stderr', file=sys.stderr, flush=True)\n"
            "pathlib.Path(sys.argv[1]).touch()\n"
            "time.sleep(8)\n"
            "print('child survived', flush=True)\n"
        )
        launcher = (
            "import os, pathlib, sys, time\n"
            "from pymarlzooplus import search\n"
            "experiment = search._start_process([sys.executable, '-c', *sys.argv[1:]])\n"
            "deadline = time.monotonic() + 10\n"
            "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    if time.monotonic() >= deadline: raise TimeoutError('No training marker')\n"
            "    time.sleep(0.02)\n"
            "os._exit(23)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", launcher, child, str(self.root / "ready")],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(result.stdout.strip(), "child stdout")
        self.assertEqual(result.stderr.strip(), "child stderr")

    @unittest.skipUnless(os.name == "nt", "Windows job handles are platform-specific")
    def test_redirected_job_preserves_merged_log_directory_and_environment(self) -> None:
        """Run an experiment as the plotting integration does, with a caller-owned log.

        Returns:
            None: Both output streams share the log, the selected directory and
            environment reach the child, and closing the job leaves the log usable.
        """
        program = (
            "import os, pathlib, sys\n"
            "print(os.environ['SEARCH_FIXTURE'], flush=True)\n"
            "print(pathlib.Path.cwd().name, file=sys.stderr, flush=True)\n"
        )
        with (self.root / "search.log").open("w+", encoding="utf-8") as log:
            with closing(
                search._Experiment(
                    [sys.executable, "-c", program],
                    cwd=self.root,
                    env=dict(os.environ, SEARCH_FIXTURE="experiment"),
                    stdout=log,
                )
            ) as process:
                deadline = time.monotonic() + 10
                while process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(process.poll(), 0)
            log.seek(0)
            self.assertEqual(log.read().splitlines(), ["experiment", self.root.name])

    def test_import_does_not_load_plotting_or_training_dependencies(self) -> None:
        """Keep search preparation usable with only its direct Click and YAML dependencies.

        Returns:
            None: A fresh interpreter imports the launcher without importing optional stacks.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import pymarlzooplus.search; "
                "assert not any(name in sys.modules for name in "
                "('matplotlib', 'pandas', 'torch', 'pymarlzooplus.main'))",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
