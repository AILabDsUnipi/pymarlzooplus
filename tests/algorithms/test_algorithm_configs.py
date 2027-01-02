from __future__ import annotations

import ast
import copy
import importlib
import unittest
from itertools import product
from types import ModuleType, SimpleNamespace
from typing import Any, Tuple
from unittest import mock

import pyro
import torch
import yaml

from tests.components.test_ices_explorer import EXPLORERS
from tests.components.test_prioritized_replay import (
    REGISTRIES,
    ROOT,
    Logger,
    buffers,
    make_data,
    make_learner,
)
from tests.helpers.environment_configs import algorithms
from tests.helpers.import_helpers import isolated_project_imports


def load_config_units() -> Tuple[Any, Any, Any, Any]:
    """Load real validation and selection units without optional environment backends.

    Returns:
        Tuple[Any, Any, Any, Any]: Config utilities, action selectors, QMIX, and QPLEX-Qatten modules.
    """
    packages = {}
    for suffix in ("", ".components", ".utils", ".modules"):
        name = "pymarlzooplus" + suffix
        package = ModuleType(name)
        package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        packages[name] = package
    with isolated_project_imports(packages):
        return tuple(
            importlib.import_module("pymarlzooplus." + name)
            for name in (
                "utils.runtime.config_utils",
                "components.action_selection.selectors",
                "modules.mixers.qmix_mixer",
                "modules.mixers.qplex_qatten_mixer",
            )
        )


config_utils, selectors, qmix_module, qatten_module = load_config_units()
validate_algorithm_config = config_utils.validate_algorithm_config
EpsilonGreedyActionSelector = selectors.EpsilonGreedyActionSelector
SoftPoliciesSelector = selectors.SoftPoliciesSelector
happoController = REGISTRIES["controllers"]["happo_mac"]
qmixMixer = qmix_module.qmixMixer
qplexSimpleAdvantageWeights = qatten_module.qplexSimpleAdvantageWeights


def configured_args(name: str, **overrides: Any) -> SimpleNamespace:
    """Merge the shipped defaults and selected algorithm YAML with focused test overrides.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        overrides (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.

    Returns:
        SimpleNamespace: Merge the shipped defaults and selected algorithm YAML with focused
            test overrides.
    """
    values = yaml.safe_load(
        (ROOT / "pymarlzooplus/config/default.yaml").read_text(encoding="utf-8")
    )
    values.update(
        yaml.safe_load(
            (ROOT / ("pymarlzooplus/config/algs/" + name + ".yaml")).read_text(encoding="utf-8")
        )
    )
    # Environment-provided dimensions and small CPU buffers. In particular, do
    # not inject hidden_dim, optimizer options, or normalization defaults here.
    values.update(
        env="synthetic",  # The fixture supplies arbitrary vectors or images.
        n_agents=2,
        n_actions=3,
        state_shape=6,
        unit_dim=3,
        batch_size=3,
        batch_size_run=3,
        buffer_size=16,
        replay_burn_in_episodes=0,
        episode_limit=4,
        device="cpu",
        device_cnn_modules="cpu",
        use_cuda=False,
        use_cuda_cnn_modules=False,
        emdqn_buffer_size=64,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestAlgorithmConfigs(unittest.TestCase):
    """Check that shipped algorithm settings construct components and reach real optimization
    paths.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Limit PyTorch to one CPU thread for these component tests.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def tearDown(self) -> None:
        """Release per-test resources and reset mutable runtime state before the next test.

        Returns:
            None: No value is returned.
        """
        pyro.clear_param_store()

    def test_all_shipped_configs_pass_validation_without_changes(self) -> None:
        """Accept the actual merged YAML defaults without adding test-only settings.

        Returns:
            None: Assertions fail if a shipped configuration is rejected or mutated.
        """
        defaults = yaml.safe_load((ROOT / "pymarlzooplus/config/default.yaml").read_text())
        for path in sorted((ROOT / "pymarlzooplus/config/algs").glob("*.yaml")):
            with self.subTest(algorithm=path.stem):
                values = {**defaults, **yaml.safe_load(path.read_text())}
                args = SimpleNamespace(**copy.deepcopy(values))
                validate_algorithm_config(args)
                self.assertEqual(vars(args), values)

    def test_critic_type_matches_the_learner_at_startup_and_direct_construction(self) -> None:
        """Exercise every documented critic choice and reject incompatible registry keys.

        Returns:
            None. Shared and independent critics return the required number of values
            per agent. Invalid choices fail before the learner uses its controller.
        """
        values = ("ac_critic", "ac_critic_ns", "cv_critic", "cv_critic_ns")
        actions = ("coma_critic", "coma_critic_ns")
        a2c = ("ia2c", "ia2c_ns", "maa2c", "maa2c_ns", "eoi")
        ppo = ("ippo", "ippo_ns", "mappo", "mappo_ns")
        coma = ("coma", "coma_ns")
        for name in (*a2c, *ppo, *coma):
            base = configured_args(name)
            scheme, groups, batch, _ = make_data(base, count=2)
            allowed = actions if name in coma else values
            width = base.n_actions if name in coma else 1
            for kind in (*values, *actions, "magic_critic", "typo", None):
                with self.subTest(name=name, critic_type=kind):
                    args = copy.copy(base)
                    args.critic_type = kind
                    if kind in allowed:
                        validate_algorithm_config(args)
                        _, learner, _ = make_learner(args, scheme, groups)
                        with torch.no_grad():
                            predictions = learner.critic(batch)
                        self.assertEqual(
                            predictions.shape,
                            (batch.batch_size, batch.max_seq_length, args.n_agents, width),
                        )
                        self.assertTrue(torch.isfinite(predictions).all())
                        continue

                    with self.assertRaisesRegex(AssertionError, "critic_type") as startup:
                        validate_algorithm_config(args)
                    message = str(startup.exception)
                    self.assertIn(args.learner, message)
                    self.assertIn(repr(kind), message)
                    for option in allowed:
                        self.assertIn(option, message)
                    with self.assertRaisesRegex(AssertionError, "critic_type") as direct:
                        REGISTRIES["learners"][args.learner](mock.sentinel.mac, {}, Logger(), args)
                    self.assertEqual(str(direct.exception), message)

        # EOI shares one YAML file. Only MAA2C builds a separate value critic.
        qmix = configured_args(
            "eoi",
            learner="q_learner",
            agent_output_type="q",
            action_selector="epsilon_greedy",
        )
        del qmix.critic_type
        validate_algorithm_config(qmix)
        scheme, groups, _, _ = make_data(qmix)
        make_learner(qmix, scheme, groups)

    def test_observation_flags_cannot_change_layout_by_implicit_conversion(self) -> None:
        """Check all declared observation switches and direct policy construction.

        Returns:
            None. Every preset rejects nonbooleans for its own fields.
            A direct controller cannot allocate a different input width by
            interpreting a quoted False as an enabled feature.
        """
        directory = ROOT / "pymarlzooplus" / "config"
        defaults = yaml.safe_load((directory / "default.yaml").read_text(encoding="utf-8"))
        for path in sorted((directory / "algs").glob("*.yaml")):
            preset = yaml.safe_load(path.read_text(encoding="utf-8"))
            base = SimpleNamespace(**{**defaults, **preset})
            validate_algorithm_config(base)
            for key in ("obs_agent_id", "obs_last_action", "obs_individual_obs"):
                if key not in vars(base):
                    continue
                for value in ("False", 0, 1, None):
                    with self.subTest(name=path.stem, key=key, value=value):
                        args = copy.copy(base)
                        setattr(args, key, value)
                        with self.assertRaisesRegex(AssertionError, key):
                            validate_algorithm_config(args)

        for name in ("qmix", "iql_ns", "maddpg"):
            args = configured_args(name)
            scheme, groups, _, _ = make_data(args)
            for key in ("obs_agent_id", "obs_last_action"):
                with self.subTest(name=name, key=key), mock.patch.object(args, key, "False"):
                    with self.assertRaisesRegex(AssertionError, key):
                        REGISTRIES["controllers"][args.mac](scheme, groups, args)

    def test_individual_observation_option_follows_the_selected_critic(self) -> None:
        """Check startup and direct construction with default and swapped critics.

        Returns:
            None. Communication presets omit the switch, local critics require
            False, and centralized critics still accept both input layouts.
        """
        for name in ("commformer", "magic"):
            self.assertFalse(hasattr(configured_args(name), "obs_individual_obs"))
            for value in (False, True):
                with self.subTest(name=name, value=value):
                    args = configured_args(name, obs_individual_obs=value)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, "obs_individual_obs"):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, "obs_individual_obs"):
                        make_learner(args, scheme, groups)

        for kind in ("ac_critic", "cv_critic"):
            with self.subTest(name="magic", critic=kind):
                args = configured_args("magic", critic_type=kind)
                scheme, groups, _, _ = make_data(args)
                with self.assertRaisesRegex(AssertionError, "magic_critic"):
                    validate_algorithm_config(args)
                with self.assertRaisesRegex(AssertionError, "magic_critic"):
                    make_learner(args, scheme, groups)

        for name in ("ia2c", "ia2c_ns", "ippo", "ippo_ns", "mappo", "maa2c_ns", "eoi"):
            suffix = "_ns" if name.endswith("_ns") else ""
            for kind in ("ac_critic", "cv_critic"):
                with self.subTest(name=name, critic=kind):
                    args = configured_args(name, critic_type=kind + suffix)
                    self.assertIs(args.obs_individual_obs, False)
                    validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    make_learner(args, scheme, groups)
                    args.obs_individual_obs = True
                    if kind == "cv_critic":
                        validate_algorithm_config(args)
                        make_learner(args, scheme, groups)
                    else:
                        with self.assertRaisesRegex(AssertionError, "obs_individual_obs"):
                            validate_algorithm_config(args)
                        with self.assertRaisesRegex(AssertionError, "obs_individual_obs"):
                            make_learner(args, scheme, groups)

        qmix = configured_args(
            "eoi",
            learner="q_learner",
            agent_output_type="q",
            action_selector="epsilon_greedy",
            obs_individual_obs=True,
        )
        with self.assertRaisesRegex(AssertionError, "obs_individual_obs"):
            validate_algorithm_config(qmix)
        scheme, groups, _, _ = make_data(qmix)
        with self.assertRaisesRegex(AssertionError, "obs_individual_obs"):
            make_learner(qmix, scheme, groups)

    def test_emc_integration_config_passes_validation(self) -> None:
        """Validate the real EMC smoke-test overrides without helper defaults masking errors.

        Returns:
            None: Checks that the small replay configuration is valid and every override
                names an existing setting in the merged YAML configuration.
        """
        test_config = algorithms["EMC"]
        defaults = yaml.safe_load((ROOT / "pymarlzooplus/config/default.yaml").read_text())
        algorithm = yaml.safe_load(
            (ROOT / "pymarlzooplus/config/algs" / (test_config["config"] + ".yaml")).read_text()
        )
        configured = {**defaults, **algorithm}
        overrides = test_config["algo_args"]
        args = SimpleNamespace(**copy.deepcopy({**configured, **overrides}))
        validate_algorithm_config(args)
        self.assertFalse(
            overrides.keys() - configured.keys(),
            "EMC smoke-test overrides must use current configuration names",
        )

    def test_incompatible_settings_fail_with_actionable_messages(self) -> None:
        """Reject configurations that would otherwise fail during collection or learning.

        Returns:
            None: Assertions check the setting named in each failure message.
        """
        cases = [
            ("happo", {"agent_output_type": "q"}, "agent_output_type"),
            ("qmix", {"agent_output_type": "pi_logits"}, "agent_output_type"),
            ("qmix", {"action_selector": "soft_policies"}, "action_selector"),
            ("happo", {"action_selector": "multinomial"}, "action_selector"),
            ("happo", {"runner": "episode"}, "parallel"),
            ("happo", {"extra_in_buffer": ["values"]}, "extra_in_buffer"),
            ("mat_dec", {"extra_in_buffer": []}, "extra_in_buffer"),
            ("happo", {"use_rnn_critic": False}, "recurrence"),
            ("happo", {"use_rnn": False, "use_rnn_critic": False}, "extra_in_buffer"),
            ("happo", {"data_chunk_length": 0}, "data_chunk_length"),
            ("happo", {"obs_last_action": True}, "obs_last_action"),
            ("happo", {"standardise_rewards": True}, "standardise_rewards"),
            ("mat_dec", {"use_rnn": True}, "use_rnn"),
            ("commformer", {"obs_agent_id": True}, "obs_agent_id"),
            ("commformer", {"ppo_graph_mode": "unknown"}, "ppo_graph_mode"),
            ("magic", {"graph_reuse_mode": "unknown"}, "graph_reuse_mode"),
            ("magic", {"communication_graph_mode": "unknown"}, "communication_graph_mode"),
            ("magic", {"second_scheduler_input": "unknown"}, "second_scheduler_input"),
            ("magic", {"message_encoder": "False"}, "message_encoder"),
            ("magic", {"message_decoder": None}, "message_decoder"),
            ("magic", {"detach_gap": -1}, "detach_gap"),
            ("magic", {"detach_gap": 1.5}, "detach_gap"),
            ("magic", {"detach_gap": True}, "detach_gap"),
            ("magic", {"detach_gap": "10"}, "detach_gap"),
            ("magic", {"test_greedy": "False"}, "test_greedy"),
            ("maddpg", {"critic_type": "maddpg_critic_ns"}, "critic_type"),
            ("maddpg", {"runner": "parallel"}, "episode"),
            ("maddpg_ns", {"obs_agent_id": True}, "obs_agent_id"),
            ("updet", {"obs_agent_id": True}, "obs_agent_id"),
            ("updet", {"obs_individual_obs": True}, "obs_individual_obs"),
            ("updet", {"obs_last_action": True}, "obs_last_action"),
            ("cds", {"use_rnn": False}, "use_rnn"),
            ("emc", {"double_q": False}, "double_q"),
            ("qplex", {"mixer": "dmaq"}, "mixer"),
            ("qplex", {"mixer": "qplex_qatten", "double_q": False}, "double_q"),
            (
                "qplex",
                {"mixer": "qplex_qatten", "use_advantage_attention": "False"},
                "use_advantage_attention",
            ),
            ("cds", {"mask_inactive_agents_in_attention": True}, "mask_inactive_agents"),
            ("ices", {"mixer": "vdn"}, "mixer"),
            ("ices", {"intrinsic_kl_mode": "unknown"}, "intrinsic_kl_mode"),
            ("ices", {"world_lr_decay_mode": "unknown"}, "world_lr_decay_mode"),
            ("eoi", {"eoi_mode": "unknown"}, "eoi_mode"),
            ("eoi", {"eoi_intrinsic_reward_coef": -1}, "eoi_intrinsic_reward_coef"),
            ("eoi", {"eoi_intrinsic_reward_coef": float("nan")}, "eoi_intrinsic_reward_coef"),
            ("eoi", {"eoi_batch_size": 0}, "eoi_batch_size"),
            ("eoi", {"learner": "coma_learner"}, "EOI requires"),
            (
                "eoi",
                {"eoi_mode": "exploration", "eoi_action_override_prob": 1.1},
                "eoi_action_override_prob",
            ),
            (
                "eoi",
                {
                    "learner": "q_learner",
                    "agent_output_type": "q",
                    "action_selector": "epsilon_greedy",
                    "mixer": "vdn",
                },
                "mixer",
            ),
            ("maven", {"has_explorer": False, "explorer": None}, "has_explorer"),
            ("maven", {"mixer": None}, "mixer"),
            ("qmix", {"has_explorer": True}, "has_explorer"),
            ("qmix", {"extra_in_buffer": ["log_probs"]}, "extra_in_buffer"),
            ("qmix", {"batch_size": 17}, "batch_size"),
            ("qmix", {"replay_burn_in_episodes": -1}, "replay_burn_in_episodes"),
            ("qmix", {"training_updates_per_collection": 0}, "training_updates"),
        ]
        for name, changes, message in cases:
            with self.subTest(algorithm=name, changes=changes):
                args = configured_args(name, batch_size_run=1)
                vars(args).update(changes)
                with self.assertRaisesRegex(AssertionError, message):
                    validate_algorithm_config(args)

    def test_target_update_units_and_intervals(self) -> None:
        """Check preset clocks and reject invalid schedules before any optimization.

        Returns:
            None. Shared and non-shared presets agree on the hard-update clock.
            Direct learner construction enforces the same contract as the launcher.
        """
        by_episode = ("qmix", "vdn", "updet")
        by_update = ("iql", "ia2c", "maa2c", "eoi")
        for name in by_episode + by_update:
            unit = "episodes" if name in by_episode else "learner_updates"
            variants = (name,) if name in ("updet", "eoi") else (name, name + "_ns")
            for preset in variants:
                with self.subTest(preset=preset):
                    args = configured_args(preset, batch_size_run=1)
                    self.assertEqual(args.target_update_unit, unit)
                    interval = 0.01 if preset == "ia2c" else 200
                    self.assertEqual(args.target_update_interval_or_tau, interval)
                    validate_algorithm_config(args)
        for name in ("qmix", "maa2c"):
            with self.assertRaisesRegex(AssertionError, "target_update_unit"):
                args = configured_args(name, batch_size_run=1, target_update_unit="critic_updates")
                validate_algorithm_config(args)
        for name in ("qmix", "maa2c", "coma", "coma_ns"):
            args = configured_args(name, batch_size_run=1)
            scheme, groups, _, _ = make_data(args)
            for key, values in (
                ("target_update_unit", ("steps", "episode", None, True)),
                (
                    "target_update_interval_or_tau",
                    (0, -1, True, 1.5, "2", float("inf"), float("nan")),
                ),
            ):
                for value in values:
                    with self.subTest(algorithm=name, key=key, value=value):
                        bad = configured_args(name, batch_size_run=1, **{key: value})
                        with self.assertRaisesRegex(AssertionError, key):
                            validate_algorithm_config(bad)
                        with self.assertRaisesRegex(AssertionError, key):
                            make_learner(bad, scheme, groups)

    def test_return_discounts_and_trace_weights(self) -> None:
        """Check discount and trace endpoints for each type of return.

        Returns:
            None. Reject nonfinite or extrapolating weights before training.
        """
        for name, field in (
            ("qmix", "gamma"),
            ("ia2c", "gamma"),
            ("ippo", "gamma"),
            ("happo", "gae_lambda"),
            ("mat_dec", "gae_lambda"),
            ("commformer", "gae_lambda"),
            ("ices", "td_lambda"),
            ("eoi", "ivf_gamma"),
            ("eoi", "ivf_target_update_coef"),
        ):
            args = configured_args(name, batch_size_run=1)
            if name == "eoi":
                args.eoi_mode = "exploration"
            for value in (True, False, None, "1", -0.01, 1.01, float("inf"), float("nan")):
                with self.subTest(name=name, key=field, value=value):
                    setattr(args, field, value)
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(args)
            for value in (0, 0.5, 1):
                setattr(args, field, value)
                validate_algorithm_config(args)

        for mode in ("reward_shaping", "auxiliary_gradient"):
            args = configured_args(
                "eoi",
                learner="q_learner",
                agent_output_type="q",
                action_selector="epsilon_greedy",
                eoi_mode=mode,
            )
            args.ivf_gamma = args.ivf_target_update_coef = None
            validate_algorithm_config(args)

    def test_active_return_horizons_and_cutoff_flags(self) -> None:
        """Require whole horizons only where the learner counts rewards.

        Returns:
            None. Both PPO estimators apply the cutoff flag. GAE ignores q_nstep.
        """
        for name in ("ia2c", "maa2c_ns", "ippo_ns", "mappo", "eoi"):
            args = configured_args(name, batch_size_run=1)
            if args.learner == "ppo_learner":
                args.advantage_estimator = "gae"
                args.q_nstep = None
                validate_algorithm_config(args)
                with self.assertRaisesRegex(AssertionError, "add_value_last_step"):
                    args.add_value_last_step = "False"
                    validate_algorithm_config(args)
                args.add_value_last_step = False
                args.advantage_estimator = "nstep"
            args.q_nstep = 0
            validate_algorithm_config(args)
            with self.assertRaisesRegex(AssertionError, "add_value_last_step"):
                args.add_value_last_step = 1
                validate_algorithm_config(args)
            args.add_value_last_step = True
            for value in (False, 1.0, 1.5, -1, "2", None):
                with self.subTest(name=name, value=value):
                    args.q_nstep = value
                    with self.assertRaisesRegex(AssertionError, "q_nstep"):
                        validate_algorithm_config(args)

    def test_collection_counts_and_training_schedule(self) -> None:
        """Reject invalid loop bounds and time thresholds before collection starts.

        Returns:
            None. A zero training budget remains valid, and evaluation-only
            modes bypass training schedules that they never execute.
        """
        args = configured_args("qmix", batch_size_run=1)
        invalid = (True, False, None, "1", -1, float("inf"), float("nan"))
        for field in (
            "batch_size_run",
            "batch_size",
            "buffer_size",
            "replay_burn_in_episodes",
            "training_updates_per_collection",
            "test_nepisode",
        ):
            for value in invalid + (0.5, 1.0):
                with self.subTest(field=field, value=value), mock.patch.object(args, field, value):
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(args)

        args.save_model = True
        for field in (
            "t_max",
            "test_interval",
            "log_interval",
            "runner_log_interval",
            "learner_log_interval",
            "save_model_interval",
        ):
            for value in invalid:
                with self.subTest(field=field, value=value), mock.patch.object(args, field, value):
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(args)
        with mock.patch.multiple(
            args,
            t_max=0,
            test_interval=1e5,
            runner_log_interval=0,
            learner_log_interval=0,
            log_interval=0,
            save_model_interval=0,
        ):
            validate_algorithm_config(args)
        with mock.patch.multiple(args, save_model=False, save_model_interval=None):
            validate_algorithm_config(args)
        with mock.patch.object(args, "test_nepisode", 0):
            with self.assertRaisesRegex(AssertionError, "test_nepisode"):
                validate_algorithm_config(args)
        args.test_interval = 0
        with self.assertRaisesRegex(AssertionError, "test_interval"):
            validate_algorithm_config(args)
        args.checkpoint_path = "models"
        for mode in ("evaluate", "save_replay", "save_video"):
            with self.subTest(mode=mode), mock.patch.object(args, mode, True):
                validate_algorithm_config(args)

    def test_opposing_mpe_roles_require_consent_for_both_reward_reductions(self) -> None:
        """Check the training objective for registered MPE tasks and scenario overrides.

        Returns:
            None. Fresh runs and resumes must opt in even when the caller
            explicitly selects a reduction. Cooperative tasks stay available.
        """
        args = configured_args("qmix", env="gymma", batch_size_run=1)
        tasks = (
            "mpe:SimpleAdversary-v0",
            "mpe:SimpleCrypto-v0",
            "mpe:SimplePush-v0",
            "mpe:SimpleTag-v0",
            "mpe:SimpleWorldComm-v0",
            "mpe:SparsePredatorPrey-v0",
            "mpe:SparsePredatorPrey",
            "mpe:SimpleTag",
            "pymarlzooplus.envs.multiagent_particle_envs.mpe:SimplePush-v0",
            "pymarlzooplus.envs.multiagent_particle_envs.mpe:SparsePredatorPrey-v0",
        )
        for key, mode in product(tasks, ("sum", "mean")):
            with self.subTest(key=key, mode=mode):
                args.env_args.update(key=key, reward_scalarisation=mode)
                with self.assertRaisesRegex(ValueError, "allow_mpe_combined_reward=True") as error:
                    validate_algorithm_config(args)
                self.assertIn(key, str(error.exception))
                with mock.patch.object(args, "allow_mpe_combined_reward", True):
                    validate_algorithm_config(args)
                self.assertEqual(args.env_args["reward_scalarisation"], mode)

        args.checkpoint_path = "models"
        with self.assertRaisesRegex(ValueError, "allow_mpe_combined_reward"):
            validate_algorithm_config(args)
        for field in ("evaluate", "save_replay", "save_video"):
            with self.subTest(field=field), mock.patch.object(args, field, True):
                validate_algorithm_config(args)

        args.checkpoint_path = ""
        cooperative = (
            "MultiSpeakerListener",
            "SimpleReference",
            "SimpleSpeakerListener",
            "SimpleSpread-3",
            "DoubleSpread-2ag",
            "ClimbingSpread",
            "CooperativePredatorPrey",
        )
        for task in cooperative:
            args.env_args["key"] = f"mpe:{task}-v0"
            validate_algorithm_config(args)
        for scenario in ("simple_push", "sparse_predator_prey"):
            with self.subTest(scenario=scenario):
                args.env_args.update(key="mpe:SimpleReference-v0", scenario_name=scenario)
                with self.assertRaisesRegex(ValueError, "allow_mpe_combined_reward"):
                    validate_algorithm_config(args)
        args.env_args.update(key="mpe:SimplePush-v0", scenario_name="simple_reference")
        validate_algorithm_config(args)
        args.env_args.update(
            key="mpe:CooperativePredatorPrey-v0",
            scenario_name="sparse_predator_prey",
        )
        with self.assertRaisesRegex(ValueError, "allow_mpe_combined_reward"):
            validate_algorithm_config(args)
        args.env_args.update(
            key="mpe:SparsePredatorPrey-v0",
            scenario_name="cooperative_predator_prey",
        )
        validate_algorithm_config(args)

    def test_predator_progress_requires_a_matching_task_and_learner(self) -> None:
        """Check the training opt-in against the effective scenario and preset.

        Returns:
            None. Only explicit booleans are accepted and an override cannot
            accidentally apply the three-predator layout to another task.
        """
        field = "mpe_predator_prey_progress"
        for name in ("qmix", "updet"):
            args = configured_args(name, env="gymma", batch_size_run=1)
            self.assertIs(args.mpe_predator_prey_progress, False)
            args.env_args["key"] = "mpe:CooperativePredatorPrey-v0"
            args.mpe_predator_prey_progress = True
            validate_algorithm_config(args)
            redraw = "mpe_predator_prey_avoid_initial_capture"
            with mock.patch.dict(args.env_args, {redraw: True}):
                validate_algorithm_config(args)
                args.mpe_predator_prey_progress = False
                validate_algorithm_config(args)
                args.env_args["scenario_name"] = "simple_spread"
                with self.assertRaisesRegex(ValueError, redraw):
                    validate_algorithm_config(args)
            args.mpe_predator_prey_progress = True
            for invalid in (1, "False", None):
                with mock.patch.object(args, field, invalid):
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(args)
            args.env_args["scenario_name"] = "simple_spread"
            with self.assertRaisesRegex(AssertionError, field):
                validate_algorithm_config(args)
            args.env_args.update(
                key="mpe:SimpleReference-v0",
                scenario_name="cooperative_predator_prey",
            )
            validate_algorithm_config(args)
            args.env = "synthetic"
            with self.assertRaisesRegex(AssertionError, field):
                validate_algorithm_config(args)
        other = configured_args("vdn", env="gymma", batch_size_run=1)
        other.env_args["key"] = "mpe:CooperativePredatorPrey-v0"
        other.mpe_predator_prey_progress = True
        with self.assertRaisesRegex(AssertionError, field):
            validate_algorithm_config(other)

    def test_mpe_reward_rules_require_the_matching_scenario_and_explicit_booleans(self) -> None:
        """Validate aliases, overrides and independent training consent.

        Returns:
            None. Only matching reward and reset options are accepted. Proximity
            shaping alone never authorizes a combined objective.
        """
        args = configured_args("qmix", env="gymma", batch_size_run=1)
        spread = "mpe_spread_exclude_self_collisions"
        food = "mpe_world_comm_food_proximity"
        bonus = "mpe_multi_speaker_listener_linear_cutoff"
        redraw = "mpe_multi_speaker_listener_avoid_initial_bonus"
        overlap = "mpe_climbing_spread_require_overlap"
        shared = "mpe_climbing_spread_prefer_shared"
        unique = "mpe_double_spread_unique_agents"
        with mock.patch.dict(args.env_args, {unique: True}):
            for name in ("DoubleSpread-2ag", "DoubleSpread-10ag-v0"):
                args.env_args["key"] = f"mpe:{name}"
                validate_algorithm_config(args)
            args.env_args["scenario_name"] = "simple_spread"
            with self.assertRaisesRegex(ValueError, unique):
                validate_algorithm_config(args)
        args.env_args["key"] = "mpe:MultiSpeakerListener-v0"
        for linear, filtered in product((False, True), repeat=2):
            with mock.patch.dict(args.env_args, {bonus: linear, redraw: filtered}):
                validate_algorithm_config(args)
        for field in (bonus, redraw):
            with mock.patch.dict(args.env_args, {field: True}):
                args.env_args["key"] = "mpe:SimpleSpeakerListener-v0"
                with self.assertRaisesRegex(ValueError, field):
                    validate_algorithm_config(args)
        args.env_args[spread] = True
        for name in ("SimpleSpread", "SimpleSpread-v0", "SimpleSpread-3", "SimpleSpread-8-v0"):
            args.env_args["key"] = f"mpe:{name}"
            validate_algorithm_config(args)
        args.env_args["key"] = "mpe:ClimbingSpread-v0"
        with self.assertRaisesRegex(ValueError, spread):
            validate_algorithm_config(args)
        for field in (overlap, shared):
            with mock.patch.dict(args.env_args, {spread: False, field: True}):
                validate_algorithm_config(args)
                args.env_args["scenario_name"] = "simple_spread"
                with self.assertRaisesRegex(ValueError, field):
                    validate_algorithm_config(args)
        args.env_args["scenario_name"] = "simple_spread"
        validate_algorithm_config(args)
        args.env_args["scenario_name"] = "simple_world_comm"
        args.env_args[spread] = False
        args.env_args[food] = True
        with self.assertRaisesRegex(ValueError, "allow_mpe_combined_reward=True"):
            validate_algorithm_config(args)
        args.allow_mpe_combined_reward = True
        validate_algorithm_config(args)
        for field in (spread, food, bonus, redraw, overlap, shared, unique):
            for value in (0, 1, "True", None):
                with self.subTest(field=field, value=value):
                    with mock.patch.dict(args.env_args, {field: value}):
                        with self.assertRaisesRegex(ValueError, field):
                            validate_algorithm_config(args)

    def test_start_filters_require_matching_tasks_and_training_consent(self) -> None:
        """Validate reset filters before any simulator or worker is created.

        Returns:
            None. Each opt-in is a strict boolean. Filtering a combined
            reward does not authorize training agents with opposing roles.
        """
        args = configured_args("qmix", env="gymma", batch_size_run=1)
        for key, field, opposing in (
            ("mpe:DoubleSpread-4ag-v0", "mpe_double_spread_avoid_positive_start", False),
            ("mpe:ClimbingSpread-v0", "mpe_climbing_spread_avoid_positive_start", False),
            ("mpe:SimpleAdversary-v0", "mpe_simple_adversary_avoid_positive_start", True),
            ("mpe:SimpleTag-v0", "mpe_simple_tag_avoid_positive_start", True),
            ("mpe:SimpleWorldComm-v0", "mpe_world_comm_avoid_positive_start", True),
            ("mpe:SparsePredatorPrey-v0", "mpe_sparse_predator_prey_avoid_initial_capture", True),
        ):
            with self.subTest(key=key), mock.patch.dict(args.env_args, key=key):
                self.assertIs(args.env_args[field], False)
                args.env_args[field] = True
                args.allow_mpe_combined_reward = False
                if opposing:
                    with self.assertRaisesRegex(ValueError, "allow_mpe_combined_reward=True"):
                        validate_algorithm_config(args)
                    args.allow_mpe_combined_reward = True
                validate_algorithm_config(args)
                with mock.patch.dict(args.env_args, scenario_name="simple_reference"):
                    with self.assertRaisesRegex(ValueError, field):
                        validate_algorithm_config(args)
                for invalid in (0, 1, None, "False"):
                    args.env_args[field] = invalid
                    with self.assertRaisesRegex(ValueError, field):
                        validate_algorithm_config(args)

    def test_capture_target_escape_options_are_independent_booleans(self) -> None:
        """Check the Capture Target preset and all escape policy combinations.

        Returns:
            None. Both controls default to False. The launcher accepts each
            combination and rejects non-boolean values before workers start.
        """
        path = ROOT / "pymarlzooplus/config/envs/capturetarget.yaml"
        preset = yaml.safe_load(path.read_text(encoding="utf-8"))
        args = configured_args(
            "qmix",
            env=preset["env"],
            env_args=preset["env_args"],
            batch_size_run=1,
        )
        args.env_args["key"] = "CaptureTarget-6x6-1t-2a-v0"
        fields = ("tgt_wrapped_distance", "tgt_avoid_all_agents")
        for field in fields:
            self.assertIs(args.env_args[field], False)
            for invalid in (0, 1, None, "False"):
                with self.subTest(field=field, value=invalid):
                    with mock.patch.dict(args.env_args, {field: invalid}):
                        with self.assertRaisesRegex(ValueError, field):
                            validate_algorithm_config(args)
        for values in product((False, True), repeat=len(fields)):
            args.env_args.update(zip(fields, values))
            validate_algorithm_config(args)

    def test_capture_target_sensor_and_movement_settings(self) -> None:
        """Validate Capture Target inputs before allocating a simulator.

        Returns:
            None. Sensor and policy switches require booleans. All three
            probabilities support both endpoints and reject invalid values.
        """
        path = ROOT / "pymarlzooplus/config/envs/capturetarget.yaml"
        preset = yaml.safe_load(path.read_text(encoding="utf-8"))
        args = configured_args(
            "qmix",
            env=preset["env"],
            env_args=preset["env_args"],
            batch_size_run=1,
        )
        args.env_args["key"] = "CaptureTarget-6x6-1t-2a-v0"
        for field in ("obs_one_hot", "tgt_avoid_agent"):
            for value in (1, 0, "False", None):
                with self.subTest(field=field, value=value):
                    with mock.patch.dict(args.env_args, {field: value}):
                        with self.assertRaisesRegex(ValueError, field):
                            validate_algorithm_config(args)
        for field in ("target_flick_prob", "agent_trans_noise", "tgt_trans_noise"):
            for value in (True, None, "0.1", -0.1, 1.1, float("inf"), float("nan")):
                with self.subTest(field=field, value=value):
                    with mock.patch.dict(args.env_args, {field: value}):
                        with self.assertRaisesRegex(ValueError, field):
                            validate_algorithm_config(args)
            for value in (0, 1, 0.1):
                with mock.patch.dict(args.env_args, {field: value}):
                    validate_algorithm_config(args)

    def test_box_initial_cell_requires_a_boolean(self) -> None:
        """Check independent Box Pushing reset and movement options before startup.

        Returns:
            None. All sixteen combinations are supported. Numeric substitutes,
            nulls and strings fail validation before workers start.
        """
        path = ROOT / "pymarlzooplus/config/envs/boxpushing.yaml"
        preset = yaml.safe_load(path.read_text(encoding="utf-8"))
        args = configured_args(
            "qmix",
            env=preset["env"],
            env_args=preset["env_args"],
            batch_size_run=1,
        )
        args.env_args["key"] = "BoxPushing-6x6-2a-v0"
        fields = (
            "random_init",
            "observe_initial_cell",
            "avoid_initial_overlap",
            "simultaneous_moves",
        )
        for field in fields:
            self.assertIs(args.env_args[field], field == "random_init")
            for invalid in (0, 1, None, "False"):
                args.env_args[field] = invalid
                with self.subTest(field=field, value=invalid):
                    with self.assertRaisesRegex(ValueError, field):
                        validate_algorithm_config(args)
            args.env_args[field] = False
        for values in product((False, True), repeat=len(fields)):
            args.env_args.update(zip(fields, values))
            validate_algorithm_config(args)

    def test_updet_landmark_ids_are_specific_to_climbing_spread(self) -> None:
        """Validate landmark identities independently of both reward options.

        Returns:
            None. Only explicit booleans are valid. Both the registered name
            and the effective scenario of an overridden Gymma task are checked.
        """
        args = configured_args("updet", env="gymma", batch_size_run=1)
        self.assertIs(args.climbing_spread_landmark_ids, False)
        args.climbing_spread_landmark_ids = True
        with self.assertRaisesRegex(AssertionError, "climbing_spread_landmark_ids"):
            validate_algorithm_config(args)
        for key in ("mpe:ClimbingSpread", "mpe:ClimbingSpread-v0"):
            args.env_args["key"] = key
            for overlap, shared in product((False, True), repeat=2):
                with mock.patch.dict(
                    args.env_args,
                    mpe_climbing_spread_require_overlap=overlap,
                    mpe_climbing_spread_prefer_shared=shared,
                ):
                    validate_algorithm_config(args)
        args.env_args["scenario_name"] = "simple_spread"
        with self.assertRaisesRegex(AssertionError, "climbing_spread_landmark_ids"):
            validate_algorithm_config(args)
        args.env_args.update(key="mpe:SimpleSpread-3-v0", scenario_name="climbing_spread")
        validate_algorithm_config(args)
        for invalid in (1, 0, "True", None):
            args.climbing_spread_landmark_ids = invalid
            with self.assertRaisesRegex(AssertionError, "climbing_spread_landmark_ids"):
                validate_algorithm_config(args)

    def test_run_modes_require_explicit_flags_and_inputs(self) -> None:
        """Check the same execution and output contracts during grid validation.

        Returns:
            None. Malformed switches cannot silently enable an output or select
            standalone evaluation. Only a recording needs a video frame rate.
        """
        args = configured_args("qmix", batch_size_run=1)
        for field in (
            "allow_mpe_combined_reward",
            "evaluate",
            "save_replay",
            "save_video",
            "render",
            "save_model",
            "save_replay_buffer",
            "use_tensorboard",
        ):
            for value in ("False", "True", 0, 1, None):
                with self.subTest(field=field, value=value), mock.patch.object(args, field, value):
                    with self.assertRaisesRegex(ValueError, field):
                        validate_algorithm_config(args)
        for field in ("evaluate", "save_replay", "save_video"):
            with mock.patch.object(args, field, True):
                with self.assertRaisesRegex(ValueError, "checkpoint_path"):
                    validate_algorithm_config(args)
        for path in (None, False, 0):
            with mock.patch.object(args, "checkpoint_path", path):
                with self.assertRaisesRegex(ValueError, "checkpoint_path"):
                    validate_algorithm_config(args)
        with mock.patch.object(args, "save_replay_buffer", True):
            with self.assertRaisesRegex(ValueError, "save_replay_buffer"):
                validate_algorithm_config(args)
            with mock.patch.object(args, "save_model", True):
                validate_algorithm_config(args)
        args.checkpoint_path = "models"
        args.video_fps = 0
        validate_algorithm_config(args)
        args.save_video = True
        with self.assertRaisesRegex(ValueError, "video_fps"):
            validate_algorithm_config(args)

    def test_checkpoint_step_requires_an_unambiguous_request(self) -> None:
        """Reject ignored step overrides and invalid indices before simulator startup.

        Returns:
            None. Whole numbers in scientific notation remain usable. A positive
            step must point at a checkpoint root even on a training invocation.
        """
        args = configured_args("qmix", batch_size_run=1, load_step=50)
        with self.assertRaisesRegex(ValueError, "load_step.*checkpoint_path"):
            validate_algorithm_config(args)
        args.checkpoint_path = "models"
        for evaluate in (False, True):
            args.evaluate = evaluate
            for step in (-1, False, float("nan"), 0.5):
                with self.subTest(evaluate=evaluate, step=step):
                    args.load_step = step
                    with self.assertRaisesRegex(ValueError, "load_step"):
                        validate_algorithm_config(args)
            args.load_step = 1e5
            validate_algorithm_config(args)

    def test_fixed_clock_target_intervals(self) -> None:
        """Check target settings for learners that do not expose a choice of clock.

        Returns:
            None. Configuration checks and direct construction both reject invalid
            settings before training. Only learners with soft updates accept a tau.
        """
        # The shared helper also builds QTRAN, which has no standalone preset.
        from tests.helpers.component_helpers import small_args

        by_episode = ("cds", "emc", "ices", "maser", "maven", "qplex", "qtran")
        by_update = ("ippo", "ippo_ns", "mappo", "mappo_ns", "maddpg", "maddpg_ns", "commformer")
        invalid = (0, -1, True, False, 1.5, 2.0, "2", None, float("inf"), float("nan"))
        for name in by_episode + by_update:
            args = small_args(name)
            scheme, groups, _, _ = make_data(args)
            if name in by_episode:
                key = "target_update_interval_episodes"
                accepted, rejected = (1, 200), invalid + (0.01, 1.0)
            else:
                key = "target_update_interval_or_tau"
                accepted, rejected = (0.01, 1, 1.0, 200), invalid
            for value in accepted:
                with self.subTest(algorithm=name, value=value):
                    setattr(args, key, value)
                    validate_algorithm_config(args)
                    make_learner(args, scheme, groups)
            for value in rejected:
                with self.subTest(algorithm=name, value=value):
                    setattr(args, key, value)
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(args, scheme, groups)

    def test_policy_presets_use_one_categorical_selector(self) -> None:
        """Check the policy presets and reject the retired selector at both entry points.

        Returns:
            None. Only COMA and EOI need epsilon fields for their separate
            training rules. The policy selector owns no exploration schedule.
        """
        shared = ("coma", "ia2c", "maa2c", "ippo", "mappo")
        presets = shared + tuple(name + "_ns" for name in shared) + ("magic", "eoi")
        for name in presets:
            with self.subTest(name=name):
                args = configured_args(name)
                validate_algorithm_config(args)
                self.assertEqual(args.action_selector, "soft_policies")
                self.assertIsNone(SoftPoliciesSelector(args).epsilon)
                if name not in ("coma", "coma_ns", "eoi"):
                    for key in ("epsilon_start", "epsilon_finish", "epsilon_anneal_time"):
                        self.assertNotIn(key, vars(args))
                if name != "eoi":
                    self.assertNotIn("evaluation_epsilon", vars(args))
                args.action_selector = "multinomial"
                with self.assertRaisesRegex(AssertionError, "soft_policies"):
                    validate_algorithm_config(args)
                with self.assertRaisesRegex(AssertionError, "soft_policies"):
                    REGISTRIES["controllers"][args.mac](None, None, args)

    def test_epsilon_greedy_schedule_validation(self) -> None:
        """Check startup and standalone selection against the same probability bounds.

        Returns:
            None. A valid schedule reaches its endpoint and stays there. Invalid
            settings fail before division or any training or evaluation draws.
        """
        args = configured_args("qmix", batch_size_run=1, epsilon_anneal_time=10)
        for start, finish in ((0, 0), (1, 1), (0.6, 0.6), (0.8, 0.2)):
            with self.subTest(start=start, finish=finish):
                args.epsilon_start = start
                args.epsilon_finish = finish
                args.evaluation_epsilon = 1
                validate_algorithm_config(args)
                selector = EpsilonGreedyActionSelector(args)
                self.assertAlmostEqual(selector.epsilon, start)
                self.assertAlmostEqual(selector.schedule.eval(5), (start + finish) / 2)
                self.assertAlmostEqual(selector.schedule.eval(10), finish)
                self.assertAlmostEqual(selector.schedule.eval(1_000_000), finish)

        base = configured_args("qmix", batch_size_run=1, epsilon_start=0.8)
        invalid = {
            "epsilon_start": (-0.1, 1.1, True, float("nan"), "1"),
            "epsilon_finish": (-0.1, 0.9, False, float("inf"), None),
            "epsilon_anneal_time": (0, -1, 1.5, True, "100"),
            "evaluation_epsilon": (-0.1, 1.5, False, float("nan"), "0"),
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    bad = copy.copy(base)
                    setattr(bad, key, value)
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(bad)
                    with self.assertRaisesRegex(AssertionError, key):
                        EpsilonGreedyActionSelector(bad)

    def test_eoi_epsilon_validation_follows_the_selected_learner(self) -> None:
        """Apply EOI's epsilon schedule only when it selects actions with QMIX.

        Returns:
            None. The MAA2C preset ignores the inactive schedule. Switching to
            QMIX rejects a zero start with the preset's positive finish.
        """
        args = configured_args("eoi", epsilon_start=0.0)
        validate_algorithm_config(args)
        args.learner = "q_learner"
        args.agent_output_type = "q"
        args.action_selector = "epsilon_greedy"
        with self.assertRaisesRegex(AssertionError, "epsilon_finish"):
            validate_algorithm_config(args)
        args.epsilon_finish = 0.0
        validate_algorithm_config(args)

    def test_coma_exploration_schedule_validation(self) -> None:
        """Validate both COMA architectures before launch and during construction.

        Returns:
            None. Both defaults match the paper. Custom endpoints include zero
            and constant schedules. Invalid or retired settings fail explicitly.
        """
        for name in ("coma", "coma_ns"):
            args = configured_args(name)
            self.assertEqual(args.epsilon_start, 0.5)
            self.assertEqual(args.epsilon_finish, 0.02)
            self.assertEqual(args.epsilon_anneal_time, 750)
            self.assertEqual(args.epsilon_anneal_unit, "episodes")
            self.assertNotIn("coma_epsilon_schedule", vars(args))
            scheme, groups, _, _ = make_data(args)
            for start, finish in ((0, 0), (1, 1), (0.8, 0.3)):
                custom = configured_args(
                    name,
                    epsilon_start=start,
                    epsilon_finish=finish,
                    epsilon_anneal_time=1,
                    epsilon_anneal_unit="env_steps",
                )
                validate_algorithm_config(custom)
                make_learner(custom, scheme, groups)
            for key, invalid in (
                ("epsilon_start", -0.1),
                ("epsilon_start", 1.1),
                ("epsilon_start", True),
                ("epsilon_start", float("nan")),
                ("epsilon_finish", -0.01),
                ("epsilon_finish", 0.51),
                ("epsilon_finish", False),
                ("epsilon_finish", float("inf")),
                ("epsilon_finish", "0.01"),
                ("epsilon_anneal_time", 0),
                ("epsilon_anneal_time", -1),
                ("epsilon_anneal_time", 4.5),
                ("epsilon_anneal_time", True),
                ("epsilon_anneal_unit", "steps"),
                ("epsilon_anneal_unit", None),
                ("coma_epsilon_schedule", "pymarl"),
            ):
                with self.subTest(name=name, key=key, invalid=invalid):
                    bad = configured_args(name, **{key: invalid})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(bad)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(bad, scheme, groups)

    def test_coma_critic_modes(self) -> None:
        """Check paper defaults and independently selectable critic and target schedules.

        Returns:
            None. Both entry points reject unknown modes before any training.
        """
        for name in ("coma", "coma_ns"):
            args = configured_args(name)
            self.assertEqual(args.critic_update_mode, "sequential")
            self.assertEqual(args.target_update_unit, "critic_updates")
            self.assertEqual(args.target_update_interval_or_tau, 150)
            for mode in ("sequential", "pymarl_sequential", "batch"):
                for unit in ("episodes", "learner_updates", "critic_updates"):
                    with self.subTest(name=name, mode=mode, unit=unit):
                        args = configured_args(
                            name, critic_update_mode=mode, target_update_unit=unit
                        )
                        validate_algorithm_config(args)
            for mode in ("seq", None, True):
                args = configured_args(name, critic_update_mode=mode)
                with self.assertRaisesRegex(AssertionError, "critic_update_mode"):
                    validate_algorithm_config(args)
                scheme, groups, _, _ = make_data(args)
                with self.assertRaisesRegex(AssertionError, "critic_update_mode"):
                    make_learner(args, scheme, groups)

    def test_coma_return_estimators(self) -> None:
        """Check paper defaults and validate each active estimator at both entry points.

        Returns:
            None. Both variants default to TD(0.8) and retain their n-step horizons.
        """
        for name, horizon in (("coma", 10), ("coma_ns", 5)):
            args = configured_args(name)
            self.assertEqual(args.return_estimator, "td_lambda")
            self.assertEqual(args.td_lambda, 0.8)
            self.assertEqual(args.q_nstep, horizon)
            for trace in (0, 0.8, 1):
                validate_algorithm_config(configured_args(name, td_lambda=trace))
            validate_algorithm_config(configured_args(name, return_estimator="nstep"))
            for key, invalid in (
                ("return_estimator", "unknown"),
                ("td_lambda", True),
                ("td_lambda", -0.1),
                ("td_lambda", 1.1),
                ("td_lambda", float("nan")),
                ("add_value_last_step", "False"),
                ("q_nstep", -1),
                ("q_nstep", 1.5),
            ):
                with self.subTest(name=name, key=key, invalid=invalid):
                    options = {"return_estimator": "nstep"} if key == "q_nstep" else {}
                    options[key] = invalid
                    args = configured_args(name, **options)
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(args, scheme, groups)

    def test_maddpg_teammate_action_modes(self) -> None:
        """Check both MADDPG presets and reject invalid modes before training.

        Returns:
            None. The launcher and direct learner construction enforce the same choices.
        """
        for name in ("maddpg", "maddpg_ns"):
            self.assertEqual(configured_args(name).actor_teammate_actions, "replay")
            for mode in ("replay", "current_policy", "unknown", None, True):
                with self.subTest(name=name, mode=mode):
                    args = configured_args(name, batch_size_run=1, actor_teammate_actions=mode)
                    if mode in ("replay", "current_policy"):
                        validate_algorithm_config(args)
                        continue
                    with self.assertRaisesRegex(AssertionError, "actor_teammate_actions"):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, "actor_teammate_actions"):
                        make_learner(args, scheme, groups)

    def test_maddpg_logit_penalty(self) -> None:
        """Check the actor L2 coefficient in both MADDPG entry points.

        Returns:
            None. Only explicit numeric zero disables the penalty. A negative
            sign would reward increasing the magnitude of the raw logits.
        """
        for name in ("maddpg", "maddpg_ns"):
            for value in (0, 0.001, -1, 1e-50, 1e40, True, None, float("nan"), "0"):
                with self.subTest(name=name, coefficient=value):
                    args = configured_args(name, batch_size_run=1, actor_logit_l2_coef=value)
                    if value in (0, 0.001):
                        validate_algorithm_config(args)
                        continue
                    with self.assertRaisesRegex(AssertionError, "actor_logit_l2_coef"):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, "actor_logit_l2_coef"):
                        make_learner(args, scheme, groups)

    def test_maddpg_target_action_modes(self) -> None:
        """Check target sampling defaults and reject invalid modes in both entry points.

        Returns:
            None. Checks the launcher and direct controller construction for both presets.
        """
        for name in ("maddpg", "maddpg_ns"):
            self.assertEqual(configured_args(name).target_action_mode, "greedy")
            for mode in ("greedy", "gumbel_soft", "unknown", None, True):
                with self.subTest(name=name, mode=mode):
                    args = configured_args(name, batch_size_run=1, target_action_mode=mode)
                    if mode in ("greedy", "gumbel_soft"):
                        validate_algorithm_config(args)
                        continue
                    with self.assertRaisesRegex(AssertionError, "target_action_mode"):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, "target_action_mode"):
                        make_learner(args, scheme, groups)

    def test_maser_subgoal_settings(self) -> None:
        """Check subgoal score endpoints and the width of the distance encoder.

        Returns:
            None. Invalid settings fail before any distance network is allocated.
        """
        key = "maser_subgoal_individual_q_weight"
        for alpha in (0, 0.5, 1):
            args = configured_args("maser", batch_size_run=1, **{key: alpha})
            validate_algorithm_config(args)
        scheme, groups, _, _ = make_data(args)
        for field, values in (
            (key, (-0.1, 1.1, float("nan"), True, "0.5", None)),
            ("distance_embed_dim", (0, -1, 1.5, True, "10", None)),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    bad = configured_args("maser", batch_size_run=1, **{field: value})
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(bad)
                    with self.assertRaisesRegex(AssertionError, field):
                        make_learner(bad, scheme, groups)

    def test_maser_loss_settings(self) -> None:
        """Check direct loss weights and aggregation at both MASER entry points.

        Returns:
            None. Default, 8m, former and zero weights work in either mode.
            Ambiguous overrides fail before any optimizer step.
        """
        keys = (
            "maser_individual_td_loss_coef",
            "maser_exploration_loss_coef",
            "maser_distance_loss_coef",
        )
        defaults = configured_args("maser")
        self.assertEqual(defaults.maser_loss_aggregation, "original")
        self.assertFalse(hasattr(defaults, "maser_auxiliary_loss_coef"))
        self.assertEqual(tuple(getattr(defaults, key) for key in keys), (0.001,) * 3)
        settings = (
            (0.001, 0.001, 0.001),
            (0.0007, 0.0003, 0.0003),
            (0.0008, 0.00006, 0.00014),
            (0, 0, 0),
        )
        for mode in ("original", "paper"):
            for coefficients in settings:
                with self.subTest(mode=mode, coefficients=coefficients):
                    args = configured_args(
                        "maser",
                        batch_size_run=1,
                        maser_loss_aggregation=mode,
                        **dict(zip(keys, coefficients)),
                    )
                    validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    _, learner, _ = make_learner(args, scheme, groups)
                    self.assertEqual(learner.loss_aggregation, mode)
                    self.assertEqual((learner.ind, learner.expl, learner.dis), coefficients)

        for weight in (-0.1, 0, 0.1):
            args = configured_args("maser", batch_size_run=1, maser_intrinsic_reward_coef=weight)
            validate_algorithm_config(args)
        unusable = (1e-50, 1e40, 10**500, float("inf"), float("nan"), True, "0.1", None)
        invalid = {key: (-0.1, *unusable) for key in keys}
        invalid["maser_intrinsic_reward_coef"] = unusable
        invalid["maser_loss_aggregation"] = ("mean", None, True)
        invalid["maser_auxiliary_loss_coef"] = (0.2,)
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    args = configured_args("maser", batch_size_run=1, **{key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(args, scheme, groups)

    def test_recurrence_switch_matches_policy_construction(self) -> None:
        """Check recurrent choices before grid launch and via direct construction.

        Returns:
            None. A configurable agent accepts both modes. Transformer and
            sequence-only policies accept only the architecture they implement.
        """
        for name in ("qmix", "iql_ns", "ices", "cds", "emc", "mat_dec", "commformer"):
            args = configured_args(name, batch_size_run=1)
            scheme, groups, _, _ = make_data(args)
            invalid = ["False", 0, 1, None]
            if name in ("mat_dec", "commformer"):
                invalid.append(True)
            elif name in ("cds", "emc"):
                invalid.append(False)
            else:
                for flag in (False, True):
                    args.use_rnn = flag
                    validate_algorithm_config(args)
            for value in invalid:
                with self.subTest(algorithm=name, use_rnn=value):
                    args.use_rnn = value
                    with self.assertRaisesRegex(AssertionError, "use_rnn"):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, "use_rnn"):
                        REGISTRIES["controllers"][args.mac](scheme, groups, args)
                    if name == "ices":
                        with self.assertRaisesRegex(AssertionError, "use_rnn"):
                            REGISTRIES["modules.critics"]["ices_critic"](7, args)

    def test_policy_widths_respect_hidden_layer_normalization(self) -> None:
        """Check recurrent and feed-forward widths before and during construction.

        Returns:
            None. HAPPO rejects width one even without input normalization.
            Plain recurrent and linear policies still accept that width.
        """
        from tests.helpers.component_helpers import small_args

        for name in ("qmix", "iql_ns", "cds", "emc", "ices", "happo"):
            base = small_args(name)
            scheme, groups, _, _ = make_data(base)
            for value in (0, -1, True, 2.5, "8"):
                with self.subTest(name=name, value=value):
                    args = copy.copy(base)
                    args.hidden_dim = value
                    with self.assertRaisesRegex(AssertionError, "hidden_dim"):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, "hidden_dim"):
                        REGISTRIES["controllers"][args.mac](scheme, groups, args)

        for recurrent in (True, False):
            args = small_args("qmix", hidden_dim=1, use_rnn=recurrent)
            validate_algorithm_config(args)
            agent = REGISTRIES["modules.agents"][args.agent](3, args)
            self.assertEqual(agent.init_hidden().shape, (1, 1))

            args = small_args(
                "happo",
                hidden_dim=1,
                use_rnn=recurrent,
                use_rnn_critic=recurrent,
                use_feature_normalization=False,
                use_feature_normalization_critic=False,
            )
            if not recurrent:
                args.extra_in_buffer = ["log_probs", "values"]
            with self.assertRaisesRegex(AssertionError, "hidden_dim"):
                validate_algorithm_config(args)
            with self.assertRaisesRegex(AssertionError, "hidden_dim"):
                REGISTRIES["modules.agents"][args.agent](3, args)
            with self.assertRaisesRegex(AssertionError, "hidden_dim"):
                REGISTRIES["modules.critics"][args.critic_type]({}, args)

    def test_transformer_input_layer_norm_requires_distinct_coordinates(self) -> None:
        """Check observation tokens independently of the transformer embedding.

        Returns:
            None. Actors and critics reject scalar tokens, including a repeated
            scalar in MAT-Dec. A frozen encoder ignores the trainable CNN width.
        """
        from tests.helpers.component_helpers import small_args

        for name in ("commformer", "mat_dec"):
            options = {"key": "pistonball_v6", "trainable_cnn": True}
            args = small_args(
                name,
                env="pettingzoo",
                env_args=options,
                obs_agent_id=False,
                cnn_features_dim=1,
            )
            agent = REGISTRIES["modules.agents"][args.agent]
            critic = REGISTRIES["modules.critics"][args.critic_type]
            with self.subTest(name=name):
                with self.assertRaisesRegex(AssertionError, "cnn_features_dim"):
                    validate_algorithm_config(args)
                options["trainable_cnn"] = False
                validate_algorithm_config(args)
                options["trainable_cnn"] = True
                for shape in (1, (3, 40, 44)):
                    image = isinstance(shape, tuple)
                    with self.assertRaisesRegex(AssertionError, "input LayerNorm"):
                        agent((shape, 0) if image else shape, args)
                    for repeat in ((False, True) if name == "mat_dec" else (False,)):
                        if name == "mat_dec":
                            args.obs_individual_obs = repeat
                        with self.assertRaisesRegex(AssertionError, "input LayerNorm"):
                            critic({"obs": {"vshape": shape}}, args)
                args.cnn_features_dim = 2
                validate_algorithm_config(args)

    def test_mat_agent_ids_preserve_a_single_observation_feature(self) -> None:
        """Check both normalized token layouts with an appended one-hot identifier.

        Returns:
            None. Changing only the scalar changes the normalized actor and
            critic inputs, even when the critic appends a copy of the scalar.
        """
        from tests.helpers.component_helpers import small_args

        args = small_args(
            "mat_dec",
            env="pettingzoo",
            env_args={"key": "pistonball_v6", "trainable_cnn": True},
            cnn_features_dim=1,
            obs_agent_id=True,
            obs_individual_obs=True,
        )
        validate_algorithm_config(args)
        actor = REGISTRIES["modules.agents"][args.agent]
        critic = REGISTRIES["modules.critics"][args.critic_type]
        scalar = torch.tensor([[-1.0], [1.0]])
        identity = torch.eye(args.n_agents)[:1].expand(2, -1)
        for shape in (1, (3, 40, 44)):
            with self.subTest(shape=shape):
                width = (shape, args.n_agents) if isinstance(shape, tuple) else 1 + args.n_agents
                policy = actor(width, args)
                value = critic({"obs": {"vshape": shape}}, args)
                tokens = (
                    policy.decoder.mlp[0](torch.cat([scalar, identity], dim=-1)),
                    value.encoder.obs_encoder[0](torch.cat([scalar, scalar, identity], dim=-1)),
                )
                for token in tokens:
                    self.assertTrue(torch.isfinite(token).all().item())
                    self.assertFalse(torch.equal(token[0], token[1]))

    def test_happo_rejects_appended_observations_only_for_raw_image_states(self) -> None:
        """Check startup and direct critic construction against the same restriction.

        Returns:
            None. Frozen features can be appended as team vectors. Raw images
            require a single team stack, even outside the training launcher.
        """
        args = configured_args(
            "happo",
            env="pettingzoo",
            env_args={"key": "pistonball_v6", "trainable_cnn": False},
            obs_individual_obs=True,
        )
        critic = REGISTRIES["modules.critics"][args.critic_type]
        validate_algorithm_config(args)
        vector = critic({"state": {"vshape": 6}, "obs": {"vshape": 3}}, args)
        self.assertEqual(vector.fc1[0].in_features, 6 + args.n_agents * 3)

        args.env_args["trainable_cnn"] = True
        pixels = {"state": {"vshape": (args.n_agents, 3, 40, 44)}}
        with self.assertRaisesRegex(AssertionError, "obs_individual_obs=False") as startup:
            validate_algorithm_config(args)
        with self.assertRaisesRegex(AssertionError, "obs_individual_obs=False") as direct:
            critic(pixels, args)
        self.assertEqual(str(startup.exception), str(direct.exception))
        args.obs_individual_obs = False
        validate_algorithm_config(args)
        image_critic = critic(pixels, args)
        self.assertEqual(image_critic.fc1[0].in_features, args.n_agents * args.cnn_features_dim)

    def test_happo_checks_only_the_vectors_actually_normalized(self) -> None:
        """Distinguish the assembled policy input from the critic's original state.

        Returns:
            None. An actor can include IDs before normalization. Appending
            observations after state normalization cannot save a scalar state.
            Either normalization can be disabled, and raw images bypass both.
        """
        from tests.helpers.component_helpers import small_args

        args = small_args("happo", cnn_features_dim=1, obs_individual_obs=True)
        agent = REGISTRIES["modules.agents"][args.agent]
        critic = REGISTRIES["modules.critics"][args.critic_type]
        scheme = {"state": {"vshape": 1}, "obs": {"vshape": 1}}
        with self.assertRaisesRegex(AssertionError, "use_feature_normalization=False"):
            agent(1, args)
        with self.assertRaisesRegex(AssertionError, "use_feature_normalization_critic=False"):
            critic(scheme, args)

        args.use_feature_normalization = False
        self.assertNotIn("feature_norm", dict(agent(1, args).named_children()))
        with self.assertRaisesRegex(AssertionError, "use_feature_normalization_critic=False"):
            critic(scheme, args)
        args.use_feature_normalization_critic = False
        value = critic(scheme, args)
        state = torch.tensor([[[-1.0]], [[1.0]]])
        batch = {
            "batch_size": 2,
            "max_seq_length": 1,
            "state": state,
            "team_obs": torch.zeros(2, 1, args.n_agents, 1),
        }
        inputs, _, _ = value._build_inputs(batch)
        torch.testing.assert_close(inputs[:, :, 0, :1], state)

        args.use_feature_normalization = True
        args.use_feature_normalization_critic = True
        args.obs_agent_id = True
        policy = REGISTRIES["controllers"][args.mac](scheme, {"agents": args.n_agents}, args)
        self.assertEqual(policy.agent.feature_norm.normalized_shape, (1 + args.n_agents,))
        args.obs_individual_obs = False
        image_actor = agent(((3, 40, 44), 0), args)
        image_critic = critic({"state": {"vshape": (args.n_agents, 3, 40, 44)}}, args)
        for network in (image_actor, image_critic):
            self.assertNotIn("feature_norm", dict(network.named_children()))

    def test_magic_validates_only_active_graph_dimensions(self) -> None:
        """Check message processors and optional graph encoders independently.

        Returns:
            None. Complete graphs still need both processors, but can leave
            scheduler settings unused. The heads have independent projections.
        """
        for mode in ("independent", "shared", "complete"):
            base = configured_args(
                "magic",
                batch_size_run=3,
                communication_graph_mode=mode,
                hidden_dim=7,
                gat_hidden_dim=5,
                gat_num_heads=3,
                gat_num_heads_out=2,
            )
            agent = REGISTRIES["modules.agents"][base.agent]
            fields = ("hidden_dim", "gat_hidden_dim", "gat_num_heads", "gat_num_heads_out")
            if mode == "complete":
                base.graph_encoder_output_dim = 0
                base.graph_encoder_num_heads = None
            else:
                fields += ("graph_encoder_output_dim", "graph_encoder_num_heads")
            validate_algorithm_config(base)
            policy = agent(3, base)
            self.assertEqual(policy.gat_encoder is None, mode == "complete")
            self.assertEqual(policy.sub_processor2.in_features, 15)
            for field in fields:
                for value in (0, -1, True, 2.5):
                    with self.subTest(mode=mode, field=field, value=value):
                        args = copy.copy(base)
                        setattr(args, field, value)
                        with self.assertRaisesRegex(AssertionError, field):
                            validate_algorithm_config(args)
                        with self.assertRaisesRegex(AssertionError, field):
                            agent(3, args)

    def test_transformer_sizes_match_the_actual_head_layout(self) -> None:
        """Check grid and registry validation against the two attention layouts.

        Returns:
            None. MAT-Dec and CommFormer divide their embedding across heads.
            UPDeT runs a three-head forward pass with seven features per head.
        """
        for name in ("mat_dec", "commformer", "updet"):
            base = configured_args(
                name,
                batch_size_run=1 if name == "updet" else 3,
                transformer_embed_dim=8,
                transformer_num_heads=2,
            )
            validate_algorithm_config(base)
            agent = REGISTRIES["modules.agents"][base.agent]
            invalid = [
                ("transformer_embed_dim", 1),
                ("transformer_embed_dim", 2.5),
                ("transformer_num_heads", 0),
                ("transformer_num_heads", True),
                ("transformer_num_blocks", 0),
                ("transformer_num_blocks", -1),
                ("transformer_num_blocks", 1.5),
            ]
            if name != "updet":
                invalid.append(("transformer_num_heads", 3))
            for field, value in invalid:
                with self.subTest(name=name, field=field, value=value):
                    args = copy.copy(base)
                    setattr(args, field, value)
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, field):
                        agent(3, args)
                    if name != "updet":
                        with self.assertRaisesRegex(AssertionError, field):
                            REGISTRIES["modules.critics"][args.critic_type]({}, args)

        args = configured_args(
            "updet",
            batch_size_run=1,
            transformer_embed_dim=7,
            transformer_num_heads=3,
        )
        validate_algorithm_config(args)
        policy = REGISTRIES["modules.agents"][args.agent](3, args)
        inputs = torch.randn(2, 1, 3)
        output, memory = policy(inputs, policy.init_hidden().expand(2, 1, -1))
        self.assertEqual(output.shape, (2, args.n_actions))
        self.assertEqual(memory.shape, (2, 1, 7))
        self.assertTrue(torch.isfinite(output).all())

    def test_happo_feed_forward_heads_receive_base_features(self) -> None:
        """Check the authors' direct MLP path with every initializer pairing.

        Returns:
            None. The actor and critic both skip the GRU without constructing
            a replacement layer. History cannot affect the feed-forward logits.
        """
        for policy, value in product((False, True), repeat=2):
            with self.subTest(policy_orthogonal=policy, value_orthogonal=value):
                args = configured_args(
                    "happo",
                    use_rnn=False,
                    use_rnn_critic=False,
                    use_orthogonal_init_rnn=policy,
                    use_orthogonal_init_rnn_critic=value,
                    extra_in_buffer=["log_probs", "values"],
                )
                validate_algorithm_config(args)
                scheme, groups, batch, _ = make_data(args, count=2)
                _, learner, _ = make_learner(args, scheme, groups)
                unit = learner.learners[0]
                actor, critic = unit.mac.agent, unit.critic
                for network in (actor, critic):
                    self.assertNotIn("rnn", dict(network.named_children()))
                obs = batch["obs"][:, 0, 0]
                base = actor.fc2(actor.fc1(actor.feature_norm(obs)))
                logits, features = actor(obs, None)
                torch.testing.assert_close(features, base)
                torch.testing.assert_close(logits, actor.fc3(base))
                repeated, _ = actor(obs, torch.randn(2, 1, args.hidden_dim))
                torch.testing.assert_close(repeated, logits)
                state = critic.feature_norm(batch["state"][:, 0])
                expected = critic.v_out(critic.fc2(critic.fc1(state)))
                torch.testing.assert_close(critic(batch, t=0)[0], expected)
                if policy:
                    self.assertAlmostEqual(actor.fc3.weight[0].norm().item(), 0.01, places=5)
                if value:
                    self.assertAlmostEqual(critic.v_out.weight.norm().item(), 1.0, places=5)

    def test_happo_network_switches_require_booleans(self) -> None:
        """Check that actor, critic and storage agree on the recurrent layout.

        Returns:
            None. Equal but non-boolean choices fail before model construction.
        """
        args = configured_args("happo")
        scheme, groups, _, _ = make_data(args)
        for key in (
            "use_rnn",
            "use_rnn_critic",
            "use_orthogonal_init_rnn",
            "use_orthogonal_init_rnn_critic",
            "use_feature_normalization",
            "use_feature_normalization_critic",
        ):
            for value in (1, "False", None):
                with self.subTest(key=key, value=value):
                    bad = configured_args("happo", **{key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(bad)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(bad, scheme, groups)
        args.use_rnn = args.use_rnn_critic = "False"
        with self.assertRaisesRegex(AssertionError, "use_rnn"):
            validate_algorithm_config(args)

    def test_required_learner_settings_cannot_be_omitted(self) -> None:
        """Distinguish a missing setting from an explicit invalid override.

        Returns:
            None. The exception names the field omitted from the merged settings.
        """
        for name, field in (
            ("qmix", "double_q"),
            ("mat_dec", "ppo_num_minibatches"),
            ("happo", "data_chunk_length"),
        ):
            with self.subTest(algorithm=name, field=field):
                args = configured_args(name, batch_size_run=1)
                delattr(args, field)
                with self.assertRaisesRegex(AttributeError, field):
                    validate_algorithm_config(args)

    def test_qtran_architecture_validation(self) -> None:
        """Check the registry-only QTRAN configuration before allocating a mixer.

        Returns:
            None. Both depth and encoding choices remain valid for QTRAN-base.
        """
        from tests.helpers.component_helpers import small_args

        args = small_args("qtran")
        scheme, groups, _, _ = make_data(args)
        for arch in ("qtran_paper", "coma_critic"):
            for size in ("small", "big"):
                validate_algorithm_config(small_args("qtran", qtran_arch=arch, network_size=size))
        for key, values in (
            ("mixer", (None, "qtran_alt", "qmix")),
            ("qtran_arch", ("unknown", None)),
            ("network_size", ("large", None)),
            ("mixing_embed_dim", (0, True, 2.5)),
        ):
            for value in values:
                with self.subTest(key=key, value=value):
                    bad = small_args("qtran", **{key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(bad)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(bad, scheme, groups)

    def test_active_policy_weights_survive_fp32_conversion(self) -> None:
        """Check startup and direct constructors for each active loss weight.

        Returns:
            None. Signed entropy weights and explicit zeros remain available.
            Inactive EOI settings do not restrict QMIX experiments.
        """
        a2c = ("ia2c", "ia2c_ns", "maa2c", "maa2c_ns", "eoi")
        ppo = ("ippo", "ippo_ns", "mappo", "mappo_ns")
        values = ("happo", "mat_dec", "commformer", "magic")
        entropy = (*a2c, "coma", "coma_ns", *ppo, *values)
        for field, names in (
            ("entropy_coef", entropy),
            ("intrinsic_entropy_coef", ("ices",)),
            ("value_loss_coef", values),
        ):
            for name in names:
                args = configured_args(name, **{field: 0.0})
                validate_algorithm_config(args)
                constructor = REGISTRIES["learners"][args.learner]
                invalid = [False, "1", None, 1e-50, 1e40, float("nan"), float("inf")]
                if field == "value_loss_coef":
                    invalid.append(-0.1)
                else:
                    setattr(args, field, -0.1)
                    validate_algorithm_config(args)
                for value in invalid:
                    with self.subTest(name=name, field=field, value=value):
                        setattr(args, field, value)
                        with self.assertRaisesRegex(AssertionError, field):
                            validate_algorithm_config(args)
                        # Fail before touching a controller or its parameters.
                        with self.assertRaisesRegex(AssertionError, field):
                            constructor(None, {}, Logger(), args)

        validate_algorithm_config(
            configured_args(
                "eoi",
                learner="q_learner",
                agent_output_type="q",
                action_selector="epsilon_greedy",
                entropy_coef=None,
            ),
        )

    def test_qtran_constraint_weights(self) -> None:
        """Check that the two penalty coefficients survive conversion to FP32.

        Returns:
            None. Zero is an explicit ablation. The launcher and learner reject
            invalid penalties before any gradient or optimizer operation.
        """
        from tests.helpers.component_helpers import small_args

        for field in ("opt_loss", "nopt_min_loss"):
            args = small_args("qtran", **{field: 0})
            validate_algorithm_config(args)
            scheme, groups, _, _ = make_data(args)
            make_learner(args, scheme, groups)
            for value in (True, "1", None, -1, 1e-50, 1e40, float("inf"), float("nan")):
                with self.subTest(field=field, value=value):
                    setattr(args, field, value)
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, field):
                        make_learner(args, scheme, groups)

    def test_double_q_selectors(self) -> None:
        """Check action-selection modes in the launcher and registry.

        Returns:
            None. Every configurable selector rejects truthy strings and numeric
            switches. Modes that require the online selector also reject False.
        """
        from tests.helpers.component_helpers import small_args

        for name, changes, mandatory in (
            ("qmix", {}, False),
            ("maven", {}, False),
            ("qtran", {}, False),
            ("qplex", {}, False),
            ("qplex", {"mixer": "qplex_qatten"}, True),
            ("cds", {}, True),
            ("emc", {}, True),
        ):
            args = small_args(name, **changes)
            scheme, groups, _, _ = make_data(args)
            for value in (True, False, "False", 0, 1, None):
                with self.subTest(algorithm=name, mixer=args.mixer, double_q=value):
                    args.double_q = value
                    if type(value) is bool and (value or not mandatory):
                        validate_algorithm_config(args)
                        continue
                    with self.assertRaisesRegex(AssertionError, "double_q"):
                        validate_algorithm_config(args)
                    if value == "False" or value is False:
                        with self.assertRaisesRegex(AssertionError, "double_q"):
                            make_learner(args, scheme, groups)

        # EOI only uses this switch when launched with its QMIX learner.
        args = small_args("eoi", double_q=None)
        validate_algorithm_config(args)
        args.learner = "q_learner"
        args.agent_output_type = "q"
        args.action_selector = "epsilon_greedy"
        with self.assertRaisesRegex(AssertionError, "double_q"):
            validate_algorithm_config(args)

    def test_maser_double_q(self) -> None:
        """Check the released default and reject non-boolean action selectors.

        Returns:
            None. Launcher validation and direct learner construction agree on both
            boolean values and reject ambiguous overrides before training.
        """
        self.assertIs(configured_args("maser").double_q, True)
        for double_q in (True, False, "False", 0, 1, None):
            with self.subTest(double_q=double_q):
                args = configured_args("maser", batch_size_run=1, double_q=double_q)
                scheme, groups, _, _ = make_data(args)
                if type(double_q) is bool:
                    validate_algorithm_config(args)
                    make_learner(args, scheme, groups)
                    continue
                with self.assertRaisesRegex(AssertionError, "double_q"):
                    validate_algorithm_config(args)
                with self.assertRaisesRegex(AssertionError, "double_q"):
                    make_learner(args, scheme, groups)

    def test_maser_reward_allocation(self) -> None:
        """Check the released default and both entry points for the allocation rule.

        Returns:
            None. Invalid values must fail before any training or sampling.
        """
        self.assertEqual(configured_args("maser").maser_reward_allocation, "original")
        for mode in ("original", "paper", "unknown", None, True):
            with self.subTest(mode=mode):
                args = configured_args("maser", batch_size_run=1, maser_reward_allocation=mode)
                scheme, groups, _, _ = make_data(args)
                if mode in ("original", "paper"):
                    validate_algorithm_config(args)
                    make_learner(args, scheme, groups)
                    continue
                with self.assertRaisesRegex(AssertionError, "maser_reward_allocation"):
                    validate_algorithm_config(args)
                with self.assertRaisesRegex(AssertionError, "maser_reward_allocation"):
                    make_learner(args, scheme, groups)

    def test_value_normalization_modes(self) -> None:
        """Validate all three presets and reject ambiguous or misspelled overrides.

        Returns:
            None: The launcher and direct learner construction both diagnose an
            invalid choice. Only HAPPO exposes its single-update variant under
            a separate name. All three default to the released trainers' behavior.
        """
        for name in ("happo", "mat_dec", "commformer"):
            self.assertEqual(configured_args(name).value_normalization, "valuenorm")
            for mode in ("none", "valuenorm", "popart"):
                validate_algorithm_config(configured_args(name, value_normalization=mode))
            invalid = [
                {"value_normalization": "unknown"},
                {"value_normalization": False},
                {"value_normalization": None},
                {"use_popart": True},
            ]
            single_update = {"value_normalization": "valuenorm_per_minibatch"}
            if name == "happo":
                validate_algorithm_config(configured_args(name, **single_update))
            else:
                invalid.append(single_update)
            for options in invalid:
                with self.subTest(algorithm=name, options=options):
                    args = configured_args(name, **options)
                    with self.assertRaisesRegex(AssertionError, "value_normalization"):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, "value_normalization"):
                        make_learner(args, scheme, groups)

    def test_ppo_reuses_rollouts_only_within_one_update(self) -> None:
        """Reject a second old-policy refresh before a new collection."""
        for name in ("ippo", "ippo_ns", "mappo", "mappo_ns"):
            args = configured_args(name, training_updates_per_collection=2)
            with self.assertRaisesRegex(ValueError, "ppo_epochs"):
                validate_algorithm_config(args)


    def test_on_policy_learners_reject_multiple_calls_per_collection(self) -> None:
        """Prevent reusing old rollout data via a second learner invocation.

        Returns:
            None. Off-policy algorithms still allow multiple updates.
        """
        for name in ("happo", "mat_dec", "commformer", "ia2c", "maa2c", "coma", "magic", "eoi"):
            with self.subTest(algorithm=name):
                with self.assertRaisesRegex(ValueError, "training_updates_per_collection"):
                    args = configured_args(name, training_updates_per_collection=2)
                    validate_algorithm_config(args)
        for name in ("qmix", "emc", "maddpg"):
            validate_algorithm_config(
                configured_args(name, batch_size_run=1, training_updates_per_collection=2)
            )

    def test_ippo_mappo_advantage_settings(self) -> None:
        """Check paper defaults and reject invalid choices in both entry points.

        Returns:
            None. Shared and non-shared presets enforce the same three options.
        """
        for name in ("ippo", "ippo_ns", "mappo", "mappo_ns"):
            defaults = configured_args(name)
            self.assertEqual(defaults.advantage_estimator, "gae")
            self.assertEqual(defaults.advantage_update, "per_rollout")
            self.assertIs(defaults.standardise_advantages, True)
            for key, invalid in (
                ("advantage_estimator", "unknown"),
                ("advantage_update", "never"),
                ("standardise_advantages", "false"),
                ("standardise_advantages", 1),
            ):
                with self.subTest(name=name, key=key, invalid=invalid):
                    args = configured_args(name, **{key: invalid})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(args, scheme, groups)

    def test_ippo_mappo_value_loss_settings(self) -> None:
        """Check clipping and regression defaults before launching any PPO update.

        Returns:
            None. Both validation and direct construction reject ambiguous switches
            and invalid thresholds for shared and separate critics.
        """
        for name in ("ippo", "ippo_ns", "mappo", "mappo_ns"):
            defaults = configured_args(name)
            self.assertIs(defaults.use_clipped_value_loss, True)
            self.assertIs(defaults.use_huber_loss, name in ("mappo", "mappo_ns"))
            self.assertEqual(defaults.huber_delta, 10.0)
            self.assertEqual(defaults.ppo_clip_epsilon, 0.2)
            for key, invalid in (
                ("use_clipped_value_loss", "false"),
                ("use_huber_loss", 1),
                ("huber_delta", True),
                ("huber_delta", 0),
                ("huber_delta", float("nan")),
                ("huber_delta", 1e-50),
                ("ppo_clip_epsilon", -0.1),
                ("ppo_clip_epsilon", float("inf")),
                ("ppo_clip_epsilon", 1e40),
            ):
                with self.subTest(name=name, key=key, invalid=invalid):
                    args = configured_args(name, **{key: invalid})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(args, scheme, groups)

    def test_minibatch_ppo_value_loss_settings(self) -> None:
        """Check the remaining PPO critics at launch and direct construction.

        Returns:
            None. HAPPO's unconditional value clipping needs no extra setting.
            The two transformer learners allow explicit unclipped regression.
        """
        for name in ("happo", "mat_dec", "commformer"):
            args = configured_args(name, use_huber_loss=False)
            invalid = [
                ("use_huber_loss", "False"),
                ("use_huber_loss", 1),
                ("huber_delta", 0.0),
                ("huber_delta", float("nan")),
                ("huber_delta", 1e-50),
                ("ppo_clip_epsilon", -0.1),
                ("ppo_clip_epsilon", 1e40),
            ]
            if name != "happo":
                args.use_clipped_value_loss = False
                invalid.append(("use_clipped_value_loss", "False"))
            validate_algorithm_config(args)
            scheme, groups, _, _ = make_data(args)
            for key, value in invalid:
                with self.subTest(algorithm=name, field=key, value=value):
                    bad = configured_args(name, **{key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(bad)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(bad, scheme, groups)

    def test_commformer_graph_configuration(self) -> None:
        """Check the released graph schedule, objective defaults and episode split.

        Returns:
            None. Both validation paths reject unknown modes, invalid fractions,
            invalid counts and stale environment-step overrides before training.
        """
        defaults = configured_args("commformer")
        self.assertEqual(defaults.communication_graph_sparsity, 0.4)
        self.assertEqual(defaults.lr, 5e-4)
        self.assertEqual(defaults.edge_lr, 1e-4)
        self.assertEqual(defaults.communication_graph_warmup_rollouts, 11)
        self.assertFalse(defaults.freeze_communication_graph)
        self.assertEqual(defaults.communication_graph_freeze_fraction, 0.5)
        self.assertTrue(defaults.use_bilevel)
        self.assertEqual(defaults.bilevel_rollout_mode, "shared")
        self.assertEqual(defaults.graph_training_fraction, 0.25)
        self.assertEqual(defaults.advantage_mode, "per_agent")
        self.assertEqual(defaults.critic_target_mode, "gae")
        self.assertEqual(defaults.target_update_interval_or_tau, 0.01)
        self.assertTrue(defaults.use_grad_norm_clip)
        self.assertEqual(defaults.grad_norm_clip, 10.0)
        self.assertIs(defaults.clip_edge_gradients, False)
        for key, invalid_values in (
            ("communication_graph_sparsity", (False, 0, -0.5, 1.1, float("nan"), "0.5")),
            ("communication_graph_warmup_rollouts", (True, -1, 0.5, "1")),
            ("communication_graph_warmup_steps", (0, 10)),
            ("communication_graph_freeze_fraction", (False, 0, 1.01, float("inf"))),
            ("use_bilevel", (1, "False")),
            ("bilevel_rollout_mode", ("split", "Shared", 1, None)),
            ("advantage_mode", ("agent", "Joint", True, None)),
            ("critic_target_mode", ("td", "GAE", False, None)),
            ("graph_training_fraction", (False, True, 0, 1, -0.5, 1.01, float("nan"), "0.5")),
            ("clip_edge_gradients", (0, 1, "False", None)),
        ):
            for invalid in invalid_values:
                with self.subTest(key=key, invalid=invalid):
                    args = configured_args("commformer", freeze_communication_graph=True)
                    setattr(args, key, invalid)
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    scheme, groups, _, _ = make_data(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        make_learner(args, scheme, groups)

    def test_ppo_epochs_must_be_positive_integers(self) -> None:
        """Reject empty or ill-typed optimization loops for every PPO-based preset."""
        for name in ("ippo", "ippo_ns", "mappo", "mappo_ns", "happo", "mat_dec", "commformer"):
            for epochs in (0, -1, 1.5, True, "4", None):
                with self.subTest(algorithm=name, epochs=epochs):
                    with self.assertRaisesRegex(ValueError, "ppo_epochs"):
                        validate_algorithm_config(configured_args(name, ppo_epochs=epochs))
            validate_algorithm_config(configured_args(name, ppo_epochs=1))
            # The registry is also used directly, outside the training launcher.
            args = configured_args(name, ppo_epochs=0)
            scheme, groups, _, _ = make_data(args)
            with self.assertRaisesRegex(ValueError, "ppo_epochs"):
                make_learner(args, scheme, groups)

    def test_ppo_minibatches_require_positive_integer_counts(self) -> None:
        """Check grid and registry validation before the first rollout.

        Returns:
            None. Every error identifies the active count that failed.
        """
        for name, key in (
            ("happo", "ppo_num_minibatches"),
            ("mat_dec", "ppo_num_minibatches"),
            ("commformer", "ppo_num_minibatches"),
            ("happo", "data_chunk_length"),
        ):
            for value in (0, -1, True, 1.5, "2", None):
                with self.subTest(algorithm=name, key=key, value=value):
                    args = configured_args(name, **{key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
            args = configured_args(name, **{key: 1.5})
            scheme, groups, _, _ = make_data(args)
            with self.assertRaisesRegex(AssertionError, key):
                make_learner(args, scheme, groups)

    def test_supported_nondefault_combinations_pass_validation(self) -> None:
        """Keep supported feed-forward, mixer, and runner alternatives available.

        Returns:
            None: Assertions fail if validation unnecessarily restricts a supported variant.
        """
        variants = [
            (
                "happo",
                dict(
                    use_rnn=False,
                    use_rnn_critic=False,
                    use_orthogonal_init_rnn=False,
                    use_orthogonal_init_rnn_critic=False,
                    data_chunk_length=None,
                    extra_in_buffer=["values", "log_probs"],
                ),
            ),
            ("qplex", dict(mixer=None, double_q=False)),
            ("qplex", dict(mixer="qplex", double_q=False)),
            ("cds", dict(mixer=None)),
            ("commformer", dict(ppo_graph_mode="rollout_consistent")),
            ("emc", dict(mixer="qplex")),
            ("ices", dict(intrinsic_kl_mode="standard")),
            ("ices", dict(world_lr_decay_mode="env_steps", world_lr_decay_factor=1.0)),
            ("qmix", dict(runner="parallel")),
            ("maser", dict(mixer="vdn")),
            ("magic", dict(test_greedy=False)),
            ("magic", dict(graph_reuse_mode="replay_noise")),
            ("magic", dict(communication_graph_mode="shared", detach_gap=1)),
            ("magic", dict(communication_graph_mode="complete", detach_gap=0)),
        ]
        for name, changes in variants:
            with self.subTest(algorithm=name, changes=changes):
                validate_algorithm_config(configured_args(name, batch_size_run=1, **changes))

    def test_happo_checks_policy_contract_before_building_networks(self) -> None:
        """Reject a wrong HAPPO output or selector even when instantiated directly.

        Returns:
            None: Assertions verify errors precede any use of the missing batch scheme.
        """
        for setting, value in [("agent_output_type", "q"), ("action_selector", "multinomial")]:
            with self.subTest(setting=setting):
                with self.assertRaisesRegex(AssertionError, setting):
                    happoController(None, None, configured_args("happo", **{setting: value}))

    def test_optimized_python_still_validates_user_settings(self) -> None:
        """Compile with the same assertion removal as Python's -O flag."""
        path = ROOT / "pymarlzooplus" / "utils" / "runtime" / "config_utils.py"
        namespace = {}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec", optimize=1), namespace)
        with self.assertRaisesRegex(AssertionError, "batch_size_run"):
            namespace["validate_algorithm_config"](configured_args("qmix", batch_size_run=0))

    def test_run_rejects_bad_config_before_constructing_environment(self) -> None:
        """Execute the actual run entry point with a runner that must never be reached.

        Returns:
            None. Invalid policy, critic and mixer settings fail before environment startup.
        """
        tree = ast.parse((ROOT / "pymarlzooplus/run.py").read_text())
        entry = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_sequential"
        )
        module = ast.Module(body=[entry], type_ignores=[])
        runner = mock.Mock(side_effect=RuntimeError("Environment should not start"))
        namespace = {
            "validate_algorithm_config": validate_algorithm_config,
            "validate_replay_config": mock.Mock(),
            "le_REGISTRY": {"happo_learner": object},
            "r_REGISTRY": {"parallel": runner},
        }
        exec(compile(module, "run.py", "exec"), namespace)
        with self.assertRaisesRegex(AssertionError, "agent_output_type"):
            namespace["run_sequential"](configured_args("happo", agent_output_type="q"), Logger())
        for name, kind in (("coma", "cv_critic"), ("ippo", "coma_critic"), ("eoi", "typo")):
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, "critic_type"):
                namespace["run_sequential"](configured_args(name, critic_type=kind), Logger())
        args = configured_args("qplex", batch_size_run=1, advantage_hypernet_hidden_dim=0)
        with self.assertRaisesRegex(AssertionError, "advantage_hypernet_hidden_dim"):
            namespace["run_sequential"](args, Logger())
        for key, value in (
            ("t_max", -1),
            ("test_interval", 0),
            ("training_updates_per_collection", 1.5),
        ):
            args = configured_args("qmix", batch_size_run=1, **{key: value})
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                namespace["run_sequential"](args, Logger())
        runner.assert_not_called()

    def test_required_settings_have_no_silent_fallback(self) -> None:
        """Require explicit mixer and selector defaults supplied by the YAML files.

        Returns:
            None: Assertions verify missing required fields raise AttributeError.
        """
        args = configured_args("qmix")
        del args.hypernet_layers
        with self.assertRaisesRegex(AttributeError, "hypernet_layers"):
            qmixMixer(args)
        args = configured_args("magic")
        del args.test_greedy
        with self.assertRaisesRegex(AttributeError, "test_greedy"):
            validate_algorithm_config(args)

    def test_ices_world_dimensions_are_required_during_inference(self) -> None:
        """Check model widths even when the explorer skips world optimization.

        Returns:
            None. Zero-width predictors fail before allocation in both KL
            modes. A single latent feature and action feature remain legal.
        """
        for mode in ("original", "standard"):
            base = configured_args(
                "ices",
                intrinsic_kl_mode=mode,
                world_train_steps=0,
                world_action_embed_dim=1,
                world_latent_dim=1,
            )
            validate_algorithm_config(base)
            for key in ("hidden_dim", "world_action_embed_dim", "world_latent_dim"):
                for value in (0, -1, 1.5, True, "2", None):
                    with self.subTest(mode=mode, key=key, value=value):
                        args = copy.copy(base)
                        setattr(args, key, value)
                        with self.assertRaisesRegex(AssertionError, key):
                            validate_algorithm_config(args)
                        with self.assertRaisesRegex(AssertionError, key):
                            EXPLORERS["ices"]({}, {}, args, args.episode_limit, Logger())

    def test_ices_world_schedule_validation(self) -> None:
        """Check both schedules at startup and when constructing the explorer directly.

        Returns:
            None. Each failure identifies the offending setting. A constant rate
            and an explicit request to skip world training remain valid.
        """
        invalid = {
            "world_lr_decay_factor": (0.0, -0.5, 1.01, True, float("nan"), float("inf"), "1"),
            "world_prediction_horizon": (0, -1, 1.5, True, "1"),
            "world_train_steps": (-1, 1.5, False, True, "2"),
        }
        for mode in ("original", "env_steps"):
            base = configured_args("ices", world_lr_decay_mode=mode)
            for key, values in invalid.items():
                for value in values:
                    with self.subTest(mode=mode, key=key, value=value):
                        args = copy.copy(base)
                        setattr(args, key, value)
                        with self.assertRaisesRegex(AssertionError, key):
                            validate_algorithm_config(args)
                        with self.assertRaisesRegex(AssertionError, key):
                            EXPLORERS[args.explorer]({}, {}, args, args.episode_limit, Logger())

            base.world_lr_decay_factor = 1
            base.world_train_steps = 0
            validate_algorithm_config(base)

    def test_ices_return_settings_at_both_entry_points(self) -> None:
        """Check trace selection and reward offsets before building a mixer.

        Returns:
            None. Both modes allow zero or signed step offsets. Neither
            accepts truthy strings or a silent loss of FP32 precision to zero.
        """
        base = configured_args("ices")
        self.assertIs(base.q_lambda, False)
        for field, invalid in (
            ("q_lambda", (0, 1, None, "False", "True")),
            ("td_lambda", (True, -0.1, 1.1, float("nan"))),
            ("extrinsic_step_penalty", (False, "0", None, -1e-50, 1e40, float("inf"))),
        ):
            for value in invalid:
                with self.subTest(field=field, value=value):
                    args = copy.copy(base)
                    setattr(args, field, value)
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, field):
                        REGISTRIES["learners"][args.learner](None, {}, Logger(), args)

        for mode, offset in product((False, True), (-0.02, 0, 0.02)):
            base.q_lambda = mode
            base.extrinsic_step_penalty = offset
            validate_algorithm_config(base)

    def test_ices_intrinsic_schedule_validation(self) -> None:
        """Check the intrinsic policy's start and floor at both ICES entry points.

        Returns:
            None. Startup and direct controller construction reject invalid
            probabilities and a floor that would override the requested start.
        """
        base = configured_args("ices")
        self.assertEqual(base.intrinsic_action_prob_start, 0.1)
        self.assertEqual(base.intrinsic_action_prob_finish, 0.1)
        scheme, groups, _, _ = make_data(base, count=2)
        controller = REGISTRIES["controllers"][base.mac]
        for start, finish in ((0, 0), (1, 1), (0.8, 0.1), (1.0, 0.0)):
            with self.subTest(start=start, finish=finish):
                args = copy.copy(base)
                args.intrinsic_action_prob_start = start
                args.intrinsic_action_prob_finish = finish
                validate_algorithm_config(args)
                controller(scheme, groups, args)

        # Either Boolean would fit the numeric bounds at these endpoints.
        base.intrinsic_action_prob_start = 1
        base.intrinsic_action_prob_finish = 0
        invalid = (-0.1, 1.1, True, False, float("nan"), float("inf"), float("-inf"), "0", None)
        for key in ("intrinsic_action_prob_start", "intrinsic_action_prob_finish"):
            for value in invalid:
                with self.subTest(key=key, value=value):
                    args = copy.copy(base)
                    setattr(args, key, value)
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        controller(scheme, groups, args)

        # A start-only override leaves the preset's 0.1 floor active.
        args = configured_args("ices", intrinsic_action_prob_start=0)
        with self.assertRaisesRegex(AssertionError, "intrinsic_action_prob_finish"):
            validate_algorithm_config(args)
        with self.assertRaisesRegex(AssertionError, "intrinsic_action_prob_start"):
            controller(scheme, groups, args)

    def test_ices_uses_explicit_evaluation_epsilon(self) -> None:
        """Use the common evaluation setting while disabling intrinsic-policy selection.

        Returns:
            None: Assertions check greedy behavior and the configured random-action rate.
        """
        args = configured_args("ices", evaluation_epsilon=0.0)
        selector = EpsilonGreedyActionSelector(args)
        scores = torch.tensor([[[9.0, 0.0, -1.0], [9.0, 0.0, -1.0]]])
        intrinsic = scores.flip(-1)
        available = torch.ones_like(scores)
        actions = selector.select_action(
            scores, available, 20, test_mode=True, int_agent_inputs=intrinsic, int_ratio=1.0
        )
        self.assertTrue(torch.equal(actions, torch.zeros(1, 2, dtype=torch.long)))
        args.evaluation_epsilon = 1.0
        selector.select_action(scores, available, 20, test_mode=True, int_agent_inputs=intrinsic)
        self.assertEqual(selector.epsilon, 1.0)
        self.assertIsNone(SoftPoliciesSelector(configured_args("happo")).epsilon)

    def test_qmix_override_preserves_the_preset_target_schedule(self) -> None:
        """Train a QMIX mixer using only the mixer override on each IQL and VDN preset.

        Returns:
            None. The original mixer and target defaults must be intact, and a real
            optimizer step must change the QMIX parameters while keeping them finite.
        """
        for name in ("iql", "iql_ns", "vdn", "vdn_ns"):
            with self.subTest(name=name):
                args = configured_args(name, batch_size_run=1)
                by_episode = name.startswith("vdn")
                self.assertEqual(args.mixer, "vdn" if by_episode else None)
                self.assertEqual(args.target_update_interval_or_tau, 200)
                self.assertEqual(args.mixing_embed_dim, 32)
                self.assertEqual(args.hypernet_layers, 2)
                self.assertEqual(args.hypernet_hidden_dim, 64)

                args.mixer = "qmix"
                validate_algorithm_config(args)
                scheme, groups, batch, _ = make_data(args, count=2)
                _, learner, _ = make_learner(args, scheme, groups)
                self.assertEqual(learner.target_schedule.by_episode, by_episode)
                params = list(learner.mixer.parameters())
                before = [p.detach().clone() for p in params]
                learner.train(batch, 10, 0)
                self.assertTrue(all(torch.isfinite(p).all() for p in params))
                self.assertTrue(any(not torch.equal(p, old) for p, old in zip(params, before)))

    def test_qmix_checks_only_active_architecture_settings(self) -> None:
        """Reject invalid network sizes at startup and when building a mixer directly.

        Returns:
            None. One-layer hypernetworks need no hidden width. Independent Q-learning,
            VDN and the default MAA2C learner in EOI ignore all QMIX settings.
        """
        for key, invalid in (
            ("hypernet_layers", (0, 3, True, 1.0)),
            ("mixing_embed_dim", (0, -1, True, 2.0)),
            ("hypernet_hidden_dim", (0, -1, True, 2.0)),
        ):
            for value in invalid:
                with self.subTest(key=key, value=value):
                    args = configured_args("qmix", batch_size_run=1, **{key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, key):
                        qmixMixer(args)

        for name in ("maser", "ices"):
            with self.subTest(name=name):
                args = configured_args(name, batch_size_run=1, mixing_embed_dim=0)
                with self.assertRaisesRegex(AssertionError, "mixing_embed_dim"):
                    validate_algorithm_config(args)

        args = configured_args("iql", batch_size_run=1, mixer="qmix", hypernet_layers=1)
        del args.hypernet_hidden_dim
        validate_algorithm_config(args)
        qmixMixer(args)
        for name in ("iql", "vdn", "eoi"):
            with self.subTest(name=name):
                args = configured_args(name, batch_size_run=1, hypernet_layers=0)
                validate_algorithm_config(args)

    def test_qplex_validates_only_active_mixer_dimensions(self) -> None:
        """Check both value mixers and each advantage branch on all three presets.

        Returns:
            None. Invalid widths, head counts and depths identify their setting.
            Switching off mixing, attention or hidden layers leaves unused settings inert.
        """
        shared = ("hypernet_hidden_dim", "adv_hypernet_layers", "advantage_hypernet_hidden_dim")
        value = ("mixing_embed_dim", "mixer_attention_heads")
        advantage = ("advantage_attention_heads",)
        variants = (
            ("qplex", False, shared + advantage),
            ("qplex_qatten", True, shared + value + advantage),
            ("qplex_qatten", False, shared + value),
            (None, False, ()),
        )
        for name in ("qplex", "cds", "emc"):
            base = configured_args(name, batch_size_run=1, adv_hypernet_layers=2)
            for mixer, attention, active in variants:
                args = copy.copy(base)
                args.mixer = mixer
                args.use_advantage_attention = attention
                with self.subTest(name=name, mixer=mixer, attention=attention):
                    for field in shared + value + advantage:
                        if field not in active:
                            setattr(args, field, 0)
                    validate_algorithm_config(args)
                    for key, bad in product(active, (0, -1, True, 2.0, "2", None)):
                        with self.subTest(key=key, bad=bad):
                            invalid = copy.copy(args)
                            setattr(invalid, key, bad)
                            with self.assertRaisesRegex(AssertionError, key):
                                validate_algorithm_config(invalid)

    def test_qatten_attention_key_modes(self) -> None:
        """Check the default and supported key inputs in all three presets.

        Returns:
            None. Only the Qatten mixer requires a valid attention key mode.
        """
        for name in ("qplex", "cds", "emc"):
            with self.subTest(name=name):
                args = configured_args(name, batch_size_run=1, mixer="qplex_qatten")
                self.assertEqual(args.attention_key_mode, "state")
                validate_algorithm_config(args)
                args.attention_key_mode = "selected_q"
                validate_algorithm_config(args)
                for invalid in ("max_q", "selected", True, False, None):
                    args.attention_key_mode = invalid
                    with self.assertRaisesRegex(AssertionError, "attention_key_mode"):
                        validate_algorithm_config(args)

                old = configured_args(
                    name,
                    batch_size_run=1,
                    mixer="qplex_qatten",
                    include_q_values_in_attention_keys=True,
                )
                with self.assertRaisesRegex(AssertionError, "attention_key_mode"):
                    validate_algorithm_config(old)

                del args.attention_key_mode
                for mixer in ("qplex", None):
                    args.mixer = mixer
                    validate_algorithm_config(args)

    def test_qatten_advantage_depth(self) -> None:
        """Check both advantage branches before training or direct mixer construction.

        Returns:
            None. Plain QPLEX retains its default mixer. Qatten accepts the preset's
            three layers with attention and only one or two layers without it.
        """
        args = configured_args("qplex", batch_size_run=1)
        self.assertEqual(args.mixer, "qplex")
        self.assertEqual(args.adv_hypernet_layers, 3)
        self.assertEqual(args.advantage_attention_heads, 10)
        self.assertTrue(args.use_mixer_state_weights)
        args.mixer = "qplex_qatten"
        validate_algorithm_config(args)
        for name in ("qplex", "cds", "emc"):
            args = configured_args(
                name,
                batch_size_run=1,
                mixer="qplex_qatten",
                use_advantage_attention=False,
                advantage_attention_heads=0,
            )
            for depth in (1, 2):
                with self.subTest(name=name, depth=depth):
                    args.adv_hypernet_layers = depth
                    args.advantage_hypernet_hidden_dim = 0 if depth == 1 else 8
                    validate_algorithm_config(args)
                    qplexSimpleAdvantageWeights(args)
            for depth in (0, 3, True, 1.5):
                with self.subTest(name=name, depth=depth):
                    args.adv_hypernet_layers = depth
                    with self.assertRaisesRegex(AssertionError, "adv_hypernet_layers"):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(AssertionError, "adv_hypernet_layers"):
                        qplexSimpleAdvantageWeights(args)

    def test_invalid_mixer_depth_fails_during_construction(self) -> None:
        """Reject depths that leave hypernetwork layers undefined.

        Returns:
            None: Assertions check both QMIX and QPLEX's simple advantage branch.
        """
        with self.assertRaisesRegex(AssertionError, "hypernet_layers"):
            qmixMixer(configured_args("qmix", hypernet_layers=0))
        with self.assertRaisesRegex(AssertionError, "adv_hypernet_layers"):
            qplexSimpleAdvantageWeights(configured_args("qplex", adv_hypernet_layers=3))

    def test_every_shipped_config_constructs_its_components(self) -> None:
        """Verify every shipped config constructs its components.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        paths = sorted((ROOT / "pymarlzooplus/config/algs").glob("*.yaml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(algorithm=path.stem):
                pyro.clear_param_store()
                pyro.set_rng_seed(12)
                args = configured_args(path.stem)
                scheme, groups, _, _ = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                if args.has_explorer and path.stem != "ices":
                    EXPLORERS[args.explorer](scheme, groups, args, args.episode_limit, Logger())
                if path.stem in {"cds", "qplex", "emc", "maser", "maven", "magic"}:
                    optimizer = learner.optimiser
                    self.assertIsInstance(optimizer, torch.optim.RMSprop)
                    self.assertEqual(
                        optimizer.defaults["alpha"], 0.97 if path.stem == "magic" else 0.99
                    )
                    self.assertEqual(
                        optimizer.defaults["eps"], 0.000001 if path.stem == "magic" else 0.00001
                    )
                elif path.stem in {"mat_dec", "commformer"}:
                    self.assertIsInstance(learner.optimizer, torch.optim.Adam)
                    self.assertEqual(learner.optimizer.defaults["eps"], 0.00001)

    def test_canonical_transformer_options_reach_real_updates(self) -> None:
        """Verify canonical transformer options reach real updates.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ["mat_dec", "commformer"]:
            with self.subTest(algorithm=name):
                torch.manual_seed(12)
                args = configured_args(
                    name,
                    optim_eps=0.00003,
                    grad_norm_clip=0.7,
                    ppo_epochs=2,
                    ppo_clip_epsilon=0.15,
                )
                scheme, groups, batch, _ = make_data(args)
                mac, learner, _ = make_learner(args, scheme, groups)
                rollout_scheme = {key: value for key, value in scheme.items() if key != "filled"}
                rollout_scheme.update(
                    values={"vshape": (1,), "group": "agents"},
                    log_probs={"vshape": (1,), "group": "agents"},
                )
                rollout = buffers.EpisodeBatch(
                    rollout_scheme, groups, batch.batch_size, batch.max_seq_length
                )
                for key in batch.scheme:
                    rollout[key].copy_(batch[key])
                batch = rollout
                before = [p.detach().clone() for p in mac.parameters()]
                self.assertEqual(learner.optimizer.defaults["eps"], 0.00003)
                self.assertEqual(learner.eps_clip, 0.15)
                with mock.patch.object(learner, 'ppo_update', wraps=learner.ppo_update) as update:
                    with mock.patch.object(
                        torch.nn.utils,
                        "clip_grad_norm_",
                        wraps=torch.nn.utils.clip_grad_norm_,
                    ) as clip:
                        learner.train(batch, t_env=10, episode_num=0)
                self.assertEqual(update.call_count, 2)
                self.assertEqual(clip.call_count, 2)
                self.assertTrue(all(call.args[1] == 0.7 for call in clip.call_args_list))
                self.assertTrue(
                    any(not torch.equal(old, new) for old, new in zip(before, mac.parameters()))
                )
                self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))

    def test_maven_uniform_skill_evaluation_is_opt_in(self) -> None:
        """Check that the additional evaluation requires an explicit boolean.

        Returns:
            None. Other presets do not expose this switch and invalid values
            fail before runner creation.
        """
        args = configured_args("maven", batch_size_run=1)
        self.assertIs(args.evaluate_uniform_skills, False)
        self.assertNotIn("evaluate_uniform_skills", vars(configured_args("qmix")))
        for enabled in (False, True):
            args.evaluate_uniform_skills = enabled
            validate_algorithm_config(args)
        for invalid in ("False", 0, 1, None):
            args.evaluate_uniform_skills = invalid
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(AssertionError, "evaluate_uniform_skills"):
                    validate_algorithm_config(args)

    def test_maven_bandit_log_prob_mode(self) -> None:
        """Check the MAVEN default and reject unsupported replay scoring modes.

        Returns:
            None. Startup and direct bandit construction accept the same modes.
        """
        args = configured_args("maven", batch_size_run=1)
        self.assertEqual(args.bandit_log_prob_mode, "original")
        self.assertNotIn("bandit_log_prob_mode", vars(configured_args("qmix")))
        scheme, groups, _, _ = make_data(args)
        explorer = EXPLORERS[args.explorer]
        for mode in ("original", "logits"):
            with self.subTest(mode=mode):
                args.bandit_log_prob_mode = mode
                validate_algorithm_config(args)
                explorer(scheme, groups, args, args.episode_limit, Logger())
        for invalid in ("unknown", True, 1, None):
            with self.subTest(mode=invalid):
                args.bandit_log_prob_mode = invalid
                with self.assertRaisesRegex(AssertionError, "bandit_log_prob_mode"):
                    validate_algorithm_config(args)
                with self.assertRaisesRegex(AssertionError, "bandit_log_prob_mode"):
                    explorer(scheme, groups, args, args.episode_limit, Logger())

    def test_maven_discriminator_depth_matches_the_saved_network_settings(self) -> None:
        """Check exact hidden layer counts and reject invalid network dimensions.

        Returns:
            None. Zero loss weight keeps the requested classifier. Invalid values
            fail at startup and when constructing the learner directly.
        """
        args = configured_args("maven", batch_size_run=1, mutual_information_loss_coef=0)
        scheme, groups, _, _ = make_data(args)
        for depth in (1, 3):
            args.discriminator_num_layers = depth
            validate_algorithm_config(args)
            mac, learner, _ = make_learner(args, scheme, groups)
            layers = [m for m in learner.discrim.modules() if isinstance(m, torch.nn.Linear)]
            self.assertEqual(len(layers), depth + 1)
            self.assertEqual(layers[-1].out_features, args.num_latent_skills)

        counts = (0, -1, True, 1.5, None)
        for key, invalid in (
            ("hidden_dim", counts),
            ("mixing_embed_dim", counts),
            ("trajectory_encoder_hidden_dim", counts),
            ("discriminator_hidden_dim", counts),
            ("discriminator_num_layers", counts),
            ("mutual_information_loss_coef", (True, float("inf"), 1e-50, 1e40)),
        ):
            for value in invalid:
                with self.subTest(key=key, value=value):
                    options = SimpleNamespace(**{**vars(args), key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(options)
                    with self.assertRaisesRegex(AssertionError, key):
                        REGISTRIES["learners"][args.learner](mac, scheme, Logger(), options)

    def test_maven_bandit_requires_usable_history_and_updates(self) -> None:
        """Check startup and direct construction against the bandit's sampling rules.

        Returns:
            None. A one-record history supports larger replacement samples.
            Empty histories, empty updates and unrepresentable weights fail early.
        """
        args = configured_args(
            "maven",
            batch_size_run=1,
            bandit_buffer_size=1,
            bandit_update_epochs=1,
            bandit_batch_size=4,
            bandit_entropy_coef=0,
        )
        scheme, groups, _, _ = make_data(args)
        explorer = EXPLORERS[args.explorer]
        validate_algorithm_config(args)
        bandit = explorer(scheme, groups, args, args.episode_limit, Logger())
        state = torch.randn(1, args.state_shape)
        bandit.train(state, bandit.sample(state), [1.0], t=1)
        self.assertEqual(len(bandit.buffer), 1)

        counts = (0, -1, True, 1.5, "1", None)
        for key, invalid in (
            ("num_latent_skills", counts),
            ("bandit_buffer_size", counts),
            ("bandit_update_epochs", counts),
            ("bandit_batch_size", counts),
            ("bandit_entropy_coef", (False, None, float("nan"), 1e40, 1e-50)),
        ):
            for value in invalid:
                with self.subTest(key=key, value=value):
                    options = SimpleNamespace(**{**vars(args), key: value})
                    with self.assertRaisesRegex(AssertionError, key):
                        validate_algorithm_config(options)
                    with self.assertRaisesRegex(AssertionError, key):
                        explorer(scheme, groups, options, args.episode_limit, Logger())

    def test_maven_bandit_updates_with_descriptive_config(self) -> None:
        """Verify maven bandit updates with descriptive config.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        torch.manual_seed(12)
        args = configured_args("maven")
        self.assertNotIn("latent_skill_embed_dim", vars(args))
        scheme, groups, _, _ = make_data(args)
        explorer = EXPLORERS[args.explorer](scheme, groups, args, args.episode_limit, Logger())
        states = torch.randn(args.batch_size, args.state_shape)
        skills = explorer.sample(states)
        self.assertEqual(skills.shape, (args.batch_size, args.num_latent_skills))
        before = [p.detach().clone() for p in explorer.policy.parameters()]
        explorer.train(states, skills, [1.0, 2.0, 3.0], t=10)
        self.assertEqual(explorer.buffer.maxlen, args.bandit_buffer_size)
        self.assertTrue(
            any(not torch.equal(old, new) for old, new in zip(before, explorer.policy.parameters()))
        )
        self.assertTrue(all(torch.isfinite(p).all() for p in explorer.policy.parameters()))

    def test_eoi_explorer_updates_and_overrides_actions(self) -> None:
        """Exercise both learned components in EOI exploration mode.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        torch.manual_seed(12)
        args = configured_args(
            "eoi",
            eoi_mode="exploration",
            eoi_batch_size=4,
            eoi_exploration_episode_prob=1.0,
            eoi_action_override_prob=1.0,
        )
        scheme, groups, batch, _ = make_data(args)
        explorer = EXPLORERS[args.explorer](scheme, groups, args, args.episode_limit, Logger())
        modules = [explorer.eoi_net, explorer.ivf]
        before = [[p.detach().clone() for p in module.parameters()] for module in modules]
        explorer.train(batch[: args.batch_size])
        for old_parameters, module in zip(before, modules):
            self.assertTrue(
                any(
                    not torch.equal(old, new)
                    for old, new in zip(old_parameters, module.parameters())
                )
            )
            self.assertTrue(all(torch.isfinite(p).all() for p in module.parameters()))
        data = {
            "obs": [
                [batch["obs"][b, 0, a].numpy().copy() for a in range(args.n_agents)]
                for b in range(args.batch_size)
            ],
            "avail_actions": batch["avail_actions"][: args.batch_size, 0].numpy().copy(),
        }
        actions = torch.zeros(args.batch_size, args.n_agents, dtype=torch.long)
        explorer.select_actions(actions, t=0, test_mode=False, data=data)
        self.assertEqual(explorer.ivf_flag, [True] * args.batch_size)
        self.assertTrue(((actions >= 0) & (actions < args.n_actions)).all())

    def test_running_normalization_requires_real_boolean_switches(self) -> None:
        """Check each preset's declared normalization fields before model allocation.

        Returns:
            None. Reward-only learners require no return setting. Learners
            with their own value normalizer require exactly False for both.
        """
        directory = ROOT / "pymarlzooplus" / "config" / "algs"
        for path in sorted(directory.glob("*.yaml")):
            base = configured_args(path.stem)
            if base.runner == "episode":
                base.batch_size_run = 1
            if "standardise_rewards" not in vars(base):
                continue
            validate_algorithm_config(base)
            constructor = REGISTRIES["learners"][base.learner]
            fixed = path.stem in ("happo", "mat_dec", "commformer")
            for key in ("standardise_rewards", "standardise_returns"):
                if key not in vars(base):
                    continue
                invalid = ("False", 0, None, True) if fixed else ("False", 0, 1, None)
                for value in invalid:
                    with self.subTest(name=path.stem, key=key, value=value):
                        args = copy.copy(base)
                        setattr(args, key, value)
                        with self.assertRaisesRegex(AssertionError, key):
                            validate_algorithm_config(args)
                        with self.assertRaisesRegex(AssertionError, key):
                            constructor(None, {}, Logger(), args)

    def test_magic_normalization_defaults_and_switch_types(self) -> None:
        """Check the authors' experiment defaults and both validation paths.

        Returns:
            None. Neither the launcher nor a standalone learner accepts
            strings, numbers or missing boolean values as normalization flags.
        """
        args = configured_args("magic")
        validate_algorithm_config(args)
        learner = REGISTRIES["learners"][args.learner]
        self.assertIs(args.standardise_rewards, False)
        self.assertIs(args.standardise_returns, False)
        self.assertIs(args.standardise_advantages, False)
        for value in ("False", 1, 0, None):
            with self.subTest(value=value):
                invalid = configured_args("magic", standardise_advantages=value)
                with self.assertRaisesRegex(AssertionError, "standardise_advantages"):
                    validate_algorithm_config(invalid)
                with self.assertRaisesRegex(AssertionError, "standardise_advantages"):
                    learner(None, {}, Logger(), invalid)

    def test_magic_uses_canonical_optimizer_and_value_loss_options(self) -> None:
        """Verify magic uses canonical optimizer and value loss options.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        torch.manual_seed(12)
        args = configured_args(
            "magic",
            optim_alpha=0.88,
            optim_eps=0.00003,
            value_loss_coef=0.37,
            grad_norm_clip=0.7,
        )
        scheme, groups, batch, _ = make_data(args)
        mac, learner, _ = make_learner(args, scheme, groups)
        before = [p.detach().clone() for p in mac.parameters()]
        self.assertEqual(learner.optimiser.defaults["alpha"], 0.88)
        self.assertEqual(learner.optimiser.defaults["eps"], 0.00003)
        with mock.patch.object(
            torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
        ) as clip:
            learner.train(batch, t_env=10, episode_num=0)
        clip.assert_called_once()
        self.assertEqual(clip.call_args.args[1], 0.7)
        stats = learner.logger.stats
        self.assertAlmostEqual(
            stats["loss"], stats["action_loss"] + 0.37 * stats["value_loss"], places=5
        )
        self.assertTrue(
            any(not torch.equal(old, new) for old, new in zip(before, mac.parameters()))
        )
        self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))


if __name__ == "__main__":
    unittest.main()
