"""Run all CPU algorithm/component contracts without optional simulator dependencies."""

import sys
import unittest

MODULES = (
    "tests.runtime.test_config_encoding",
    "tests.runtime.test_package_metadata",
    "tests.runtime.test_output_paths",
    "tests.runtime.test_startup_seeding",
    "tests.environments.test_mpe_seeding",
    "tests.runtime.test_search_launcher",
    "tests.runners.test_parallel_workers",
    "tests.runtime.test_sacred_compatibility",
    "tests.infrastructure.test_import_helpers",
    "tests.infrastructure.test_test_layout",
    "tests.algorithms.test_policy_consistency",
    "tests.algorithms.test_updet_entities",
    "tests.components.test_modular_components",
    "tests.algorithms.test_learning_boundaries",
    "tests.algorithms.test_nstep_returns",
    "tests.algorithms.test_coma_critic",
    "tests.algorithms.test_ppo_advantages",
    "tests.algorithms.test_truncation_masks",
    "tests.algorithms.test_cds_numerical_stability",
    "tests.algorithms.test_qplex_action_masking",
    "tests.algorithms.test_auxiliary_masks",
    "tests.algorithms.test_maddpg_target_history",
    "tests.algorithms.test_mat_critic_inputs",
    "tests.algorithms.test_commformer_graphs",
    "tests.algorithms.test_maven_discriminator",
    "tests.algorithms.test_maser_auxiliary",
    "tests.algorithms.test_maser_exploration",
    "tests.algorithms.test_ices_returns",
    "tests.algorithms.test_eoi",
    "tests.algorithms.test_normalization_masks",
    "tests.components.test_emc_memory",
    "tests.algorithms.test_algorithm_matrix",
    "tests.components.test_network_components",
    "tests.components.test_mixers",
    "tests.components.test_data_components",
    "tests.components.test_exploration_components",
    "tests.runners.test_runners",
    "tests.environments.test_episode_endings",
    "tests.utilities.test_torch_utils",
    "tests.utilities.test_time_utils",
    "tests.utilities.test_logger_utils",
    "tests.plotting.test_latex_table_utils",
    "tests.components.test_proportional",
    "tests.components.test_prioritized_replay",
    "tests.components.test_replay_checkpoint",
    "tests.components.test_replay_storage",
    "tests.components.test_ices_explorer",
    "tests.algorithms.test_algorithm_configs",
    "tests.algorithms.test_training_regressions",
    "tests.algorithms.test_checkpoint_regressions",
    "tests.algorithms.test_checkpoint_normalization",
    "tests.components.test_popart_checkpoint",
    "tests.algorithms.test_ppo_checkpoint",
    "tests.runtime.test_checkpoint_evaluation",
    "tests.images.test_image_observations",
    "tests.images.test_image_encoder_layouts",
)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromNames(MODULES)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
