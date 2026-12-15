"""Run all CPU algorithm/component contracts without optional simulator dependencies."""

import sys
import unittest

MODULES = (
    "tests.test_config_encoding",
    "tests.test_package_metadata",
    "tests.test_output_paths",
    "tests.test_startup_seeding",
    "tests.test_mpe_seeding",
    "tests.test_search_launcher",
    "tests.test_parallel_workers",
    "tests.test_sacred_compatibility",
    "tests.test_import_helpers",
    "tests.test_modular_components",
    "tests.test_nstep_returns",
    "tests.test_truncation_masks",
    "tests.test_cds_numerical_stability",
    "tests.test_qplex_action_masking",
    "tests.test_auxiliary_masks",
    "tests.test_maddpg_target_history",
    "tests.test_mat_critic_inputs",
    "tests.test_commformer_graphs",
    "tests.test_maven_discriminator",
    "tests.test_maser_auxiliary",
    "tests.test_maser_exploration",
    "tests.test_ices_returns",
    "tests.test_normalization_masks",
    "tests.test_emc_memory",
    "tests.test_algorithm_matrix",
    "tests.test_network_components",
    "tests.test_mixers",
    "tests.test_data_components",
    "tests.test_exploration_components",
    "tests.test_runners",
    "tests.test_episode_endings",
    "tests.test_torch_utils",
    "tests.test_proportional",
    "tests.test_prioritized_replay",
    "tests.test_ices_explorer",
    "tests.test_algorithm_configs",
    "tests.test_training_regressions",
    "tests.test_checkpoint_regressions",
    "tests.test_checkpoint_normalization",
    "tests.test_popart_checkpoint",
    "tests.test_ppo_checkpoint",
    "tests.test_checkpoint_evaluation",
    "tests.test_image_observations",
    "tests.test_image_encoder_layouts",
)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromNames(MODULES)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
