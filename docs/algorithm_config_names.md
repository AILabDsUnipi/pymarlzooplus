# Algorithm configuration parameter names

Algorithm YAML files are organized into commented sections. Every parameter has an inline description, including units, restrictions, and known legacy options with no effect. Values and training behavior are unchanged.

Use the names below in custom YAML files and command-line overrides. The previous names are no longer read by configuration consumers. Internal model attribute names and checkpoint tensor keys are unchanged.

| Previous name | Current name | Algorithm configs |
| --- | --- | --- |
| `adv_hypernet_embed` | `advantage_hypernet_hidden_dim` | cds, emc, qplex |
| `alpha` | `legacy_cds_alpha` | cds |
| `alpha` | `maser_subgoal_individual_q_weight` | maser |
| `attend_reg_coef` | `attention_logit_reg_coef` | cds, emc |
| `bandit_batch` | `bandit_batch_size` | maven |
| `bandit_buffer` | `bandit_buffer_size` | maven |
| `bandit_iters` | `bandit_update_epochs` | maven |
| `beta` | `cds_intrinsic_reward_coef` | cds |
| `beta1` | `cds_identity_coef` | cds |
| `beta2` | `cds_policy_diversity_coef` | cds |
| `burn_in_period` | `replay_burn_in_episodes` | cds, emc |
| `dec_agent` | `use_decentralized_actor` | commformer |
| `depth` | `transformer_num_blocks` | updet |
| `dis` | `maser_distance_loss_coef` | maser |
| `discrim_layers` | `discriminator_num_layers` | maven |
| `discrim_size` | `discriminator_hidden_dim` | maven |
| `emb` | `transformer_embed_dim` | updet |
| `embedding_dim` | `world_action_embed_dim` | ices |
| `entropy_scaling` | `bandit_entropy_coef` | maven |
| `eoi_b2_reg` | `eoi_entropy_coef` | eoi |
| `episode_ratio` | `eoi_exploration_episode_prob` | eoi |
| `epochs` | `ppo_epochs` | commformer, happo, ippo, ippo_ns, mappo, mappo_ns, mat_dec |
| `eps_clip` | `ppo_clip_epsilon` | commformer, happo, ippo, ippo_ns, mappo, mappo_ns, mat_dec |
| `expl` | `maser_exploration_loss_coef` | maser |
| `explore_ratio` | `eoi_action_override_prob` | eoi |
| `gat_encoder_out_size` | `graph_encoder_output_dim` | magic |
| `ge_num_heads` | `graph_encoder_num_heads` | magic |
| `heads` | `transformer_num_heads` | updet |
| `hypernet_embed` | `hypernet_hidden_dim` | cds, emc, ices, qmix, qmix_ns, qplex, updet |
| `ind` | `maser_individual_td_loss_coef` | maser |
| `int_c_lr` | `intrinsic_critic_lr` | ices |
| `int_ent_coef` | `intrinsic_entropy_coef` | ices |
| `int_finish` | `intrinsic_action_prob_finish` | ices |
| `int_lr` | `intrinsic_actor_lr` | ices |
| `int_ratio` | `intrinsic_action_prob_start` | ices |
| `is_adv_attention` | `use_advantage_attention` | cds, emc |
| `is_minus_one` | `subtract_one_from_advantage_weights` | cds, emc, qplex |
| `is_stop_gradient` | `legacy_stop_advantage_gradient` | cds, emc |
| `ivf_alpha_intrinsic_r` | `ivf_intrinsic_reward_coef` | eoi |
| `ivf_tau` | `ivf_target_update_coef` | eoi |
| `lam` | `maser_intrinsic_reward_coef` | maser |
| `lambda_` | `cds_local_q_l1_coef` | cds |
| `mask_dead` | `mask_inactive_agents_in_attention` | cds, emc |
| `mi_loss` | `mutual_information_loss_coef` | maven |
| `mix` | `maser_auxiliary_loss_coef` | maser |
| `n_block` | `transformer_num_blocks` | commformer, mat_dec |
| `n_embd` | `transformer_embed_dim` | commformer, mat_dec |
| `n_head` | `mixer_attention_heads` | cds, emc |
| `n_head` | `transformer_num_heads` | commformer, mat_dec |
| `noise_dim` | `num_latent_skills` | maven |
| `noise_embedding_dim` | `latent_skill_embed_dim` | maven |
| `nonlinear` | `include_q_values_in_attention_keys` | cds, emc |
| `num_circle` | `training_updates_per_collection` | shared default; EMC override |
| `num_kernel` | `advantage_attention_heads` | cds, emc, qplex |
| `num_mini_batch` | `ppo_num_minibatches` | commformer, happo, mat_dec |
| `post_ratio` | `communication_graph_freeze_fraction` | commformer |
| `post_stable` | `freeze_communication_graph` | commformer |
| `pred_s_len` | `world_prediction_horizon` | ices |
| `predict_net_dim` | `observation_predictor_hidden_dim` | cds |
| `reg` | `actor_logit_l2_coef` | maddpg, maddpg_ns |
| `rnn_agg_size` | `trajectory_encoder_hidden_dim` | maven |
| `sparsity` | `communication_edge_fraction` | commformer |
| `state_bias` | `use_mixer_state_bias` | cds, emc |
| `step_penalty` | `extrinsic_step_penalty` | ices |
| `target_update_interval` | `target_update_interval_episodes` | cds, emc, ices, maser, maven, qplex |
| `use_individual_Q` | `use_individual_q_outputs` | emc |
| `use_max_grad_norm` | `use_grad_norm_clip` | commformer, mat_dec |
| `warmup` | `communication_graph_warmup_steps` | commformer |
| `weighted_head` | `use_mixer_state_weights` | cds, emc, qplex |
| `world_bl_lr` | `world_baseline_lr` | ices |
| `world_clip_param` | `world_grad_clip` | ices |
| `world_gamma` | `world_lr_decay_factor` | ices |
| `z_dim` | `world_latent_dim` | ices |

Conventional framework selectors (`name`, `runner`, `mac`, `agent`, `learner`, and `mixer`) and established RL notation such as `lr` and `gamma` retain their names; their roles are documented beside each setting.
