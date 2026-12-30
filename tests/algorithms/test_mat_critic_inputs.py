from __future__ import annotations

import copy
import unittest
from typing import Any, Dict
from unittest import mock

import torch

from pymarlzooplus.components.action_selection.selectors import masked_policy_logits
from tests.algorithms.test_algorithm_configs import configured_args, validate_algorithm_config
from tests.helpers.component_helpers import (
    REGISTRIES,
    AlgorithmCase,
    collect_actions,
    make_case,
    seed_everything,
)
from tests.images.test_image_observations import image_rollout
from tests.runners.test_runners import runner_case


class TestMatCriticInputs(unittest.TestCase):
    """Check pre-action values through real MAT collection, PPO updates, and resets.

    Fixtures own CPU models and use an in-memory logger. Parallel runner cases use
    bounded, thread-hosted workers with real pipes and close them on context exit.
    """

    def make_mat_case(
        self,
        image: bool,
        individual_obs: bool = False,
        agent_id: bool = True,
    ) -> AlgorithmCase:
        """Build unequal terminal/truncated episodes with empty action storage.

        Args:
            image (bool): Use raw RGB observations and real actor/critic CNNs.
            individual_obs (bool): Duplicate the local observation in critic inputs.
            agent_id (bool): Append agent identity to policy and critic inputs.

        Returns:
            AlgorithmCase: Real MAT components and a five-slot batch containing a
            two-transition terminal episode and a four-transition truncated episode.
            Final observations remain filled; later slots are padding.
        """
        seed_everything(61)
        options = dict(
            batch_size_run=2,
            episode_limit=4,
            obs_individual_obs=individual_obs,
            obs_agent_id=agent_id,
            value_normalization="popart",
        )
        if image:
            case = AlgorithmCase(*image_rollout("mat_dec", **options))
        else:
            case = make_case("mat_dec", **options)
        case.batch["actions"].zero_()
        case.batch["actions_onehot"].zero_()
        case.batch["avail_actions"][..., -1] = 0
        case.batch["filled"].fill_(1)
        case.batch["filled"][0, 3:] = 0
        case.batch["terminated"].zero_()
        case.batch["terminated"][0, 1] = 1
        case.batch["reward"][0, 2:] = 0
        case.batch["reward"][1, 4:] = 0
        return case

    def prepared_sample(self, case: AlgorithmCase) -> Dict[str, Any]:
        """Use production GAE and minibatch preparation for the complete valid batch.

        Args:
            case (AlgorithmCase): Components with collected values and log probabilities.

        Returns:
            Dict[str, Any]: Six valid transitions with tensor fields and the metadata
            required by the production controller. Final observation-only slots and
            padding are excluded by the learner's transition mask.
        """
        returns = case.learner.compute_returns(case.batch)
        advantages = case.learner.compute_advantages(case.batch, returns)
        prepared = case.learner.prepare_data(case.batch, returns, advantages)
        count = len(prepared["obs"])
        self.assertEqual(count, 6)
        return case.learner.create_mini_batch(
            prepared,
            list(range(count)),
            count,
            1,
            case.batch.device,
        )

    def assert_real_update(self, case: AlgorithmCase) -> None:
        """Require finite losses, gradients, optimizer moments, and actual model changes.

        Args:
            case (AlgorithmCase): Owned MAT model and collected batch, updated in place.

        Returns:
            None: Checks the actor and critic separately, including both CNNs for
            image inputs. Bootstrap-only observations remain in the batch.
        """
        groups = {
            "actor": [
                parameter
                for name, parameter in case.mac.agent.named_parameters()
                if not name.startswith("critic.")
            ],
            "critic": list(case.learner.critic.parameters()),
        }
        if case.learner.critic.is_image:
            groups["actor_cnn"] = list(case.mac.agent.cnn.parameters())
            groups["critic_cnn"] = list(case.learner.critic.cnn.parameters())
        before = {
            name: [parameter.detach().clone() for parameter in parameters]
            for name, parameters in groups.items()
        }
        case.learner.train(case.batch, t_env=10, episode_num=0)
        for name, parameters in groups.items():
            self.assertTrue(
                any(not torch.equal(old, new) for old, new in zip(before[name], parameters)),
                name,
            )
            self.assertTrue(all(torch.isfinite(parameter).all() for parameter in parameters))
            gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
            self.assertTrue(gradients, name)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients), name)
            self.assertTrue(any(torch.count_nonzero(gradient) for gradient in gradients), name)
        self.assertTrue(case.learner.optimizer.state)
        for state in case.learner.optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(case.learner.logger.stats)
        for values in case.learner.logger.stats.values():
            self.assertTrue(torch.isfinite(torch.as_tensor(values)).all())

    def test_previous_action_augmentation_is_rejected(self) -> None:
        """Reject unsupported history before constructing a MAT controller or its networks.

        Returns:
            None: Both merged-configuration validation and direct controller construction
            identify obs_last_action=True as invalid instead of silently ignoring it.
        """
        args = configured_args("mat_dec", obs_last_action=True)
        with self.assertRaisesRegex(AssertionError, "obs_last_action=False"):
            validate_algorithm_config(args)
        with self.assertRaisesRegex(AssertionError, "obs_last_action=False"):
            REGISTRIES["controllers"]["mat_mac"]({}, {}, args)

    @torch.no_grad()
    def test_collection_decodes_once_and_preserves_agent_sampling_order(self) -> None:
        """Compare MAT-Dec collection with the original per-agent computation.

        Returns:
            None. Greedy and sampled actions, log probabilities and the CPU
            generator state match exactly with and without availability masks.
            A single decoder pass supplies all agents in the selected batch.
        """
        case = self.make_mat_case(image=False)
        actor = case.mac.agent
        observations = torch.randn(2, case.args.n_agents, actor.input_shape)
        available = case.batch["avail_actions"][:, 0].clone()
        available.fill_(1)
        available[0, 0, 0] = 0
        available[1, 1, -1] = 0
        for greedy in (False, True):
            for mask in (None, available):
                with self.subTest(greedy=greedy, masked=mask is not None):
                    state = torch.get_rng_state()
                    actions, logs = [], []
                    for i in range(case.args.n_agents):
                        scores = actor.decoder(observations)[:, i, :]
                        if mask is not None:
                            scores = masked_policy_logits(scores, mask[:, i, :])
                        policy = torch.distributions.Categorical(logits=scores)
                        action = policy.probs.argmax(dim=-1) if greedy else policy.sample()
                        actions.append(action)
                        logs.append(policy.log_prob(action))
                    expected_state = torch.get_rng_state()
                    torch.set_rng_state(state)
                    with mock.patch.object(
                        actor.decoder,
                        "forward",
                        wraps=actor.decoder.forward,
                    ) as decode:
                        chosen, scores = actor.discrete_autoregreesive_act(
                            observations,
                            observations.shape[0],
                            mask,
                            greedy,
                        )
                    decode.assert_called_once_with(observations)
                    self.assertTrue(torch.equal(torch.get_rng_state(), expected_state))
                    self.assertTrue(torch.equal(chosen, torch.stack(actions, dim=1).unsqueeze(-1)))
                    self.assertTrue(torch.equal(scores, torch.stack(logs, dim=1).unsqueeze(-1)))

    def test_collection_values_survive_action_storage_and_ppo_preparation(self) -> None:
        """Keep rollout baselines unchanged before the first genuine parameter update.

        Returns:
            None: Checks both observation formats and all supported observation/ID
            feature combinations, then trains real actors and critics with PopArt.
        """
        for image in (False, True):
            for individual_obs in (False, True):
                for agent_id in (False, True):
                    with self.subTest(
                        image=image,
                        individual_obs=individual_obs,
                        agent_id=agent_id,
                    ):
                        case = self.make_mat_case(image, individual_obs, agent_id)
                        parameters = list(case.mac.parameters())
                        before = [parameter.detach().clone() for parameter in parameters]
                        actions = collect_actions(case)
                        self.assertTrue(
                            case.batch["avail_actions"].gather(-1, actions.unsqueeze(-1)).all()
                        )
                        with torch.no_grad():
                            for t in range(case.batch.max_seq_length):
                                values, logs, _ = case.mac.evaluate_actions(case.batch, t=t)
                                torch.testing.assert_close(
                                    values.reshape_as(case.batch["values"][:, t]),
                                    case.batch["values"][:, t],
                                    rtol=0,
                                    atol=0,
                                )
                                torch.testing.assert_close(
                                    logs.reshape_as(case.batch["log_probs"][:, t]),
                                    case.batch["log_probs"][:, t],
                                    rtol=0,
                                    atol=0,
                                )
                            full = case.learner.critic(case.batch)
                            torch.testing.assert_close(
                                full.reshape_as(case.batch["values"]),
                                case.batch["values"],
                                rtol=1e-5,
                                atol=1e-7,
                            )
                            sample = self.prepared_sample(case)
                            values, logs, _ = case.mac.evaluate_actions(sample, t=0)
                            torch.testing.assert_close(values, sample["values"].reshape(-1, 1))
                            torch.testing.assert_close(logs, sample["log_probs"].reshape(-1, 1))
                        for old, new in zip(before, parameters):
                            torch.testing.assert_close(old, new, rtol=0, atol=0)
                        self.assert_real_update(case)

    def test_joint_observations_receive_gradients_without_current_action_inputs(self) -> None:
        """Require a centralized observation value with no current-action gradient path.

        Returns:
            None: Missing or nonfinite current-action fields cannot alter vector/image
            values. The first agent's value still differentiates through both agents'
            observations and the critic parameters.
        """
        for image in (False, True):
            with self.subTest(image=image):
                case = self.make_mat_case(image)
                obs = case.batch["obs"].detach().clone().requires_grad_()
                actions = case.batch["actions_onehot"].detach().clone().requires_grad_()
                inputs = {
                    "obs": obs,
                    "actions_onehot": actions,
                    "batch_size": case.batch.batch_size,
                    "max_seq_length": case.batch.max_seq_length,
                    "device": case.batch.device,
                }
                values = case.learner.critic(inputs)
                obs_grad, action_grad = torch.autograd.grad(
                    values[0, 0].sum(),
                    (obs, actions),
                    allow_unused=True,
                )
                self.assertIsNone(action_grad)
                self.assertTrue(torch.isfinite(obs_grad).all())
                for agent in range(case.args.n_agents):
                    self.assertGreater(obs_grad[0, 0, agent].abs().sum().item(), 0)
                with torch.no_grad():
                    actions.fill_(float("nan"))
                    torch.testing.assert_close(case.learner.critic(inputs), values, rtol=0, atol=0)
                    del inputs["actions_onehot"]
                    torch.testing.assert_close(case.learner.critic(inputs), values, rtol=0, atol=0)

    def test_parallel_rollout_values_and_bootstrap_remain_consistent_across_resets(self) -> None:
        """Keep pre-reset endpoints separate from newly reset episodes and their actions.

        Returns:
            None: Real parallel collection with unequal episode lengths preserves
            every stored value. Final returns bootstrap only on time limits, and a
            second rollout cannot change the first batch or its endpoint values.
        """
        for time_limit in (False, True):
            with self.subTest(time_limit=time_limit):
                seed_everything(61)
                with runner_case(
                    "mat_dec",
                    parallel=True,
                    time_limit=time_limit,
                ) as (case, runner):
                    first, _ = runner.run()
                    original = copy.deepcopy(first)
                    for rollout in range(2):
                        case.batch = first if rollout == 0 else runner.run()[0]
                        batch = case.batch
                        with torch.no_grad():
                            predicted = case.learner.critic(batch).reshape_as(batch["values"])
                            filled = batch["filled"].squeeze(-1).bool()
                            torch.testing.assert_close(predicted[filled], batch["values"][filled])
                            sample = self.prepared_sample(case)
                            values, _, _ = case.mac.evaluate_actions(sample, t=0)
                            torch.testing.assert_close(values, sample["values"].reshape(-1, 1))
                            returns = case.learner.compute_returns(batch)
                            baselines = case.learner.value_normalizer.denormalize(batch["values"])
                        for episode, length in enumerate((2, 4)):
                            self.assertEqual(batch["obs"][episode, 0, 0, 0].item(), 0)
                            self.assertEqual(batch["obs"][episode, length, 0, 0].item(), length)
                            self.assertEqual(
                                batch["terminated"][episode, length - 1].item(),
                                int(not time_limit),
                            )
                            endpoint = baselines[episode, length]
                            expected = torch.ones_like(endpoint)
                            if time_limit:
                                expected = expected + case.args.gamma * endpoint
                            torch.testing.assert_close(returns[episode, length - 1], expected)
                    for key in first.scheme:
                        torch.testing.assert_close(first[key], original[key], rtol=0, atol=0)
                    self.assert_real_update(case)

    def test_encoder_uses_only_observations_and_enabled_features(self) -> None:
        """Compare values with an encoder that has no reserved action dimensions.

        Returns:
            None: Vector/image widths contain only observation features and enabled
            IDs. Independently assembled inputs produce identical values, including
            image configurations with no auxiliary scalar features. Constructing the
            critic requires no action field in its schema.
        """
        for image in (False, True):
            for individual_obs in (False, True):
                for agent_id in (False, True):
                    with self.subTest(
                        image=image,
                        individual_obs=individual_obs,
                        agent_id=agent_id,
                    ):
                        case = self.make_mat_case(image, individual_obs, agent_id)
                        critic = case.learner.critic
                        args = case.args
                        obs_width = (
                            args.cnn_features_dim if image else case.batch.scheme["obs"]["vshape"]
                        )
                        width = obs_width * (1 + int(individual_obs))
                        if agent_id:
                            width += args.n_agents
                        self.assertEqual(critic.input_shape, width)
                        reference_encoder = type(critic.encoder)(
                            width,
                            args.transformer_num_blocks,
                            args.transformer_embed_dim,
                            args.transformer_num_heads,
                            args.n_agents,
                        )
                        reference_encoder.load_state_dict(critic.encoder.state_dict(), strict=True)
                        schema = {"obs": case.batch.scheme["obs"]}
                        observation_critic = type(critic)(schema, args)
                        observation_critic.load_state_dict(critic.state_dict(), strict=True)
                        collect_actions(case)
                        with torch.no_grad():
                            obs = critic.cnn(case.batch["obs"]) if image else case.batch["obs"]
                            features = [obs, obs] if individual_obs else [obs]
                            if agent_id:
                                identity = torch.eye(args.n_agents).expand(*obs.shape[:2], -1, -1)
                                features.append(identity)
                            reference_inputs = torch.cat(features, dim=-1)
                            expected = reference_encoder(
                                reference_inputs.reshape(-1, args.n_agents, width)
                            )
                            torch.testing.assert_close(critic(case.batch), expected, rtol=0, atol=0)
                            torch.testing.assert_close(
                                observation_critic(case.batch),
                                expected,
                                rtol=0,
                                atol=0,
                            )


if __name__ == "__main__":
    unittest.main()
