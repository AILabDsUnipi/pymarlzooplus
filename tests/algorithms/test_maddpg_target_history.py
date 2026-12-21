from __future__ import annotations

import copy
import math
import unittest
from typing import List, Optional, Tuple, Union
from unittest import mock

import torch
from torch import Tensor, nn

from tests.helpers.component_helpers import AlgorithmCase, load_modules, make_case, seed_everything
from tests.algorithms.test_algorithm_configs import validate_algorithm_config
from tests.images.test_image_observations import image_rollout
from tests.runners.test_runners import runner_case


class TestMaddpgTargetHistory(unittest.TestCase):
    """Check complete target histories, independent resets and real masked critic updates.

    Each test owns its real controllers, critics, optimizers and replay tensors. Forward
    hooks observe calculations without replacing them; runner fixtures close their owned
    environment. No recurrent state is shared between fixture cases.
    """

    def test_gumbel_uses_logits_random_stream(self) -> None:
        """Check device-local noise and differentiable action probabilities.

        Returns:
            None. A reseeded draw on the logits' device reproduces the sample.
        """
        (controller,) = load_modules("controllers.maddpg_controller")
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                logits = torch.zeros(3, 5, device=device, dtype=torch.float64, requires_grad=True)
                torch.manual_seed(31)
                uniform = torch.empty_like(logits).uniform_()
                expected = (-torch.log(-torch.log(uniform + 1e-20) + 1e-20)).softmax(-1)
                torch.manual_seed(31)
                actual = controller.gumbel_softmax_sample(logits, 1.0)
                torch.testing.assert_close(actual, expected)
                actual[:, 0].sum().backward()
                self.assertGreater(logits.grad.abs().sum().item(), 0)

    def _configure_networks(self, case: AlgorithmCase) -> None:
        """Give real actors and critics an analytically identifiable history dependence.

        Args:
            case: Shared or non-shared MADDPG components. The target actor's constant
                encoded feature drives a real GRU: its first action is 1, but its
                second and later actions are 0. Feed-forward actors always select 1.

        Returns:
            None: Sets target actors and both critics in place. Each live critic returns
                1 + the first agent's action-0 indicator; each target critic returns
                1 + 4 times that indicator. Normalization is disabled and hard target
                updates are deferred, keeping this independent numerical oracle fixed.
        """
        case.args.standardise_rewards = False
        case.args.standardise_returns = False
        case.args.gamma = 1.0
        case.args.target_update_interval_or_tau = 200
        learner = case.learner
        if case.args.name == "maddpg":
            actors = (learner.target_mac.agent,)
            critics = (learner.critic.critic,)
            target_critics = (learner.target_critic.critic,)
        else:
            actors = learner.target_mac.agent.agents
            critics = learner.critic.critics
            target_critics = learner.target_critic.critics
        with torch.no_grad():
            for actor in actors:
                for parameter in actor.parameters():
                    parameter.zero_()
                actor.fc1.bias[0] = 1.0
                if case.args.use_rnn:
                    actor.rnn.weight_ih[2 * case.args.hidden_dim, 0] = 1.0
                else:
                    actor.rnn.bias[0] = 0.25
                actor.fc2.weight[0, 0] = 1.0
                actor.fc2.bias[1] = 0.5
                actor.fc2.bias[2] = -1.0
            for models, scale in ((critics, 1.0), (target_critics, 4.0)):
                for critic in models:
                    for parameter in critic.parameters():
                        parameter.zero_()
                    joint_action_start = -case.args.n_agents * case.args.n_actions
                    critic.fc1.weight[0, joint_action_start] = 1.0
                    critic.fc1.bias[0] = 1.0
                    critic.fc2.weight[0, 0] = 1.0
                    critic.fc3.weight[0, 0] = scale
                    critic.fc3.bias[0] = 1.0 - scale

    def _case(
        self,
        name: str,
        images: bool = False,
        recurrent: bool = True,
        teammate_actions: str = "replay",
        target_action_mode: str = "greedy",
    ) -> AlgorithmCase:
        """Build two independent episodes with different lengths and ending semantics.

        Args:
            name: Shipped shared or non-shared MADDPG configuration name.
            images: Use real CNN encoders and raw pixel observations when True.
            recurrent: Select GRU policies or the supported feed-forward alternative.
            teammate_actions: Source of the other agents' actions in the actor loss.
            target_action_mode: How target policies supply actions to the bootstrap critic.

        Returns:
            AlgorithmCase: One one-transition truncation and one two-transition true
                termination, with their own final observations and trailing padding.
                Replay actions are zero, so current critic values are exactly two.
        """
        seed_everything(19)
        options = dict(
            use_rnn=recurrent,
            standardise_rewards=False,
            standardise_returns=False,
            actor_teammate_actions=teammate_actions,
            target_action_mode=target_action_mode,
        )
        if images:
            case = AlgorithmCase(*image_rollout(name, batch_size_run=1, **options))
        else:
            case = make_case(name, **options)
        validate_algorithm_config(case.args)
        case.batch["filled"].zero_()
        case.batch["filled"][0, :2] = 1
        case.batch["filled"][1, :3] = 1
        case.batch["terminated"].zero_()
        case.batch["terminated"][1, 1] = 1
        case.batch["reward"].zero_()
        case.batch["actions"].zero_()
        case.batch["actions_onehot"].zero_()
        case.batch["actions_onehot"][..., 0] = 1
        case.batch["avail_actions"].fill_(1)
        self._configure_networks(case)
        return case

    def _update(
        self, case: AlgorithmCase, weights: Optional[Tuple[float, ...]] = None
    ) -> Tensor:
        """Compare a real update to an independently reset, complete target unroll.

        Args:
            case: Owned real components and complete episode rows, including final states.
            weights: Optional episode importance weights, aligned with the replay rows.

        Returns:
            Tensor: Observed target joint actions with axes (batch, time, agents, N*A).
                Verifies target actions/values, actual critic loss and target mean, finite
                nonzero gradients, actor/critic updates, replay ownership and no gradients
                in target networks. Hooks only record tensors and are always removed.
        """
        learner, batch = case.learner, case.batch
        batch_size, steps = batch.batch_size, batch.max_seq_length - 1
        reference = copy.deepcopy(learner.target_mac)
        reference.init_hidden(batch_size)
        with torch.no_grad():
            reference.forward(batch, 0)
            logits = [reference.forward(batch, t) for t in range(1, steps + 1)]
        if case.args.target_action_mode == "greedy":
            expected_index = 0 if case.args.use_rnn else 1
            self.assertTrue((torch.stack(logits, dim=1).argmax(-1) == expected_index).all())
            expected_actions = torch.zeros_like(batch["actions_onehot"][:, 1:])
            expected_actions[..., expected_index] = 1.0
        else:
            # Reproduce OpenAI's SoftCategoricalPd.sample from uniform draws, independently
            # of the production sampler. Only successor observations consume draws.
            seed_everything(73)
            samples = []
            for scores in logits:
                uniform = torch.rand_like(scores)
                samples.append((scores - torch.log(-torch.log(uniform))).softmax(dim=-1))
            expected_actions = torch.stack(samples, dim=1)
            expected_actions[batch["avail_actions"][:, 1:] == 0] = 0.0
        expected_joint = expected_actions.reshape(batch_size, steps, 1, -1).expand(
            -1, -1, case.args.n_agents, -1
        )
        # Match the order of the two affine layers for exact float32 comparisons.
        expected_values = 4.0 * (1.0 + expected_joint[..., 0]) - 3.0
        expected_targets = batch["reward"][:, :-1] + (
            case.args.gamma * (1 - batch["terminated"][:, :-1].float()) * expected_values
        )
        valid = batch["filled"][:, :-1].float() * batch["filled"][:, 1:].float()
        importance = torch.ones(batch_size) if weights is None else torch.tensor(weights)
        denominator = valid.sum() * case.args.n_agents
        saved = {key: batch[key].clone() for key in batch.scheme}
        policy_before = [parameter.detach().clone() for parameter in learner.agent_params]
        critic_before = [parameter.detach().clone() for parameter in learner.critic_params]
        observed_actions: List[Tensor] = []
        observed_values: List[Tensor] = []
        observed_current: List[Tensor] = []
        live_actions: List[Tensor] = []
        hidden_inputs: List[Tensor] = []

        def capture_actor(
            module: nn.Module,
            inputs: Tuple[Union[Tensor, List[Tensor]], Tensor],
            output: Tuple[Tensor, Tensor],
        ) -> None:
            """Record target hidden-state inputs without changing recurrent computations.

            Args:
                module: Observed shared actor or non-shared actor container.
                inputs: Policy features and incoming recurrent state for the whole batch.
                output: Action logits and updated hidden state, left unchanged.

            Returns:
                None: Appends a detached copy of the incoming state to hidden_inputs.
            """
            hidden_inputs.append(inputs[1].detach().clone())

        def capture_target(
            module: nn.Module,
            inputs: Tuple[Union[Tensor, List[Tensor]], Tensor],
            output: Tensor,
        ) -> None:
            """Record real target-critic joint actions and scalar values before detachment.

            Args:
                module: Observed centralized target critic.
                inputs: Critic features and joint actions with axes (batch, time, agent, N*A).
                output: Scalar Q-values, reshaped to (batch, time, agent) for comparison.

            Returns:
                None: Retains detached actions and values without replacing predictions.
            """
            observed_actions.append(inputs[1].detach().clone())
            observed_values.append(output.detach().reshape(batch_size, steps, case.args.n_agents))

        def capture_current(
            module: nn.Module,
            inputs: Tuple[Union[Tensor, List[Tensor]], Tensor],
            output: Tensor,
        ) -> None:
            """Record the two joint inputs to the live critic and its predictions.

            Args:
                module: Observed live centralized critic.
                inputs: Current-state critic features and replay or policy joint actions.
                output: Per-agent Q-values for all transition storage positions.

            Returns:
                None: Keeps detached copies for checking critic regression and actor context.
            """
            live_actions.append(inputs[1].detach().clone())
            observed_current.append(output.detach().reshape(batch_size, steps, case.args.n_agents))

        # A previous collection or training call must not supply this batch's history.
        learner.target_mac.init_hidden(batch_size)
        learner.target_mac.hidden_states.fill_(99.0)
        case.args.prioritized_buffer = weights is not None
        # ---------------- Observed target-history update ---------------- #
        handles = [
            learner.target_mac.agent.register_forward_hook(capture_actor),
            learner.target_critic.register_forward_hook(capture_target),
            learner.critic.register_forward_hook(capture_current),
        ]
        try:
            seed_everything(73)
            log_time = max(10, learner.log_stats_t + case.args.learner_log_interval)
            priorities = learner.train(batch, log_time, 0, per_weights=weights)
        finally:
            for handle in handles:
                handle.remove()
        # -------------- End Observed target-history update -------------- #
        taken, actor = live_actions
        replay = saved["actions_onehot"][:, :-1]
        torch.testing.assert_close(taken, replay.flatten(2).unsqueeze(2).expand_as(taken))
        # Each diagonal entry is the live sample for that action owner. Inspect
        # off-diagonal inputs independently of the learner's selection code.
        rows = actor.reshape(batch_size, steps, case.args.n_agents, case.args.n_agents, -1)
        for i in range(case.args.n_agents):
            own = rows[:, :, i, i]
            self.assertTrue(((own == 0) | (own == 1)).all())
            torch.testing.assert_close(own.sum(-1), torch.ones_like(own[..., 0]))
            for j in range(case.args.n_agents):
                if i == j:
                    continue
                if case.args.actor_teammate_actions == "replay":
                    expected = replay[:, :, j]
                else:
                    expected = rows[:, :, j, j]
                torch.testing.assert_close(rows[:, :, i, j], expected)
        torch.testing.assert_close(observed_actions[0], expected_joint, rtol=0, atol=0)
        torch.testing.assert_close(observed_values[0], expected_values, rtol=0, atol=0)
        self.assertEqual(len(hidden_inputs), steps + 1)
        self.assertEqual(torch.count_nonzero(hidden_inputs[0]).item(), 0)
        self.assertFalse(learner.target_mac.hidden_states.requires_grad)
        expected_loss = (
            (observed_current[0] - expected_targets).square()
            * valid
            * importance.view(batch_size, 1, 1)
        ).sum() / denominator
        expected_mean = (expected_targets * valid).sum() / denominator
        self.assertAlmostEqual(learner.logger.stats["critic_loss"], expected_loss.item(), places=5)
        self.assertAlmostEqual(learner.logger.stats["target_mean"], expected_mean.item(), places=5)
        for before, parameters, optimizer in (
            (policy_before, learner.agent_params, learner.agent_optimiser),
            (critic_before, learner.critic_params, learner.critic_optimiser),
        ):
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, parameters)))
            gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            self.assertTrue(any(torch.count_nonzero(gradient) for gradient in gradients))
            self.assertTrue(all(torch.isfinite(parameter).all() for parameter in parameters))
            self.assertTrue(optimizer.state)
            for state in optimizer.state.values():
                for value in state.values():
                    if isinstance(value, Tensor):
                        self.assertTrue(torch.isfinite(value).all())
        for target in (learner.target_mac.agent, learner.target_critic):
            self.assertTrue(all(parameter.grad is None for parameter in target.parameters()))
        self.assertTrue(all(math.isfinite(value) for value in learner.logger.stats.values()))
        for key in saved:
            torch.testing.assert_close(batch[key], saved[key], rtol=0, atol=0)
        if weights is None:
            self.assertIsNone(priorities)
        else:
            self.assertEqual(priorities.shape, (batch_size,))
            self.assertTrue(torch.isfinite(torch.as_tensor(priorities)).all())
        return observed_actions[0]

    def test_actor_teammate_actions_and_gradients(self) -> None:
        """Give every agent different actions in replay and in its current policy.

        Returns:
            None. Checks exact critic inputs and the gradient of each row separately,
            followed by a real learner update with the same configuration.
        """
        for name in ("maddpg", "maddpg_ns"):
            for mode in ("replay", "current_policy"):
                with self.subTest(name=name, mode=mode):
                    case = self._case(name, teammate_actions=mode)
                    actions = torch.eye(3)
                    policy = actions[[1, 2]].reshape(1, 1, 2, 3).requires_grad_()
                    replay = actions[[0, 1]].reshape(1, 1, 2, 3).requires_grad_()
                    joint = case.learner._actor_joint_actions(policy, replay)
                    rows = joint.reshape(2, 2, 3)
                    expected = [[1, 1], [0, 2]] if mode == "replay" else [[1, 2], [1, 2]]
                    torch.testing.assert_close(rows, actions[torch.tensor(expected)])
                    for agent in range(2):
                        gradient, recorded = torch.autograd.grad(
                            rows[agent].sum(),
                            (policy, replay),
                            allow_unused=True,
                            retain_graph=agent == 0,
                        )
                        own = torch.zeros_like(policy)
                        own[:, :, agent] = 1
                        torch.testing.assert_close(gradient, own)
                        self.assertIsNone(recorded)
                    self._update(case)

    def test_soft_target_actions(self) -> None:
        """Check masked soft samples at the target critic for both teammate settings.

        Returns:
            None. Checks exact seeded actions and TD losses with real optimizer steps.
            Each legal row sums to one and fully masked padding carries zero mass.
        """
        for name in ("maddpg", "maddpg_ns"):
            for teammates in ("replay", "current_policy"):
                with self.subTest(name=name, teammates=teammates):
                    case = self._case(
                        name,
                        recurrent=name == "maddpg",
                        teammate_actions=teammates,
                        target_action_mode="gumbel_soft",
                    )
                    available = case.batch["avail_actions"]
                    available[:, 1:, 0, 2] = 0
                    available[case.batch["filled"].squeeze(-1) == 0] = 0
                    joint = self._update(case)
                    samples = joint[:, :, 0].reshape_as(available[:, 1:])
                    legal = available[:, 1:].bool()
                    self.assertTrue(((samples[legal] > 0) & (samples[legal] < 1)).all())
                    self.assertTrue((samples[~legal] == 0).all())
                    torch.testing.assert_close(samples.sum(-1), legal.any(-1).float())

    def test_recurrent_targets_use_complete_episode_history(self) -> None:
        """Use initial history for both actor variants, observation formats and replay modes.

        Returns:
            None: Verifies the exact target actions, masked losses and real optimizer updates
                for unequal terminal/truncated episodes with shared and non-shared GRUs.
        """
        for name in ("maddpg", "maddpg_ns"):
            for images in (False, True):
                for weights in (None, (0.25, 1.0)):
                    with self.subTest(name=name, images=images, weights=weights):
                        self._update(self._case(name, images=images), weights)

    def test_feed_forward_targets_keep_their_values(self) -> None:
        """Processing timestep zero leaves memoryless target predictions unchanged.

        Returns:
            None: Checks both actor variants and observation formats against the fixed
                feed-forward action and critic-value oracle, including real updates.
        """
        for name in ("maddpg", "maddpg_ns"):
            for images in (False, True):
                with self.subTest(name=name, images=images):
                    self._update(self._case(name, images=images, recurrent=False))

    def test_padding_does_not_change_valid_updates(self) -> None:
        """Changing trailing storage must preserve losses, gradients and learned parameters.

        Returns:
            None: Compares identically seeded updates after changing only padded observations
                and states, leaving final bootstrap observations and valid transitions intact.
        """
        for name in ("maddpg", "maddpg_ns"):
            with self.subTest(name=name):
                baseline = self._case(name)
                changed = copy.deepcopy(baseline)
                padding = changed.batch["filled"].squeeze(-1) == 0
                changed.batch["obs"][padding] = 1000.0
                changed.batch["state"][padding] = -1000.0
                self._update(baseline)
                self._update(changed)
                for key in ("critic_loss", "pg_loss", "target_mean"):
                    self.assertAlmostEqual(
                        baseline.learner.logger.stats[key],
                        changed.learner.logger.stats[key],
                        places=5,
                    )
                for left, right in (
                    (baseline.learner.agent_params, changed.learner.agent_params),
                    (baseline.learner.critic_params, changed.learner.critic_params),
                ):
                    for original, modified in zip(left, right):
                        torch.testing.assert_close(original, modified, rtol=1e-5, atol=1e-7)
                        torch.testing.assert_close(
                            original.grad,
                            modified.grad,
                            rtol=1e-5,
                            atol=1e-7,
                        )

    def test_time_limit_reset_starts_an_independent_episode(self) -> None:
        """Use the production episode runner across two complete environment resets.

        Final pre-reset observations retain the ended episode's history for bootstrapping.
        The next batch starts with the reset observation and zero live recurrent state;
        separate replay updates also discard any target state left by a previous call.

        Returns:
            None: Checks both reset boundaries, stored observations, action histories and
                real replay updates. The runner fixture closes its owned environment.
        """
        seed_everything(19)
        with runner_case("maddpg", time_limit=True) as (case, runner):
            self._configure_networks(case)
            case.mac.load_state(case.learner.target_mac)
            states: List[Tensor] = []
            logits: List[Tensor] = []

            def capture_rollout(
                module: nn.Module,
                inputs: Tuple[Tensor, Tensor],
                output: Tuple[Tensor, Tensor],
            ) -> None:
                """Observe live history and policy outputs at each actual collection step.

                Args:
                    module: The real live actor used by the episode runner.
                    inputs: Current policy features and incoming recurrent state.
                    output: Action logits and successor hidden state, left unchanged.

                Returns:
                    None: Retains detached state/logit copies across two complete rollouts.
                """
                states.append(inputs[1].detach().clone())
                logits.append(output[0].detach().clone())

            handle = case.mac.agent.register_forward_hook(capture_rollout)
            try:
                with mock.patch.object(runner.env, "reset", wraps=runner.env.reset) as reset:
                    first, _ = runner.run()
                    second, _ = runner.run()
                self.assertEqual(reset.call_count, 2)
            finally:
                handle.remove()
            self.assertIsNot(first, second)
            self.assertEqual(len(states), 6)
            self.assertEqual(torch.count_nonzero(states[0]).item(), 0)
            self.assertGreater(torch.count_nonzero(states[2]).item(), 0)
            self.assertEqual(torch.count_nonzero(states[3]).item(), 0)
            self.assertTrue((logits[2].argmax(dim=-1) == 0).all())
            self.assertTrue((logits[3].argmax(dim=-1) == 1).all())
            self.assertTrue((first["obs"][0, 2, :, 0] == 2).all())
            self.assertTrue((second["obs"][0, 0, :, 0] == 0).all())
            for batch in (first, second):
                self.assertEqual(batch["filled"].sum().item(), 3)
                self.assertEqual(batch["terminated"].sum().item(), 0)
                case.batch = batch
                self._update(case)
        self.assertTrue(runner.env.closed)


if __name__ == "__main__":
    unittest.main()
