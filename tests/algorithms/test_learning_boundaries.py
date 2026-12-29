from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack
from typing import Any, Callable, Dict, List, Tuple
from unittest import mock

import numpy as np
import pyro
import torch
from torch import Tensor

from tests.helpers.component_helpers import (
    assert_nested_equal,
    collect_actions,
    learner_units,
    load_modules,
    make_case,
    optimizer_snapshot,
    policy_parameters,
    seed_everything,
    train_case,
)
from tests.helpers.warning_checks import expect_warning


def fixed_scores(forward: Callable[..., Tensor], scores: List[float]) -> Callable[..., Tensor]:
    """Force known utilities without cutting the real model's backward path.

    Args:
        forward: Original controller forward method.
        scores: One value per action, broadcast over all agents and steps.

    Returns:
        Callable: Controller output with a zero derivative and the prescribed scores.
    """

    def predict(*args: Any, **kwargs: Any) -> Tensor:
        """Replace only the utility values of a real controller evaluation.

        Args:
            *args: Positional episode data and time selection.
            **kwargs: Controller-specific rollout or full-sequence options.

        Returns:
            Tensor: Fixed utilities on the model device with the original graph.
        """
        output = forward(*args, **kwargs)
        return output * 0 + output.new_tensor(scores)

    return predict


class TestLearningBoundaries(unittest.TestCase):
    """Check policy support, scalar targets and optimizer ownership on small CPU batches."""

    def setUp(self) -> None:
        """Reset the Torch, NumPy and Pyro streams before each experiment."""
        seed_everything()

    def test_cuda_conversion_keeps_optimizers_attached_to_live_weights(self) -> None:
        """Simulate parameter replacement on CPU and verify real optimizer updates."""
        def replace_parameters(module: torch.nn.Module, device: Any = None) -> torch.nn.Module:
            """Replicate CUDA parameter replacement without a physical GPU.

            Args:
                module: Policy, mixer or critic undergoing conversion.
                device: Optional CUDA index, which must follow the caller's selection.

            Returns:
                The same module with independent parameters on CPU.
            """
            self.assertIsNone(device)
            for child in module.modules():
                for name, parameter in list(child.named_parameters(recurse=False)):
                    setattr(child, name, torch.nn.Parameter(parameter.detach().clone()))
            return module

        for name in ("qmix_ns", "mappo", "commformer"):
            with self.subTest(algorithm=name):
                case = make_case(name)
                collect_actions(case)
                train_case(case)
                with mock.patch.object(torch.nn.Module, "cuda", replace_parameters):
                    case.learner.cuda()
                live = policy_parameters(case)
                before = [param.detach().clone() for param in live]
                train_case(case, t_env=20)
                self.assertTrue(all(torch.isfinite(param).all() for param in live))
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(live, before)))

    def test_auxiliary_tensors_are_allocated_on_the_batch_device(self) -> None:
        """Track the actual target action and trajectory allocations in a CPU update.

        Returns:
            None. An explicit device is required even on CPU, where staging a
            tensor on the host first would otherwise be invisible in the result.
        """
        for name in ("qplex", "cds", "emc", "maven"):
            with self.subTest(algorithm=name):
                case = make_case(name)
                collect_actions(case)
                if name == "maven":
                    shape = (case.batch.batch_size, case.args.trajectory_encoder_hidden_dim)
                else:
                    shape = case.batch["actions_onehot"][:, 1:].shape
                with mock.patch.object(torch, "zeros", wraps=torch.zeros) as zeros:
                    train_case(case)
                zeros.assert_any_call(shape, device=case.batch["actions"].device)

    def test_happo_hidden_states_follow_actor_and_critic_weights(self) -> None:
        """Exercise recurrent initialization with a non-default parameter dtype.

        Returns:
            None. The actor and critic allocate independent zero states with
            the expected batch dimensions, device and precision.
        """
        unit = make_case("happo").learner.learners[0]
        actor = unit.mac.agent.double()
        critic = unit.critic.double()
        critic.init_hidden(3)
        width = actor.args.hidden_dim
        torch.testing.assert_close(actor.init_hidden(), actor.fc1[0].weight.new_zeros((1, width)))
        expected = critic.fc1[0].weight.new_zeros((3, 1, width))
        torch.testing.assert_close(critic.hidden_states, expected)

    def test_delayed_outputs_do_not_build_backward_graphs(self) -> None:
        """Observe actual target calls and ensure the online model still updates.

        Returns:
            None. MAPPO uses n-step targets here to exercise the delayed critic.
        """
        for name in ("qmix", "mappo", "maddpg", "maven", "qplex"):
            with self.subTest(algorithm=name):
                options = {"advantage_estimator": "nstep"} if name == "mappo" else {}
                case = make_case(name, **options)
                collect_actions(case)
                learner = case.learner
                if name == "mappo":
                    modules = [learner.old_mac.agent, learner.target_critic]
                elif name == "maddpg":
                    modules = [learner.target_mac.agent, learner.target_critic]
                else:
                    modules = [learner.target_mac.agent, learner.target_mixer]
                observations = []
                for module in modules:
                    handle = module.register_forward_pre_hook(
                        lambda *_: observations.append(torch.is_grad_enabled())
                    )
                    self.addCleanup(handle.remove)
                before = [param.detach().clone() for param in policy_parameters(case)]
                train_case(case)
                self.assertTrue(observations)
                self.assertFalse(any(observations))
                self.assertTrue(
                    any(not torch.equal(p, q) for p, q in zip(policy_parameters(case), before))
                )

    def test_half_action_scores_and_entropy(self) -> None:
        """Check extreme legal scores, empty padding and both normalization modes.

        Returns:
            None. Checks exact legal support, finite entropy and its gradient,
            plus the input dtype and ownership on both precision paths.
        """
        (selectors,) = load_modules("components.action_selection.selectors")
        # A finite half-precision floor alone ties the only legal score in row 0.
        logits = torch.tensor(
            [[0, -65504, 5], [2, 1, 3], [0, 0, 0]], dtype=torch.float16, requires_grad=True
        )
        available = torch.tensor([[0, 1, 0], [1, 1, 0], [0, 0, 0]])
        original = logits.detach().clone()
        scores = selectors.masked_action_scores(logits, available)
        self.assertEqual(scores.dtype, logits.dtype)
        self.assertEqual(scores[0].argmax().item(), 1)
        self.assertTrue(scores[2].eq(0).all())
        categorical = selectors.masked_policy_logits(logits, available)
        self.assertTrue(torch.isfinite(categorical).all())
        self.assertEqual(categorical[0].argmax().item(), 1)

        for early in (True, False):
            policy = selectors.legal_policy(logits, available, early)
            self.assertEqual(policy.dtype, torch.float32)
            self.assertTrue(policy[available == 0].eq(0).all())
            torch.testing.assert_close(policy.sum(-1), torch.tensor([1.0, 1.0, 0.0]))
            entropy = -(policy * (policy + 1e-10).log()).sum(-1)
            self.assertTrue(torch.isfinite(entropy).all())
            gradient = torch.autograd.grad(entropy.sum(), logits)[0]
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue(gradient[available == 0].eq(0).all())
            self.assertGreater(gradient[1].abs().sum().item(), 0)
        torch.testing.assert_close(logits, original, rtol=0, atol=0)

    def test_extreme_policy_offsets_keep_legal_support(self) -> None:
        """Check categorical and Gumbel selection when legal scores fall below the mask.

        Returns:
            None. Shifting every legal score preserves log probabilities, entropy,
            gradients and seeded noise. Empty replay rows keep finite scores.
        """
        selectors, controller = load_modules(
            "components.action_selection.selectors",
            "controllers.maddpg_controller",
        )
        available = torch.tensor([[0, 1, 1], [0, 1, 0], [0, 0, 0]])
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                floor = torch.finfo(dtype).min
                logits = torch.tensor(
                    [[0.0, -2e10, -2e10], [0.0, floor, 1.0], [0.0, 0.0, 0.0]],
                    dtype=dtype,
                    requires_grad=True,
                )
                masked = selectors.masked_policy_logits(logits, available)
                self.assertTrue(torch.isfinite(masked).all())
                dist = torch.distributions.Categorical(logits=masked)
                expected = logits.new_tensor([[0.0, 0.5, 0.5], [0.0, 1.0, 0.0]])
                torch.testing.assert_close(dist.probs[:2], expected)
                log_prob = dist.log_prob(torch.tensor([1, 1, 0]))
                torch.testing.assert_close(log_prob[:2], expected[:, 1].log())
                torch.testing.assert_close(dist.entropy()[:2], -expected[:, 1].log())
                log_prob[0].backward()
                gradient = torch.zeros_like(logits)
                gradient[0, 1:] = logits.new_tensor([0.5, -0.5])
                torch.testing.assert_close(logits.grad, gradient)

                baseline = selectors.masked_policy_logits(torch.zeros_like(logits), available)
                for hard in (True, False):
                    torch.manual_seed(12)
                    reference = controller.gumbel_softmax(baseline, hard=hard)
                    torch.manual_seed(12)
                    actual = controller.gumbel_softmax(masked, hard=hard)
                    torch.testing.assert_close(actual[:2], reference[:2])
                    self.assertTrue(actual[:2][available[:2] == 0].eq(0).all())

    def test_maddpg_logit_penalty_uses_raw_legal_scores(self) -> None:
        """Separate the actor regularizer from the shift used for action probabilities.

        Returns:
            None. A zero critic isolates the L2 term in the real actor loss.
            Illegal scores and padding contribute neither loss nor gradient.
        """
        for name in ("maddpg", "maddpg_ns"):
            with self.subTest(algorithm=name):
                case = make_case(name, lr=0.0, actor_logit_l2_coef=1.0)
                agents = (case.mac.agent,) if name == "maddpg" else case.mac.agent.agents
                with torch.no_grad():
                    for parameter in case.learner.critic.parameters():
                        parameter.zero_()
                    for agent in agents:
                        agent.fc2.weight.zero_()
                        agent.fc2.bias.copy_(torch.tensor([7.0, 2.0, 3.0]))
                case.batch["avail_actions"].fill_(1)
                case.batch["avail_actions"][..., 0] = 0
                case.batch["filled"][0, 2:] = 0
                case.batch["terminated"][0, 0] = 1
                train_case(case)
                self.assertAlmostEqual(case.learner.logger.stats["pg_loss"], 13 / 3, places=5)
                for agent in agents:
                    gradient = agent.fc2.bias.grad
                    self.assertEqual(gradient[0].item(), 0.0)
                    self.assertTrue((gradient[1:] > 0).all())

    def test_disabled_maddpg_penalty_does_not_square_logits(self) -> None:
        """Check that the unregularized loss is invariant to a large common offset.

        Returns:
            None. Both MADDPG presets keep finite actor gradients and perform the
            same critic-driven update even when the unused square would overflow.
        """
        for name in ("maddpg", "maddpg_ns"):
            losses = []
            norms = []
            for offset in (0.0, torch.finfo(torch.float32).min):
                with self.subTest(algorithm=name, offset=offset):
                    seed_everything()
                    case = make_case(name, actor_logit_l2_coef=0.0)
                    actors = (case.mac.agent,) if name == "maddpg" else case.mac.agent.agents
                    with torch.no_grad():
                        for actor in actors:
                            actor.fc2.weight.zero_()
                            actor.fc2.bias.fill_(offset)
                    case.batch["avail_actions"].fill_(1)
                    case.batch["avail_actions"][..., 0] = 0
                    train_case(case)
                    stats = case.learner.logger.stats
                    losses.append(stats["pg_loss"])
                    norms.append(stats["agent_grad_norm"])
                    self.assertTrue(all(torch.isfinite(p).all() for p in case.mac.parameters()))
                    self.assertTrue(any(actor.fc2.weight.ne(0).any() for actor in actors))
            self.assertEqual(losses[0], losses[1])
            self.assertGreater(norms[0], 0.0)
            self.assertEqual(norms[0], norms[1])

    def test_half_outputs_in_real_learner_updates(self) -> None:
        """Exercise half network outputs without requiring native CPU autocast kernels.

        Returns:
            None. Each learner must execute legal actions and train through the
            converted output with finite statistics, gradients and parameters.
        """

        def half_output(
            module: torch.nn.Module, inputs: Tuple[Any, ...], output: Tensor
        ) -> Tensor:
            """Simulate an autocast projection while keeping its parameters in FP32.

            Args:
                module: Real projection, action decoder or distance network.
                inputs: Unmodified network inputs, which differ by architecture.
                output: Scores or embeddings produced in the native CPU dtype.

            Returns:
                A differentiable half tensor on the same device.
            """
            return output.half()

        for name in ("iql", "ippo", "maddpg", "mat_dec", "commformer", "maser"):
            with self.subTest(algorithm=name):
                seed_everything(11)
                case = make_case(name)
                if name == "maser":
                    modules = [case.learner.distance]
                elif name in ("mat_dec", "commformer"):
                    modules = [case.mac.agent.decoder]
                else:
                    modules = [case.mac.agent.fc2]
                    if name in ("iql", "maddpg"):
                        modules.append(case.learner.target_mac.agent.fc2)
                for module in modules:
                    self.addCleanup(module.register_forward_hook(half_output).remove)
                available = case.batch["avail_actions"]
                available[..., -1] = 0
                actions = collect_actions(case)
                self.assertTrue(available.gather(-1, actions.unsqueeze(-1)).all())
                # Only replay padding can have an empty action set. Keep the final
                # observation of the early terminal episode for target construction.
                case.batch["filled"][0, 2:] = 0
                case.batch["terminated"][0].zero_()
                case.batch["terminated"][0, 0] = 1
                available[0, 2:] = 0
                parameters = list(modules[0].parameters())
                before = [p.detach().clone() for p in parameters]
                train_case(case)
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(parameters, before)))
                self.assertTrue(all(torch.isfinite(p).all() for p in parameters))
                gradients = [p.grad for p in parameters if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                for key, value in case.learner.logger.stats.items():
                    self.assertTrue(torch.isfinite(torch.as_tensor(value)).all(), key)

    def test_actor_critic_metrics_only_use_the_last_logged_epoch(self) -> None:
        """Compare logged and unlogged updates on identical padded trajectories.

        Returns:
            None. Each critic still trains every epoch. Only the final logged
            epoch supplies diagnostics, and logging leaves both optimizers and
            the random stream unchanged.
        """
        keys = (
            "critic_loss",
            "critic_grad_norm",
            "td_error_abs",
            "q_taken_mean",
            "target_mean",
            "advantage_mean",
            "pg_loss",
            "agent_grad_norm",
            "pi_max",
        )
        for name in ("ia2c_ns", "maa2c", "eoi", "ippo_ns", "mappo"):
            with self.subTest(algorithm=name):
                epochs = 4 if name in ("ippo_ns", "mappo") else 1
                results = []
                for logging in (False, True):
                    seed_everything(11)
                    case = make_case(name, ppo_epochs=epochs)
                    collect_actions(case)
                    case.batch["filled"][0, 3:] = 0
                    case.batch["terminated"][0].zero_()
                    case.batch["terminated"][0, 1] = 1
                    learner = case.learner
                    step = case.args.learner_log_interval
                    learner.log_stats_t = 0 if logging else 1
                    update = learner.train_critic_sequential
                    diagnostics = []

                    def observe_critic(
                        *args: Any,
                        **kwargs: Any,
                    ) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
                        """Record the diagnostics produced by each real critic update.

                        Args:
                            *args: Critic modules, rollout, rewards and validity mask.
                            **kwargs: Estimator, clipping and logging arguments.

                        Returns:
                            The original policy weights and on-device diagnostics.
                        """
                        weights, metrics = update(*args, **kwargs)
                        diagnostics.append(metrics)
                        return weights, metrics

                    with mock.patch.object(learner, "train_critic_sequential", observe_critic):
                        train_case(case, t_env=step)
                    self.assertEqual(
                        [bool(metrics) for metrics in diagnostics],
                        [False] * (epochs - 1) + [logging],
                    )
                    stats = learner.logger.stats
                    self.assertEqual(tuple(stats), keys if logging else ())
                    for key, samples in diagnostics[-1].items():
                        self.assertFalse(samples[0].requires_grad)
                        self.assertEqual(stats[key], samples[0].item())
                    for value in stats.values():
                        self.assertIsInstance(value, float)
                        self.assertTrue(np.isfinite(value))
                    results.append((optimizer_snapshot(case), torch.get_rng_state()))
                assert_nested_equal(self, results[0], results[1])

    def test_ppo_logging_does_not_change_updates_or_random_draws(self) -> None:
        """Exercise identical logged and unlogged updates on the three PPO trainers.

        Returns:
            None. Checks that only logging steps retain detached diagnostics and
            that optimizer state, parameters and random streams agree exactly.
        """
        for name in ("happo", "mat_dec", "commformer"):
            with self.subTest(algorithm=name):
                results = []
                for logging in (False, True):
                    seed_everything(11)
                    case = make_case(
                        name,
                        ppo_epochs=5 if name == "commformer" else 2,
                        ppo_num_minibatches=2,
                        data_chunk_length=3,
                        use_grad_norm_clip=False,
                    )
                    collect_actions(case)
                    case.batch["filled"][0, 3:] = 0
                    case.batch["terminated"][0].zero_()
                    case.batch["terminated"][0, 1] = 1
                    units = learner_units(case)
                    if not logging:
                        for unit in units:
                            unit.log_stats_t = 10

                    # Inspect the diagnostics passed from one minibatch to the
                    # next without replacing any forward, backward or update.
                    with ExitStack() as stack:
                        calls = []
                        for unit in units:
                            methods = (
                                (unit.train_actor, unit.train_critic)
                                if name == "happo"
                                else (unit.ppo_update,)
                            )
                            for method in methods:
                                calls.append(
                                    stack.enter_context(
                                        mock.patch.object(unit, method.__name__, wraps=method)
                                    )
                                )
                        train_case(case, t_env=11)
                    for update in calls:
                        self.assertGreater(update.call_count, 1)
                        stats = update.call_args.args[1]
                        self.assertEqual(bool(stats), logging)
                        for values in stats.values():
                            for value in values:
                                self.assertIsInstance(value, Tensor)
                                self.assertFalse(value.requires_grad)
                                self.assertEqual(value.numel(), 1)
                    self.assertEqual(bool(units[0].logger.stats), logging)
                    results.append((optimizer_snapshot(case), torch.get_rng_state()))
                assert_nested_equal(self, results[0], results[1])

    def test_empty_ppo_rollouts_leave_popart_and_optimizers_untouched(self) -> None:
        """A bootstrap observation without a decision must not count as a PPO update.

        Returns:
            None. Checks value heads, normalization buffers, optimizer state
            and logging when the shared valid population is empty.
        """
        for name in ("happo", "mat_dec", "commformer"):
            with self.subTest(algorithm=name):
                case = make_case(name, value_normalization="popart")
                case.batch["filled"][:, 1:] = 0
                units = learner_units(case)
                before = optimizer_snapshot(case)
                norms = [
                    {k: v.clone() for k, v in unit.value_normalizer.state_dict().items()}
                    for unit in units
                ]
                train_case(case)
                assert_nested_equal(self, optimizer_snapshot(case), before)
                for unit, previous in zip(units, norms):
                    self.assertFalse(unit.logger.stats)
                    assert_nested_equal(self, unit.value_normalizer.state_dict(), previous)

    def test_ppo_permutations_preserve_cpu_draws_and_short_partitions(self) -> None:
        """Compare epoch partitions against the original CPU permutation and NumPy split.

        Returns:
            None. Checks the valid chunk population, unsplit MAT fast path,
            short final partitions and RNG state after successive epochs.
        """
        for name in ("happo", "mat_dec", "commformer"):
            for count in (1, 3, 10):
                with self.subTest(algorithm=name, minibatches=count):
                    case = make_case(
                        name, episode_limit=5, data_chunk_length=2, ppo_num_minibatches=count
                    )
                    case.batch["filled"][0, 3:] = 0
                    learner = learner_units(case)[0]
                    # Two decisions in the first episode occupy one chunk. The
                    # second has five decisions and a short third chunk.
                    valid = np.array([0, 3, 4, 5]) if name == "happo" else np.arange(7)
                    for _ in range(2):
                        before = torch.get_rng_state()
                        order = valid
                        if name == "happo" or count > 1:
                            order = valid[torch.randperm(len(valid)).numpy()]
                        expected = np.array_split(order, min(count, len(valid)))
                        after = torch.get_rng_state()
                        torch.set_rng_state(before)
                        parts = learner.minibatch_indices(case.batch if name == "happo" else 7)
                        self.assertEqual(len(parts), len(expected))
                        for part, reference in zip(parts, expected):
                            np.testing.assert_array_equal(part, reference)
                        self.assertTrue(torch.equal(torch.get_rng_state(), after))

    def test_happo_reuses_resets_for_policy_and_critic(self) -> None:
        """Check shared full-rollout and shuffled recurrent boundaries with uneven episodes.

        Returns:
            None. Each GRU pair receives exactly the resets from its own time-major
            masks, and all agents reuse the same valid population across epochs.
        """
        case = make_case("happo", data_chunk_length=3, ppo_epochs=2, ppo_num_minibatches=2)
        collect_actions(case)
        case.batch["filled"][0, 3:] = 0
        case.batch["terminated"][0].zero_()
        case.batch["terminated"][0, 1] = 1
        with ExitStack() as stack:
            samplers, actors, critics = [], [], []
            for unit in learner_units(case):
                for calls, owner, method in (
                    (samplers, unit, unit.minibatch_indices),
                    (actors, unit.mac, unit.mac.forward),
                    (critics, unit.critic, unit.critic.forward),
                ):
                    calls.append(
                        stack.enter_context(mock.patch.object(owner, method.__name__, wraps=method))
                    )
            train_case(case)

        layout = samplers[0].call_args.args[1]
        for sampler, actor, critic in zip(samplers, actors, critics):
            self.assertEqual(sampler.call_count, 2)
            for call in sampler.call_args_list:
                self.assertIs(call.args[1], layout)
            policy = actor.call_args_list
            self.assertIs(policy[0].kwargs["boundaries"], layout.boundaries)
            self.assertIs(policy[-1].kwargs["boundaries"], layout.boundaries)
            self.assertEqual(critic.call_count, 4)
            self.assertEqual(len(policy), critic.call_count + 2)
            for pi, value in zip(policy[1:-1], critic.call_args_list):
                masks = value.kwargs["masks"].reshape(3, -1)
                resets = (masks[1:] == 0).any(1).nonzero().flatten() + 1
                endpoints = pi.kwargs["boundaries"]
                self.assertIs(endpoints, value.kwargs["boundaries"])
                self.assertEqual(endpoints, (0, *resets.tolist(), 3))

    def test_one_step_happo_and_nonshared_critic_inputs(self) -> None:
        """Exercise actual backward passes with optional features and trimmed sequences."""
        for name, options in (
            ("happo", dict(batch_size=1, obs_individual_obs=True, obs_agent_id=True)),
            ("happo", dict(batch_size=2, obs_agent_id=True)),
            ("mappo_ns", dict(obs_individual_obs=True)),
            ("maa2c_ns", dict(obs_individual_obs=True)),
            ("maddpg_ns", dict(obs_last_action=True)),
        ):
            with self.subTest(name=name, options=options):
                case = make_case(name, **options)
                if name == "happo":
                    case.batch = case.batch[:, :2]
                    case.batch["terminated"].zero_()
                    case.batch["terminated"][:, 0] = 1
                collect_actions(case)
                parameters = policy_parameters(case)
                before = [p.detach().clone() for p in parameters]
                train_case(case)
                self.assertTrue(all(torch.isfinite(p).all() for p in parameters))
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(parameters, before)))

    def test_late_masking_keeps_only_executable_actions(self) -> None:
        """The only legal action must have probability one during training and evaluation."""
        for name in ("ippo", "mappo", "ia2c", "coma", "eoi", "happo", "ippo_ns"):
            with self.subTest(name=name):
                case = make_case(name, mask_before_softmax=False)
                case.batch["avail_actions"].zero_()
                case.batch["avail_actions"][..., 1] = 1
                for test_mode in (True, False):
                    self.assertTrue((collect_actions(case, test_mode) == 1).all())
                    if name == "happo":
                        self.assertLess(float(case.batch["log_probs"].abs().max()), 1e-6)
                if name != "happo":
                    case.mac.init_hidden(case.batch.batch_size)
                    policy = case.mac.forward(case.batch, t=0)
                    torch.testing.assert_close(policy, case.batch["avail_actions"][:, 0].float())

    def test_one_legal_action_has_zero_intrinsic_policy_gradient(self) -> None:
        """A deterministic legal distribution has zero entropy and score gradient."""
        case = make_case("ices")
        case.batch["avail_actions"].zero_()
        case.batch["avail_actions"][..., 0] = 1
        collect_actions(case)
        before = [p.detach().clone() for p in case.mac.int_agent.parameters()]
        train_case(case)
        self.assertEqual(float(case.learner.logger.stats["int_grad_norm"]), 0.0)
        self.assertEqual(float(case.learner.logger.stats["int_loss"]), 0.0)
        for original, parameter in zip(before, case.mac.int_agent.parameters()):
            torch.testing.assert_close(original, parameter, rtol=0, atol=0)

    def test_terminal_state_overflow_cannot_change_updates_or_priorities(self) -> None:
        """Repeat a real learner update changing only the terminal mixer input.

        Returns:
            None. A finite state large enough to overflow hypernetwork products
            leaves both the model parameters and replay priorities unchanged.
        """
        for name in ("qmix", "maven", "maser", "emc", "cds"):
            with self.subTest(name=name):
                settings = {"prioritized_buffer": True}
                if name == "qmix":
                    settings["standardise_returns"] = True
                seed_everything(11)
                reference = make_case(name, **settings)
                expected = train_case(reference)
                self.assertTrue(np.isfinite(expected).all())

                seed_everything(11)
                case = make_case(name, **settings)
                case.batch["state"][:, -1].fill_(1e24)
                actual = train_case(case)
                np.testing.assert_array_equal(actual, expected)
                for param, baseline in zip(policy_parameters(case), policy_parameters(reference)):
                    torch.testing.assert_close(param, baseline, atol=0, rtol=0)

    def test_emc_unmixed_bootstrap_uses_online_argmax(self) -> None:
        """The target maximizer differs from the online maximizer by 99 reward units."""
        case = make_case(
            "emc",
            mixer=None,
            double_q=True,
            standardise_rewards=False,
            gamma=1.0,
            curiosity_scale=0.0,
            emdqn_loss_weight=0.0,
        )
        case.batch["avail_actions"].fill_(1)
        case.batch["actions"].zero_()
        case.batch["reward"].zero_()
        case.batch["terminated"].zero_()
        case.mac.forward = fixed_scores(case.mac.forward, [0.0, -1.0, -2.0])
        target = case.learner.target_mac
        target.forward = fixed_scores(target.forward, [1.0, 100.0, 0.0])
        train_case(case)
        self.assertEqual(case.learner.logger.stats["loss"], 1.0)

    def test_tied_maddpg_targets_are_one_hot(self) -> None:
        """Choose the first legal maximum once even when every legal score ties."""
        case = make_case("maddpg")
        target = case.learner.target_mac
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.zero_()
        case.batch["avail_actions"].fill_(1)
        case.batch["avail_actions"][..., 0] = 0
        target.init_hidden(case.batch.batch_size)
        actions = target.target_actions(case.batch, 0)
        expected = torch.zeros_like(actions)
        expected[..., 1] = 1
        torch.testing.assert_close(actions, expected)

    def test_scalar_diagnostics_count_each_valid_target_once(self) -> None:
        """With zero discount and unit rewards both independent and joint critics report one."""
        for name in ("iql", "coma"):
            case = make_case(name, standardise_rewards=False, standardise_returns=False, gamma=0.0)
            case.batch["reward"].fill_(1)
            case.batch["filled"][0, 3:] = 0
            train_case(case)
            self.assertAlmostEqual(case.learner.logger.stats["target_mean"], 1.0)

    def test_cds_divergence_ignores_illegal_preferences(self) -> None:
        """A shared deterministic policy has zero diversity regardless of forbidden scores."""
        case = make_case("cds")
        values = torch.tensor([[[[0.0, 999.0, 0.0], [0.0, 0.0, 999.0]]]])
        legal = torch.zeros_like(values)
        legal[..., 0] = 1
        for coefficient in (0.0, 0.5, 1.0):
            reward = case.learner._cds_policy_divergence(values, coefficient, legal)
            self.assertTrue(torch.equal(reward, torch.zeros_like(reward)))

    def test_commformer_edge_epochs_restart_on_each_rollout_and_reload(self) -> None:
        """Trace actual optimizer calls across rollout and checkpoint boundaries.

        Returns:
            None. With two minibatches, only positions nine and ten train the
            graph. The sixth epoch must not shift the next rollout's schedule.
            Full attention uses every minibatch for ordinary model updates.
        """
        for decentralized in (True, False):
            with self.subTest(decentralized=decentralized):
                options = dict(
                    use_decentralized_actor=decentralized,
                    ppo_epochs=6,
                    ppo_num_minibatches=2,
                )
                case = make_case("commformer", **options)
                for rollout in range(3):
                    if rollout == 2:
                        with tempfile.TemporaryDirectory() as path:
                            case.learner.save_models(path)
                            case = make_case("commformer", **options)
                            case.learner.load_models(path)
                    collect_actions(case)
                    learner = case.learner
                    initial = learner.critic.edges.detach().clone()
                    calls = mock.Mock()
                    model = mock.Mock(wraps=learner.optimizer.step)
                    edges = mock.Mock(wraps=learner.edge_optimizer.step)
                    calls.attach_mock(model, "model")
                    calls.attach_mock(edges, "edges")
                    with mock.patch.object(learner.optimizer, "step", model), mock.patch.object(
                        learner.edge_optimizer, "step", edges
                    ):
                        train_case(case, 10 * (rollout + 1))
                    expected = ["model"] * 12
                    if decentralized:
                        expected[8:10] = ["edges", "edges"]
                    self.assertEqual([call[0] for call in calls.mock_calls], expected)
                    self.assertTrue(torch.isfinite(learner.critic.edges).all())
                    self.assertEqual(not torch.equal(initial, learner.critic.edges), decentralized)

    def test_commformer_short_rollouts_do_not_accumulate_epochs(self) -> None:
        """Warn about a short epoch budget and ensure it never triggers a graph step.

        Returns:
            None. Two three-epoch rollouts each stay below the fifth epoch.
        """
        with expect_warning(UserWarning, "5 ppo_epochs"):
            case = make_case("commformer", ppo_epochs=3)
        initial = case.learner.critic.edges.detach().clone()
        for step in (10, 20):
            collect_actions(case)
            train_case(case, step)
        self.assertFalse(case.learner.edge_optimizer.state)
        torch.testing.assert_close(initial, case.learner.critic.edges)
        self.assertTrue(case.learner.optimizer.state)

    def test_maser_distance_ignores_a_zero_unavailable_coordinate(self) -> None:
        """Compare learned distance parameters with and without a shared unavailable zero."""
        results = []
        for available in (False, True):
            seed_everything()
            case = make_case("maser", mixer="vdn", maser_subgoal_individual_q_weight=1.0)
            case.batch["avail_actions"].fill_(1)
            case.batch["avail_actions"][..., 2] = int(available)
            case.batch["actions"].zero_()
            case.learner.expl = 0
            forward = case.mac.forward

            def scores(batch: Any, t: int) -> Tensor:
                """Produce orthogonal goal and successor utilities.

                Args:
                    batch: Real MASER replay sample.
                    t: Current observation index.

                Returns:
                    Tensor: Agent scores sharing a zero-valued third coordinate.
                """
                output = forward(batch, t)
                values = [2.0, 0.0, 0.0] if t == 0 else [0.0, 1.0, 0.0]
                return output * 0 + output.new_tensor(values)

            case.mac.forward = scores
            case.learner.target_mac.forward = scores
            before = [p.detach().clone() for p in case.learner.distance.parameters()]
            train_case(case)
            after = [p.detach().clone() for p in case.learner.distance.parameters()]
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, after)))
            results.append(after)
        for left, right in zip(*results):
            torch.testing.assert_close(left, right, rtol=0, atol=0)


class TestWorldModelUpdates(unittest.TestCase):
    """Exercise ICES' actual baseline optimizers and global and local Pyro updates."""

    def fit(self, padding: float, terminal: bool) -> Tuple[Tensor, dict]:
        """Run mixed-length rollouts with a horizon exceeding the longest trajectory.

        Args:
            padding: Value stored after the short episode's bootstrap observation.
            terminal: Whether that short episode ends at a true terminal.

        Returns:
            Tuple: Final parameters and logged scalar metrics from both predictors.
        """
        seed_everything()
        case = make_case(
            "ices",
            world_prediction_horizon=5,
            hidden_dim=64,
            world_latent_dim=16,
            world_action_embed_dim=4,
            learner_log_interval=1,
        )
        batch = case.batch
        batch["state"].uniform_(0, 80)
        batch["filled"][0, 3:] = 0
        batch["state"][0, 3:] = padding
        batch["terminated"][0].zero_()
        batch["terminated"][0, 1] = int(terminal)
        explorer = case.explorer
        model = explorer.world_model
        before = [p.detach().clone() for p in model.parameters()]
        with pyro.get_param_store().scope(explorer._param_store_state):
            for step in (10, 10, 11, 11):
                explorer._train_world(batch, step)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.parameters())))
        params = torch.cat([p.detach().flatten() for p in model.parameters()])
        self.assertTrue(torch.isfinite(params).all())
        stats = explorer.logger.stats
        for suffix in ("global", "local"):
            self.assertGreater(stats["world_grad_norm_" + suffix], 0)
            self.assertGreater(stats["world_bl_grad_norm_" + suffix], 0)
        self.assertTrue(np.isfinite(list(stats.values())).all())
        return params, stats

    def test_vector_priors_hide_only_the_focal_action(self) -> None:
        """Inspect the joint actions that reach both real ICES priors.

        Returns:
            None. Every local row hides exactly one agent. Global inputs and
            the original batch keep all actions, including action zero.
        """
        seed_everything()
        case = make_case("ices")
        model = case.explorer.world_model
        actions = case.batch["actions"]
        actions[..., 0, 0] = 0
        actions[..., 1, 0] = 2
        before = actions.clone()
        global_prior = mock.patch.object(model, "model_global", wraps=model.model_global)
        local_prior = mock.patch.object(model, "model_local", wraps=model.model_local)
        with global_prior as full, local_prior as local:
            case.explorer.get_intrinsic_rewards(case.batch)
        joint = before[:, :-1].reshape(-1, 2)
        expected = torch.tensor([[-1, 2], [0, -1]]).repeat(len(joint), 1)
        torch.testing.assert_close(full.call_args.args[1], joint)
        torch.testing.assert_close(local.call_args.args[1], expected)
        torch.testing.assert_close(actions, before)

    def test_world_models_are_invariant_to_padding(self) -> None:
        """Changing only unused successors cannot affect gradients, losses or weights."""
        for terminal in (False, True):
            left, stats = self.fit(0, terminal)
            right, changed = self.fit(100, terminal)
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            self.assertEqual(stats, changed)
