import importlib
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from pymarlzooplus.components.data_processing.agent_inputs import (
    agent_input_shape,
    build_agent_inputs,
)
from pymarlzooplus.utils.learning.checkpoint_utils import load_states
from pymarlzooplus.utils.learning.rl_utils import (
    gae_returns,
    nstep_returns,
    one_step_returns,
    standardize_advantages,
)
from tests.algorithms import test_training_regressions as training_regressions
from tests.helpers.component_helpers import ROOT, make_case, seed_everything


class TestSharedReturns(unittest.TestCase):
    """Check return-estimator mathematics independently of learner implementations."""

    def test_one_step_targets_select_only_valid_successors(self) -> None:
        """Check truncation, termination and padding for two independent agents.

        Returns:
            None. Only a continuing transition with positive discount carries
            a value gradient. The true terminal still supplies its reward.
        """
        nan = float("nan")
        rewards = torch.tensor([[[2.0]], [[3.0]], [[nan]]])
        mask = torch.tensor([[[1]], [[1]], [[0]]])
        terminated = torch.tensor([[[0]], [[1]], [[0]]])
        values = torch.tensor([[[6.0, 8.0]], [[nan, float("inf")]], [[nan, nan]]])
        values.requires_grad_()
        targets = one_step_returns(rewards, mask, values, 0.5, terminated=terminated)
        expected = torch.tensor([[[5.0, 6.0]], [[3.0, 3.0]], [[0.0, 0.0]]])
        torch.testing.assert_close(targets, expected)
        targets.sum().backward()
        gradient = torch.zeros_like(values)
        gradient[0] = 0.5
        torch.testing.assert_close(values.grad, gradient)

        values = torch.full_like(values, nan)
        immediate = one_step_returns(rewards, mask, values, 0.0, terminated=terminated)
        expected[0] = 2.0
        torch.testing.assert_close(immediate, expected)
        active = one_step_returns(rewards, mask, values, 1.0, terminated=terminated)
        self.assertTrue(active[0].isnan().all())

    def test_nstep_targets_preserve_optional_final_bootstrap(self) -> None:
        """Compare hand-calculated targets for both final-bootstrap conventions.

        Returns:
            None: Checks discount powers, masked rewards, and the final observation.
        """
        rewards = torch.tensor([[[1.0], [2.0], [3.0]]])
        mask = torch.ones_like(rewards)
        values = torch.tensor([[[10.0], [20.0], [30.0], [40.0]]])
        for enabled, expected in ((False, [11, 17, 3]), (True, [11, 17, 23])):
            actual = nstep_returns(
                rewards, mask, values, 1, 0.5, enabled, terminated=torch.zeros_like(mask)
            )
            torch.testing.assert_close(actual.flatten(), torch.tensor(expected).float())
        mask[:, -1] = 0
        actual = nstep_returns(
            rewards, mask, values, 2, 0.5, False, terminated=torch.zeros_like(mask)
        )
        torch.testing.assert_close(actual.flatten(), torch.tensor([2.0, 2.0, 0.0]))

    def test_gae_preserves_small_rewards_with_large_critic_values(self) -> None:
        """Check a full trace against the rewards alone, including terminal payoff.

        Returns:
            None. A large but finite current baseline cannot erase a reward through
            cancellation. At lambda one, no intermediate critic estimate is needed.
        """
        rewards = torch.tensor([[[0.01], [1.0]]])
        values = torch.full((1, 3, 1), 1e8)
        continuation = torch.tensor([[[1.0], [0.0]]])
        valid = torch.ones_like(rewards)
        for decay in (0.0, 0.95, 1.0):
            with self.subTest(decay=decay):
                result = gae_returns(rewards, values, continuation, valid, 0.9, decay)
                self.assertEqual(result[0, 1, 0].item(), 1.0)
                if decay == 1.0:
                    torch.testing.assert_close(result.flatten(), torch.tensor([0.91, 1.0]))

    def test_gae_weighted_continuation_and_gradients(self) -> None:
        """Verify mixed returns and gradients for a fractional continuation and cutoff.

        Returns:
            None. The second return is 2 + 0.5 * 4 = 4. A half-weight continuation
            from the first transition gives 1 + 0.25 * (0.5 * 2 + 0.5 * 4) = 1.75.
        """
        rewards = torch.tensor([1.0, 2.0, float("nan")], requires_grad=True)
        values = torch.tensor([1e8, 2.0, 4.0, float("nan")], requires_grad=True)
        result = gae_returns(
            rewards.view(1, 3, 1),
            values.view(1, 4, 1),
            torch.tensor([0.5, 1.0, 1.0]).view(1, 3, 1),
            torch.tensor([1, 1, 0]).view(1, 3, 1),
            0.5,
            0.5,
        )
        torch.testing.assert_close(result.flatten(), torch.tensor([1.75, 4.0, 0.0]))
        result[0, 0].backward()
        torch.testing.assert_close(rewards.grad, torch.tensor([1.0, 0.125, 0.0]))
        torch.testing.assert_close(values.grad, torch.tensor([0.0, 0.125, 0.0625, 0.0]))

    def test_zero_discount_ignores_all_bootstrap_values(self) -> None:
        """Check that unused nonfinite estimates cannot leak through a zero multiplier.

        Returns:
            None. Both estimators return the broadcast immediate reward when
            gamma is zero. A zero-step value lookup remains a separate operation.
        """
        rewards = torch.tensor([[[1.0], [2.0], [float("nan")]]])
        values = torch.full((1, 4, 2), float("nan"))
        valid = torch.tensor([[[1.0], [1.0], [0.0]]])
        expected = torch.tensor([[[1.0], [2.0], [0.0]]]).expand(-1, -1, 2)
        for result in (
            gae_returns(rewards, values, valid, valid, 0.0, 0.95),
            nstep_returns(rewards, valid, values, 1, 0.0, True, terminated=1 - valid),
        ):
            torch.testing.assert_close(result, expected)

    def test_padding_cannot_contaminate_earlier_gae_returns(self) -> None:
        """Ignore nonfinite padding while retaining valid time-limit bootstraps."""
        rewards = torch.tensor([[[1.0], [2.0], [float("nan")]]])
        values = torch.tensor([[[0.0], [0.0], [3.0], [float("nan")]]])
        valid = torch.tensor([[[1.0], [1.0], [0.0]]])
        for final, expected in ((0.0, [2.71, 2.0, 0.0]), (1.0, [5.0185, 4.7, 0.0])):
            continuation = torch.tensor([[[1.0], [final], [1.0]]])
            result = gae_returns(rewards, values, continuation, valid, 0.9, 0.95)
            torch.testing.assert_close(result.flatten(), torch.tensor(expected))
        values[:, 1] = float("nan")
        self.assertTrue(torch.isnan(gae_returns(rewards, values, valid, valid, 0.9, 0.95)[0, 0]))

    def test_gae_separates_terminal_time_limit_and_padding(self) -> None:
        """Separate true-terminal bootstrap, time-limit bootstrap, and padding resets.

        Returns:
            None: Compares each two-step return sequence against explicit values.
        """
        rewards = torch.tensor([[[4.0], [5.0]]])
        values = torch.tensor([[[1.0], [2.0], [3.0]]])
        for continuation, mask, expected in (
            ([1, 0], [1, 1], [7.96, 5]),
            ([1, 1], [1, 1], [9.904, 7.7]),
            ([1, 1], [1, 0], [5.8, 0]),
        ):
            actual = gae_returns(
                rewards,
                values,
                torch.tensor(continuation).view(1, 2, 1),
                torch.tensor(mask).view(1, 2, 1),
                0.9,
                0.8,
            )
            torch.testing.assert_close(actual.flatten(), torch.tensor(expected).float())

    def test_gae_broadcasts_agent_axes_without_changing_returns(self) -> None:
        """Expand shared rewards/masks across agents without changing return values.

        Returns:
            None: Checks equality between scalar-agent and broadcast agent layouts.
        """
        rewards = torch.randn(2, 3, 1)
        values = torch.randn(2, 4, 1)
        masks = torch.ones_like(rewards)
        expected = gae_returns(rewards, values, masks, masks, 0.9, 0.8)
        actual = gae_returns(
            rewards.unsqueeze(-1),
            values.unsqueeze(-1).expand(-1, -1, 4, -1),
            masks.unsqueeze(-1),
            masks.unsqueeze(-1),
            0.9,
            0.8,
        )
        torch.testing.assert_close(actual, expected.unsqueeze(-1).expand_as(actual))

    def test_advantage_statistics_exclude_padding_and_remain_detached(self) -> None:
        """Keep a padded outlier out of normalization and its detached statistics.

        Returns:
            None: Checks normalized valid values and their gradients, including zero
            gradient for the padded input excluded from the test loss.
        """
        advantages = torch.tensor([1.0, 3.0, 100.0], requires_grad=True)
        actual = standardize_advantages(advantages, torch.tensor([1, 1, 0]))
        torch.testing.assert_close(actual[:2], torch.tensor([-1.0, 1.0]) / 1.00001)
        actual[:2].sum().backward()
        torch.testing.assert_close(advantages.grad, torch.tensor([1.0, 1.0, 0.0]) / 1.00001)


class TestIndependentCritic(unittest.TestCase):
    """Check independent critic registration and the PyTorch checkpoint layout."""

    def setUp(self) -> None:
        """Reset random state before constructing independent critic networks.

        Returns:
            None: Makes parameter restoration comparisons reproducible.
        """
        seed_everything()

    def test_loads_critic_files_for_every_non_shared_family(self) -> None:
        """Load nested PyTorch state mappings for every independent critic family.

        Returns:
            None: Requires exact parameter restoration and correctly prefixed keys
            when an independent critic is nested inside another PyTorch module.
        """
        for name in ("ia2c_ns", "maa2c_ns", "coma_ns", "maddpg_ns"):
            with self.subTest(algorithm=name), tempfile.TemporaryDirectory() as directory:
                critic = make_case(name).learner.critic
                torch.save(critic.state_dict(), Path(directory) / "critic.th")
                restored = make_case(name).learner.critic
                load_states(directory, {"critic.th": restored})
                for actual, expected in zip(restored.parameters(), critic.parameters()):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                wrapped = torch.nn.ModuleDict({"value": restored})
                self.assertTrue(all(k.startswith("value.critics.") for k in wrapped.state_dict()))
                clone = torch.nn.ModuleDict({"value": make_case(name).learner.critic})
                clone.load_state_dict(wrapped.state_dict())
                for actual, expected in zip(clone.parameters(), wrapped.parameters()):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_module_modes_and_dtype_reach_every_agent_critic(self) -> None:
        """Propagate evaluation/training modes and dtype conversion to all agent critics.

        Returns:
            None: Verifies ModuleList registration reaches every child and parameter.
        """
        critic = make_case("coma_ns").learner.critic
        self.assertIsInstance(critic.critics, torch.nn.ModuleList)
        critic.eval().to(dtype=torch.float64)
        self.assertTrue(all(not child.training for child in critic.modules()))
        self.assertTrue(all(p.dtype == torch.float64 for p in critic.parameters()))
        critic.train()
        self.assertTrue(all(child.training for child in critic.modules()))

    def test_critic_requires_a_complete_module_mapping(self) -> None:
        """Reject lists of agent states and incomplete PyTorch state dictionaries.

        Returns:
            None: Only a complete module mapping restores all registered children.
        """
        critic = make_case("ia2c_ns").learner.critic
        states = [child.state_dict() for child in critic.critics]
        for sequence in (states, tuple(states)):
            with self.assertRaises(TypeError):
                critic.load_state_dict(sequence)
        state = critic.state_dict()
        state.pop(next(iter(state)))
        with self.assertRaises(RuntimeError):
            critic.load_state_dict(state)


class TestFeatureConstruction(unittest.TestCase):
    """Keep declared policy shapes aligned with vector/image feature construction."""

    def test_features_match_declared_widths_and_preserve_images(self) -> None:
        """Exercise previous-action and agent-ID combinations at initial/later timesteps.

        Returns:
            None: Checks exact feature values/widths, separated image tensors, the
            no-extra-features sentinel, and unchanged input observations.
        """
        case = make_case("qmix")
        batch = case.batch
        for image in (False, True):
            observations = torch.randn(2, 5, 2, 3, 4, 6) if image else batch["obs"]
            mapping = {
                "batch_size": 2,
                "device": "cpu",
                "obs": observations,
                "actions_onehot": batch["actions_onehot"],
            }
            scheme = {
                "obs": {"vshape": (3, 4, 6) if image else observations.shape[-1]},
                "actions_onehot": {"vshape": (case.args.n_actions,)},
            }
            before = observations.clone()
            for last in (False, True):
                for identity in (False, True):
                    shape = agent_input_shape(scheme, 2, last_action=last, agent_id=identity)
                    for t in (0, 1):
                        inputs = build_agent_inputs(
                            mapping, t, 2, last_action=last, agent_id=identity, is_image=image
                        )
                        expected = [] if image else [observations[:, t].reshape(4, -1)]
                        if last:
                            actions = (
                                torch.zeros_like(batch["actions_onehot"][:, 0])
                                if t == 0
                                else batch["actions_onehot"][:, t - 1]
                            )
                            expected.append(actions.reshape(4, -1))
                        if identity:
                            expected.append(torch.eye(2).repeat(2, 1))
                        if image:
                            torch.testing.assert_close(
                                inputs[0], observations[:, t].reshape(4, 3, 4, 6)
                            )
                            if expected:
                                torch.testing.assert_close(inputs[1], torch.cat(expected, dim=1))
                                self.assertEqual(inputs[1].shape[-1], shape[1])
                            else:
                                self.assertEqual(inputs[1], [])
                        else:
                            torch.testing.assert_close(inputs, torch.cat(expected, dim=1))
                            self.assertEqual(inputs.shape[-1], shape)
            torch.testing.assert_close(observations, before, rtol=0, atol=0)


class TestModularBoundaries(unittest.TestCase):
    """Check lazy dependencies, worker serialization and explorer-stage ordering."""

    def test_explorer_serialization(self) -> None:
        """Round-trip explorer hooks for worker processes.

        Returns:
            None: A serialized explorer adapter restores its class and state.
        """
        current = importlib.import_module("pymarlzooplus.utils.learning.exploration_utils")
        hook = current.MavenHooks(SimpleNamespace(marker="restored"))
        restored = pickle.loads(pickle.dumps(hook))
        self.assertIs(type(restored), current.MavenHooks)
        self.assertEqual(restored.explorer.marker, "restored")

    def test_public_component_imports_do_not_load_simulator_or_experiment_backends(self) -> None:
        """Import public components in a fresh process that rejects optional backends.

        Returns:
            None: Requires successful lightweight imports without loading the main
            experiment entry point or any deliberately rejected optional package.
        """
        code = """
import sys
import importlib.abc
class RejectOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'gymnasium', 'pettingzoo', 'sacred', 'matplotlib', 'torchvision', 'transformers'}:
            raise AssertionError('Eager optional import: ' + fullname)
sys.meta_path.insert(0, RejectOptional())
from pymarlzooplus import pymarlzooplus
from pymarlzooplus.envs import REGISTRY
from pymarlzooplus.modules.agents.rnn_agent import rnnAgent
from pymarlzooplus.modules.mixers.qmix_mixer import qmixMixer
from pymarlzooplus.learners.q_learner import qLearner
from pymarlzooplus.utils.learning.exploration_utils import make_explorer_hooks
from pymarlzooplus.utils.learning.training_utils import build_episode_scheme
assert callable(pymarlzooplus) and len(REGISTRY) == 6
assert callable(make_explorer_hooks) and callable(build_episode_scheme)
assert 'pymarlzooplus.main' not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_environment_factories_import_only_the_selected_wrapper(self) -> None:
        """Round-trip environment factories through pickle and resolve one backend only.

        Returns:
            None: Checks the selected module and untouched constructor arguments.
        """
        environments = importlib.import_module("pymarlzooplus.envs")
        for name, (module, symbol) in environments._WRAPPERS.items():
            with self.subTest(environment=name):
                factory = pickle.loads(pickle.dumps(environments.REGISTRY[name]))
                fake = SimpleNamespace(**{symbol: lambda **kwargs: kwargs})
                with mock.patch.object(environments, "import_module", return_value=fake) as load:
                    self.assertEqual(
                        factory(key="selected", seed=7), {"key": "selected", "seed": 7}
                    )
                    self.assertEqual(load.call_args.args[0], "pymarlzooplus.envs." + module)
                    self.assertEqual(load.call_count, 1)

    def test_gym_registrations_do_not_import_unrelated_families(self) -> None:
        """Route bundled Gym IDs to the expected legacy/current registration module.

        Returns:
            None: Requires only the matching registration import, or none for an
            environment delegated to Gym's own package-prefixed loader.
        """
        registration = importlib.import_module("pymarlzooplus.envs.gym_registration")
        cases = {
            "lbforaging:Foraging-test-v2": "lbf_registration_v2",
            "lbforaging:Foraging-test-v3": "lbf_registration",
            "mpe:SimpleSpread-3-v0": "mpe_registration",
            "rware:rware-small-4ag-hard-v1": "rware_v1_registration",
            "rware:rware-small-4ag-hard-v2": None,
        }
        for key, module in cases.items():
            with self.subTest(key=key), mock.patch.object(registration, "import_module") as load:
                registration.ensure_gym_registration(key)
                if module is None:
                    load.assert_not_called()
                else:
                    load.assert_called_once_with("pymarlzooplus.envs." + module)

    def test_auxiliary_networks_use_their_own_modules(self) -> None:
        """Check that the canonical network modules own the auxiliary classes.

        Returns:
            None: Learners and explorers no longer export the relocated models.
        """
        for path, names in (
            ("learners.maven_learner", ("Discrim", "RNNAggregator")),
            ("modules.explorers.ices_explorer", ("icesCvaeStatePredictor",)),
        ):
            module = importlib.import_module("pymarlzooplus." + path)
            for name in names:
                self.assertFalse(hasattr(module, name))

    def test_explorer_update_order_in_the_production_training_loop(self) -> None:
        """Observe MAVEN/EOI/ICES stages inside the actual training-loop function.

        Returns:
            None: Requires the original auxiliary-update order relative to collection,
            replay insertion/sampling, policy learning, and evaluation over two loops.
        """
        for name in ("maven", "eoi", "ices"):
            with self.subTest(explorer=name):
                fixture = training_regressions.TestTrainingTime()
                fixture.setUp()
                self.addCleanup(fixture.doCleanups)
                fixture.args.explorer = name
                fixture.args.has_explorer = True
                fixture.args.num_latent_skills = 2
                events = []
                explorer = mock.Mock()
                explorer.train.side_effect = lambda *a: events.append("aux")
                namespace = fixture.run_sequential.__globals__
                namespace["explorer_REGISTRY"] = {name: lambda *a: explorer}
                buffer = fixture.buffer_factory.return_value
                buffer.insert_episode_batch.side_effect = lambda *a: events.append("insert")
                buffer.sample.side_effect = lambda *a: (events.append("sample"), fixture.batch)[1]
                fixture.runner.run.side_effect = lambda test_mode: (
                    events.append("test" if test_mode else "collect"),
                    fixture.collect_episode(test_mode),
                )[1]
                fixture.evaluation_runner.run.side_effect = fixture.runner.run.side_effect
                fixture.learner.train.side_effect = lambda *a, **k: events.append("learn")
                fixture.run_sequential(fixture.args, fixture.logger)
                order = ["collect", "insert", "sample", "learn", "test"]
                order.insert({"maven": 1, "eoi": 3, "ices": 4}[name], "aux")
                self.assertEqual(events, order * 2)


if __name__ == "__main__":
    unittest.main()
