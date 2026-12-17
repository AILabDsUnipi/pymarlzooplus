from __future__ import annotations

import copy
import tempfile
import unittest
from typing import Dict
from unittest import mock

import numpy as np
import torch

from tests.helpers.component_helpers import (
    AlgorithmCase,
    assert_nested_equal,
    collect_actions,
    make_case,
    optimizer_snapshot,
    seed_everything,
    train_case,
)

PRESETS = ("ippo", "ippo_ns", "mappo", "mappo_ns")


class TestPPOCheckpoint(unittest.TestCase):
    """Verify PPO's loaded reference policy and first resumed real optimizer updates."""

    def _case(self, name: str, seed: int, normalized: bool, epochs: int) -> AlgorithmCase:
        """Build a real PPO learner and complete behavior batch with an explicit initial seed.

        Args:
            name: Shared or non-shared IPPO/MAPPO preset.
            seed: Model initialization seed; restored learners use a different seed.
            normalized: Whether both reward and return normalization are enabled.
            epochs: Number of PPO optimization epochs per training call.

        Returns:
            AlgorithmCase: CPU policy, critics, optimizers and valid action observations.
        """
        seed_everything(seed)
        case = make_case(
            name,
            standardise_rewards=normalized,
            standardise_returns=normalized,
            ppo_epochs=epochs,
        )
        collect_actions(case)
        return case

    def _assert_reference(self, case: AlgorithmCase) -> None:
        """Require equal policy state and unit ratios without sharing trainable storage.

        Args:
            case: Learner immediately after checkpoint loading or a complete training call.
                Recurrent histories are reset before evaluating both policies on the batch.

        Returns:
            None: Checks complete agent state, separate controller/parameter ownership and
            identical probabilities for the batch's selected valid actions before optimization.
        """
        learner = case.learner
        self.assertIsNot(learner.old_mac, learner.mac)
        assert_nested_equal(
            self, learner.old_mac.agent.state_dict(), learner.mac.agent.state_dict()
        )
        for old, current in zip(learner.old_mac.parameters(), learner.mac.parameters()):
            self.assertNotEqual(old.data_ptr(), current.data_ptr())
            self.assertIsNone(old.grad)
        probabilities = []
        with torch.no_grad():
            for controller in (learner.mac, learner.old_mac):
                controller.init_hidden(case.batch.batch_size)
                outputs = torch.stack(
                    [
                        controller.forward(case.batch, t=t)
                        for t in range(case.batch.max_seq_length - 1)
                    ],
                    dim=1,
                )
                probabilities.append(outputs.gather(3, case.batch["actions"][:, :-1]).squeeze(3))
        ratios = torch.exp(
            torch.log(probabilities[0] + 1e-10) - torch.log(probabilities[1] + 1e-10)
        )
        torch.testing.assert_close(ratios, torch.ones_like(ratios), rtol=0, atol=0)

    def _update_with_fixed_reference(self, case: AlgorithmCase) -> Dict[str, float]:
        """Train the real actor and critic while checking reference ownership at every epoch.

        Args:
            case: Learner with checkpoint state and the behavior batch to train on. A wrapper
                records/checks state before each real actor optimizer step; no loss is mocked.

        Returns:
            Dict: Finite policy and critic loss statistics. Both optimizers must change their
            parameters with finite gradients. Old-policy parameters receive no gradients and
            remain fixed until the complete PPO update finishes and refreshes the reference.
        """
        learner = case.learner
        before = optimizer_snapshot(case)
        reference = [parameter.detach().clone() for parameter in learner.old_mac.parameters()]
        original_step = learner.agent_optimiser.step
        steps = 0

        def record_step() -> None:
            """Check the frozen reference and execute the original actor optimizer step.

            Returns:
                None: Advances the real optimizer after verifying unchanged reference weights.
            """
            nonlocal steps
            for expected, parameter in zip(reference, learner.old_mac.parameters()):
                torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
                self.assertIsNone(parameter.grad)
            steps += 1
            original_step()

        learner.log_stats_t = -case.args.learner_log_interval - 1
        seed_everything(73)
        with mock.patch.object(learner.agent_optimiser, "step", side_effect=record_step):
            train_case(case, t_env=11)
        self.assertEqual(steps, case.args.ppo_epochs)
        after = optimizer_snapshot(case)
        for key in before:
            self.assertTrue(
                any(
                    not torch.equal(left, right)
                    for left, right in zip(before[key]["parameters"], after[key]["parameters"])
                ),
                key,
            )
            self.assertTrue(all(torch.isfinite(value).all() for value in after[key]["parameters"]))
        for parameters in (learner.agent_params, learner.critic_params):
            gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self._assert_reference(case)
        losses = {key: float(learner.logger.stats[key]) for key in ("pg_loss", "critic_loss")}
        self.assertTrue(all(np.isfinite(value) for value in losses.values()))
        return losses

    def test_reference_policy_is_loaded_independently_of_the_actor(self) -> None:
        """Restore the saved PPO reference even when its weights differ from the actor.

        Returns:
            None: Both policies match their own checkpoint tensors exactly.
        """
        source = self._case("mappo", 19, False, 1).learner
        restored = self._case("mappo", 2027, False, 1).learner
        with torch.no_grad():
            for parameter in source.old_mac.parameters():
                parameter.add_(0.25)
        with tempfile.TemporaryDirectory() as directory:
            source.save_models(directory)
            restored.load_models(directory)
        for expected, actual in ((source.mac, restored.mac), (source.old_mac, restored.old_mac)):
            assert_nested_equal(self, actual.agent.state_dict(), expected.agent.state_dict())

    def test_load_restores_reference_in_fresh_and_used_learners(self) -> None:
        """Load into independently initialized and already trained learners for all PPO presets.

        Returns:
            None: Model/optimizer state and enabled moments survive loading. The reference
            policy is restored from its own saved state and retains separate storage.
        """
        for name in PRESETS:
            for normalized in (False, True):
                for reused in (False, True):
                    with self.subTest(name=name, normalized=normalized, reused=reused):
                        source = self._case(name, 19, normalized, 1)
                        train_case(source)
                        self._assert_reference(source)
                        expected = optimizer_snapshot(source)
                        restored = self._case(name, 2027, normalized, 1)
                        if reused:
                            train_case(restored)
                        with tempfile.TemporaryDirectory() as directory:
                            source.learner.save_models(directory)
                            restored.learner.load_models(directory)
                        assert_nested_equal(self, optimizer_snapshot(restored), expected)
                        if normalized:
                            assert_nested_equal(
                                self,
                                restored.learner.rew_ms.state_dict(),
                                source.learner.rew_ms.state_dict(),
                            )
                            assert_nested_equal(
                                self,
                                restored.learner.ret_ms.state_dict(),
                                source.learner.ret_ms.state_dict(),
                            )
                        self._assert_reference(restored)

    def test_first_resumed_update_matches_continuing_training(self) -> None:
        """Compare complete first resumed PPO calls with one and four optimization epochs.

        Returns:
            None: All four presets match policy/critic losses, actor/critic weights and
            optimizer moments with normalization enabled or disabled. Both learners receive
            the same batch and RNG stream. Neither reference nor target is reset by the test.
        """
        for name in PRESETS:
            for normalized in (False, True):
                for epochs in (1, 4):
                    with self.subTest(name=name, normalized=normalized, epochs=epochs):
                        source = self._case(name, 19, normalized, epochs)
                        train_case(source)
                        collect_actions(source)
                        restored = self._case(name, 2027, normalized, epochs)
                        restored.batch = copy.deepcopy(source.batch)
                        # ---------------- Checkpoint round trip ---------------- #
                        with tempfile.TemporaryDirectory() as directory:
                            source.learner.save_models(directory)
                            restored.learner.load_models(directory)
                        assert_nested_equal(
                            self, optimizer_snapshot(restored), optimizer_snapshot(source)
                        )
                        self.assertEqual(
                            restored.learner.critic_training_steps,
                            source.learner.critic_training_steps,
                        )
                        assert_nested_equal(
                            self,
                            restored.learner.target_critic.state_dict(),
                            source.learner.target_critic.state_dict(),
                        )
                        # -------------- End Checkpoint round trip -------------- #

                        # ---------------- Resumed optimizer update ---------------- #
                        expected = self._update_with_fixed_reference(source)
                        actual = self._update_with_fixed_reference(restored)
                        for key in expected:
                            self.assertAlmostEqual(actual[key], expected[key], places=6)
                        assert_nested_equal(
                            self, optimizer_snapshot(restored), optimizer_snapshot(source)
                        )
                        if normalized:
                            assert_nested_equal(
                                self,
                                restored.learner.rew_ms.state_dict(),
                                source.learner.rew_ms.state_dict(),
                            )
                            assert_nested_equal(
                                self,
                                restored.learner.ret_ms.state_dict(),
                                source.learner.ret_ms.state_dict(),
                            )
                        # -------------- End Resumed optimizer update -------------- #
