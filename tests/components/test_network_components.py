"""Network contracts beyond the complete per-algorithm rollout/update tests."""

import copy
import unittest
from unittest.mock import patch

import torch

from tests.algorithm_catalog import ALGORITHMS
from tests.helpers.component_helpers import (
    REGISTRIES,
    collect_actions,
    episodic_memory,
    make_case,
    seed_everything,
    small_args,
    train_case,
)

CRITIC_CASES = {
    "ac_critic": "ia2c",
    "ac_critic_ns": "ia2c_ns",
    "cv_critic": "maa2c",
    "cv_critic_ns": "maa2c_ns",
    "coma_critic": "coma",
    "coma_critic_ns": "coma_ns",
    "maddpg_critic": "maddpg",
    "maddpg_critic_ns": "maddpg_ns",
    "happo_critic": "happo",
    "mat_critic": "mat_dec",
    "commformer_critic": "commformer",
    "magic_critic": "magic",
    "ices_critic": "ices",
}


class TestComponentInventory(unittest.TestCase):
    def test_every_registered_algorithm_component_has_a_behavioral_case(self):
        configs = [small_args(name) for name in ALGORITHMS]
        for registry, setting in (
            ("controllers", "mac"),
            ("learners", "learner"),
            ("modules.agents", "agent"),
        ):
            with self.subTest(registry=registry):
                self.assertEqual(
                    set(REGISTRIES[registry]), {vars(args)[setting] for args in configs}
                )
        self.assertEqual(set(REGISTRIES["modules.critics"]), set(CRITIC_CASES))


class TestNetworkComponents(unittest.TestCase):
    def setUp(self):
        seed_everything()

    def test_every_critic_receives_gradients_and_updates(self):
        for key, name in CRITIC_CASES.items():
            with self.subTest(critic=key):
                seed_everything()
                case = make_case(name)
                collect_actions(case)
                if name == "happo":
                    critic = case.learner.learners[0].critic
                elif name == "ices":
                    critic = case.learner.int_critic
                else:
                    critic = case.learner.critic
                self.assertIsInstance(critic, REGISTRIES["modules.critics"][key])
                parameters = list(critic.parameters())
                before = [p.detach().clone() for p in parameters]
                train_case(case)
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, parameters)))
                gradients = [p.grad for p in parameters if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_feed_forward_critics_match_full_sequence_and_single_timestep(self):
        for name in ("ia2c", "ia2c_ns", "maa2c", "maa2c_ns", "coma", "coma_ns"):
            with self.subTest(algorithm=name):
                case = make_case(name)
                critic = case.learner.critic
                full = critic(case.batch)
                width = case.args.n_actions if name.startswith("coma") else 1
                self.assertEqual(full.shape, (2, 5, 2, width))
                for t in range(case.batch.max_seq_length):
                    torch.testing.assert_close(critic(case.batch, t=t), full[:, t : t + 1])

    def test_coma_excludes_own_current_action_from_counterfactual_values(self):
        for name in ("coma", "coma_ns"):
            with self.subTest(algorithm=name):
                case = make_case(name)
                changed = copy.deepcopy(case.batch)
                changed["actions_onehot"][:, 0, 0] = torch.tensor([0.0, 0.0, 1.0])
                case.batch["actions_onehot"][:, 0, 0] = torch.tensor([1.0, 0.0, 0.0])
                before = case.learner.critic(case.batch, t=0)
                after = case.learner.critic(changed, t=0)
                torch.testing.assert_close(after[:, :, 0], before[:, :, 0], rtol=0, atol=0)
                self.assertFalse(torch.equal(after[:, :, 1], before[:, :, 1]))

    def test_non_shared_agents_have_independent_parameters_and_gradients(self):
        args = small_args("iql_ns")
        agent = REGISTRIES["modules.agents"]["rnn_ns"](3, args)
        self.assertTrue(
            {id(p) for p in agent.agents[0].parameters()}.isdisjoint(
                {id(p) for p in agent.agents[1].parameters()}
            )
        )
        inputs = torch.randn(4, 3)
        hidden = agent.init_hidden().unsqueeze(0).expand(2, -1, -1).clone()
        outputs, next_hidden = agent(inputs, hidden)
        self.assertEqual(outputs.shape, (4, 3))
        self.assertEqual(next_hidden.shape, (2, 2, 8))
        outputs.reshape(2, 2, 3)[:, 0].sum().backward()
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.agents[0].parameters())
        )
        self.assertTrue(
            all(
                p.grad is None or torch.count_nonzero(p.grad) == 0
                for p in agent.agents[1].parameters()
            )
        )

    def test_happo_grus_follow_their_own_initialization_switches(self) -> None:
        """Check both matrices and both bias vectors in each independent GRU.

        Returns:
            None. Switching one network to Xavier must leave the other
            orthogonal. Initializers act on whole matrices, once per weight.
        """
        for actor_orthogonal in (True, False):
            with self.subTest(actor_orthogonal=actor_orthogonal):
                with patch.object(
                    torch.nn.init,
                    "orthogonal_",
                    wraps=torch.nn.init.orthogonal_,
                ) as orthogonal, patch.object(
                    torch.nn.init,
                    "xavier_uniform_",
                    wraps=torch.nn.init.xavier_uniform_,
                ) as xavier:
                    case = make_case(
                        "happo",
                        use_orthogonal_init_rnn=actor_orthogonal,
                        use_orthogonal_init_rnn_critic=not actor_orthogonal,
                    )
                unit = case.learner.learners[0]
                for gru, use_orthogonal in (
                    (unit.mac.agent.rnn, actor_orthogonal),
                    (unit.critic.rnn, not actor_orthogonal),
                ):
                    for bias in (gru.bias_ih_l0, gru.bias_hh_l0):
                        self.assertEqual(bias.count_nonzero().item(), 0)
                    for weight in (gru.weight_ih_l0, gru.weight_hh_l0):
                        for initializer in (orthogonal, xavier):
                            calls = sum(
                                event.args[0] is weight for event in initializer.call_args_list
                            )
                            expected = int((initializer is orthogonal) == use_orthogonal)
                            self.assertEqual(calls, expected)

    def test_happo_value_head_uses_unit_gain_and_zero_bias(self) -> None:
        """Check the scalar value projection independently of the ReLU layers.

        Returns:
            None. Both initializers apply unit gain to the retained value
            weight. Its zero-input prediction must start at zero.
        """
        for orthogonal in (True, False):
            with self.subTest(orthogonal=orthogonal):
                args = small_args("happo", use_orthogonal_init_rnn_critic=orthogonal)
                name = "orthogonal_" if orthogonal else "xavier_uniform_"
                with patch.object(
                    torch.nn.init,
                    name,
                    wraps=getattr(torch.nn.init, name),
                ) as initialize:
                    critic = REGISTRIES["modules.critics"]["happo_critic"](
                        {"state": {"vshape": 6}},
                        args,
                    )
                head = critic.v_out
                gains = [
                    event.kwargs["gain"]
                    for event in initialize.call_args_list
                    if event.args[0] is head.weight
                ]
                self.assertEqual(gains, [1.0])
                self.assertEqual(head(torch.zeros(1, args.hidden_dim)).item(), 0.0)
                if orthogonal:
                    self.assertAlmostEqual(head.weight.norm().item(), 1.0, places=5)

    def test_happo_initializes_one_trainable_action_projection(self) -> None:
        """Check action-head initialization independently of the GRU parameter count.

        Returns:
            None. Each initializer receives the retained action weight exactly
            once at the output gain, and an actor update changes the logits.
        """
        for orthogonal in (True, False):
            with self.subTest(orthogonal=orthogonal):
                args = small_args("happo", use_orthogonal_init_rnn=orthogonal)
                name = "orthogonal_" if orthogonal else "xavier_uniform_"
                with patch.object(
                    torch.nn.init,
                    name,
                    wraps=getattr(torch.nn.init, name),
                ) as initialize:
                    agent = REGISTRIES["modules.agents"]["rnn_happo"](3, args)
                heads = [
                    event.args[0]
                    for event in initialize.call_args_list
                    if event.kwargs.get("gain") == 0.01
                ]
                self.assertEqual(len(heads), 1)
                self.assertIs(heads[0], agent.fc3.weight)
                inputs = torch.tensor([[1.0, 0.0, -1.0]])
                hidden = agent.init_hidden().unsqueeze(0)
                masks = torch.ones(1, 1)
                before, _ = agent(inputs, hidden, masks)
                optimizer = torch.optim.SGD(agent.fc3.parameters(), lr=0.1)
                (-before.log_softmax(dim=-1)[0, 0]).backward()
                self.assertTrue(torch.isfinite(agent.fc3.weight.grad).all())
                optimizer.step()
                after, _ = agent(inputs, hidden, masks)
                self.assertGreater(after[0, 0].item(), before[0, 0].item())

    def test_recurrent_and_feed_forward_agents_use_hidden_state_as_configured(self):
        for recurrent in (False, True):
            with self.subTest(recurrent=recurrent):
                args = small_args("qmix", use_rnn=recurrent)
                agent = REGISTRIES["modules.agents"]["rnn"](3, args)
                inputs = torch.randn(4, 3)
                zeros = agent.init_hidden().expand(4, -1).clone()
                first, hidden = agent(inputs, zeros)
                repeat, _ = agent(inputs, zeros)
                next_step, _ = agent(inputs, hidden)
                torch.testing.assert_close(first, repeat, rtol=0, atol=0)
                self.assertEqual(first.shape, (4, 3))
                self.assertEqual(hidden.shape, (4, 8))
                if recurrent:
                    self.assertFalse(torch.equal(first, next_step))
                else:
                    torch.testing.assert_close(first, next_step, rtol=0, atol=0)

    def test_intrinsic_critic_recurrence_and_input_gradients(self):
        for recurrent in (False, True):
            with self.subTest(recurrent=recurrent):
                args = small_args("ices", use_rnn=recurrent)
                critic = REGISTRIES["modules.critics"]["ices_critic"](7, args)
                inputs = torch.randn(2, 2, 7, requires_grad=True)
                hidden = critic.init_hidden().expand(2, 2, -1).clone()
                values, next_hidden = critic(inputs, hidden)
                self.assertEqual(values.shape, (2, 2, 1))
                self.assertEqual(next_hidden.shape, (2, 2, 8))
                values.square().sum().backward()
                self.assertTrue(torch.isfinite(inputs.grad).all())
                self.assertGreater(inputs.grad.abs().sum().item(), 0)


class TestTargetNetworks(unittest.TestCase):
    """Check every target-bearing learner copies or interpolates the intended networks."""

    HARD_UPDATES = {
        "q_learner": lambda case: case.learner._update_targets_hard(),
        "actor_critic_learner": lambda case: case.learner._update_targets_hard(),
        "coma_learner": lambda case: case.learner._update_targets_hard(),
        "ppo_learner": lambda case: case.learner._update_targets_hard(),
        "maddpg_learner": lambda case: case.learner._update_targets_hard(),
        "qtran_learner": lambda case: case.learner._update_targets(),
        "qplex_learner": lambda case: case.learner._update_targets(),
        "emc_learner": lambda case: case.learner._update_targets(episodic_memory(case)),
        "ices_learner": lambda case: case.learner._update_targets(),
        "maser_learner": lambda case: case.learner._update_targets(),
        "maven_learner": lambda case: case.learner._update_targets(),
    }

    def setUp(self):
        seed_everything()

    def pairs(self, learner):
        pairs = []
        for field in ("mac", "critic", "mixer"):
            target = vars(learner).get("target_" + field)
            if target is not None:
                live = vars(learner)[field]
                source_parameters = list(live.parameters())
                target_parameters = list(target.parameters())
                self.assertEqual(len(source_parameters), len(target_parameters))
                pairs.extend(zip(source_parameters, target_parameters))
        self.assertTrue(pairs)
        for source, target in pairs:
            self.assertNotEqual(source.data_ptr(), target.data_ptr())
        return pairs

    def test_hard_updates_cover_every_target_bearing_learner(self):
        no_targets = {"happo_learner", "mat_learner", "commformer_learner", "magic_learner"}
        self.assertEqual(set(self.HARD_UPDATES) | no_targets, set(REGISTRIES["learners"]))
        for name in ALGORITHMS:
            case = make_case(name)
            if case.args.learner not in self.HARD_UPDATES:
                continue
            with self.subTest(algorithm=name):
                pairs = self.pairs(case.learner)
                with torch.no_grad():
                    for source, target in pairs:
                        source.fill_(2)
                        target.fill_(-3)
                self.HARD_UPDATES[case.args.learner](case)
                for source, target in pairs:
                    torch.testing.assert_close(source, target, rtol=0, atol=0)
                    self.assertIsNone(target.grad)

    def test_soft_updates_interpolate_actors_critics_and_mixers(self):
        for name in (
            "qmix",
            "qmix_ns",
            "ia2c",
            "ia2c_ns",
            "coma",
            "coma_ns",
            "mappo",
            "mappo_ns",
            "maddpg",
            "maddpg_ns",
        ):
            with self.subTest(algorithm=name):
                case = make_case(name)
                pairs = self.pairs(case.learner)
                with torch.no_grad():
                    for source, target in pairs:
                        source.fill_(4)
                        target.fill_(0)
                case.learner._update_targets_soft(0.25)
                for source, target in pairs:
                    torch.testing.assert_close(source, torch.full_like(source, 4))
                    torch.testing.assert_close(target, torch.ones_like(target))

    def test_configured_clocks_copy_or_blend_the_trained_networks(self) -> None:
        """Compare every target with the result of actual Q and critic optimization.

        Returns:
            None. A jump to six collected episodes triggers only the episode
            clock. Repeated updates at that count still advance the other clock.
            Soft updates interpolate every time, including a full copy at one.
        """
        for name in ("qmix_ns", "iql", "vdn", "maa2c", "ia2c_ns", "coma_ns"):
            for unit in ("episodes", "learner_updates"):
                for interval in (2, 0.25, 1):
                    with self.subTest(algorithm=name, unit=unit, interval=interval):
                        case = make_case(
                            name,
                            target_update_unit=unit,
                            target_update_interval_or_tau=interval,
                        )
                        collect_actions(case)
                        pairs = self.pairs(case.learner)
                        for update in (1, 2):
                            before = [target.detach().clone() for _, target in pairs]
                            case.learner.train(case.batch, 50, 6)
                            if interval > 1:
                                due = update == (1 if unit == "episodes" else 2)
                                weight = float(due)
                            else:
                                weight = float(interval)
                            self.assertTrue(
                                any(not torch.equal(p, old) for (p, _), old in zip(pairs, before))
                            )
                            for (live, target), old in zip(pairs, before):
                                expected = (1 - weight) * old + weight * live.detach()
                                torch.testing.assert_close(target, expected)
                                self.assertIsNone(target.grad)

    def test_emc_curiosity_updates_hard_and_slow_targets(self):
        case = make_case("emc")
        learner = case.learner.vdn_learner
        pairs = self.pairs(learner)
        with torch.no_grad():
            for source, target in pairs:
                source.fill_(4)
                target.zero_()
            for parameter in learner.soft_target_mac.parameters():
                parameter.zero_()
        learner._update_targets()
        learner._smooth_update_predict_targets()
        for source, target in pairs:
            torch.testing.assert_close(source, target, rtol=0, atol=0)
        for parameter in learner.soft_target_mac.parameters():
            torch.testing.assert_close(
                parameter, torch.full_like(parameter, 4 * case.args.soft_update_tau)
            )


if __name__ == "__main__":
    unittest.main()
