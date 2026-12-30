"""Mathematical contracts for all value mixers and their weighting networks."""

import math
import unittest

import torch
import torch.nn.functional as F

from tests.helpers.component_helpers import (
    ROOT,
    load_modules,
    make_case,
    seed_everything,
    small_args,
)


MIXER_MODULES = (
    "vdn_mixer",
    "qmix_mixer",
    "maven_mixer",
    "qplex_mixer",
    "qplex_qatten_mixer",
    "qtran_mixer",
)
vdn, qmix, maven, qplex, qatten, qtran = load_modules(
    *("modules.mixers." + name for name in MIXER_MODULES)
)


class TestMixers(unittest.TestCase):
    def setUp(self):
        seed_everything()
        self.qs = torch.randn(2, 4, 2, requires_grad=True)
        self.states = torch.randn(2, 4, 6)
        self.actions = F.one_hot(torch.randint(3, (2, 4, 2)), 3).float()

    def test_every_mixer_module_is_covered(self):
        paths = {p.stem for p in (ROOT / "pymarlzooplus/modules/mixers").glob("*_mixer.py")}
        self.assertEqual(paths, set(MIXER_MODULES))

    def test_vdn_is_exactly_additive_with_unit_gradients(self):
        mixed = vdn.vdnMixer()(self.qs, self.states)
        torch.testing.assert_close(mixed, self.qs.sum(-1, keepdim=True), rtol=0, atol=0)
        mixed.sum().backward()
        torch.testing.assert_close(self.qs.grad, torch.ones_like(self.qs))

    def test_qmix_and_maven_are_monotonic_and_trainable(self):
        for name in ("qmix", "maven"):
            for depth in (1, 2):
                with self.subTest(mixer=name, hypernet_layers=depth):
                    args = small_args(name, hypernet_layers=depth)
                    mixer = qmix.qmixMixer(args) if name == "qmix" else maven.mavenMixer(args)
                    inputs = self.qs.detach().clone().requires_grad_()
                    extras = (
                        ()
                        if name == "qmix"
                        else (
                            F.one_hot(torch.tensor([0, 1]), args.num_latent_skills)
                            .float()
                            .unsqueeze(1)
                            .expand(-1, 4, -1),
                        )
                    )
                    result = mixer(inputs, self.states, *extras)
                    self.assertEqual(result.shape, (2, 4, 1))
                    result.sum().backward()
                    self.assertTrue(torch.all(inputs.grad >= 0))
                    self.assertGreater(inputs.grad.sum().item(), 0)
                    self.assertTrue(
                        any(
                            p.grad is not None and p.grad.abs().sum() > 0
                            for p in mixer.parameters()
                        )
                    )
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in mixer.parameters()
                            if p.grad is not None
                        )
                    )

    def test_qplex_widths_control_the_documented_layers(self) -> None:
        """Exercise the two mixer options with intentionally different widths.

        Returns:
            None. The plain hypernetworks and Qatten use their respective widths.
        """
        args = small_args("emc", hypernet_hidden_dim=11, mixing_embed_dim=7)
        plain = qplex.qplexMixer(args)
        self.assertEqual(plain.hyper_w_final[0].out_features, 11)
        self.assertEqual(plain.V[0].out_features, 11)
        attention = qatten.qplexQattenMixer(args)
        self.assertEqual(attention.attention_weight.embed_dim, 7)

    def test_qplex_constructors_reject_invalid_dimensions(self) -> None:
        """Exercise direct construction without relying on the launcher's validation.

        Returns:
            None. The selected class determines the architecture even when the
            preset names a different mixer or advantage branch.
        """
        for cls, key, value in (
            (qplex.qplexMixer, "hypernet_hidden_dim", 0),
            (qplex.qplexMixer, "advantage_attention_heads", 0),
            (qplex.qplexAdvantageWeights, "adv_hypernet_layers", 4),
            (qplex.qplexAdvantageWeights, "adv_hypernet_layers", True),
            (qplex.qplexAdvantageWeights, "advantage_attention_heads", 1.0),
            (qplex.qplexAdvantageWeights, "advantage_hypernet_hidden_dim", 0),
            (qatten.qplexQattenMixer, "mixer_attention_heads", 0),
            (qatten.qplexQattenMixer, "attention_key_mode", "max_q"),
            (qatten.qplexQattenMixer, "use_advantage_attention", "False"),
            (qatten.qplexAttentionWeights, "attention_key_mode", True),
            (qatten.qplexAttentionWeights, "mixing_embed_dim", 0),
            (qatten.qplexAttentionWeights, "hypernet_hidden_dim", -1),
            (qatten.qplexSimpleAdvantageWeights, "advantage_hypernet_hidden_dim", 0),
        ):
            with self.subTest(network=cls.__name__, key=key):
                args = small_args("qplex", adv_hypernet_layers=2)
                setattr(args, key, value)
                with self.assertRaisesRegex(AssertionError, key):
                    cls(args)

    def test_one_layer_advantages_ignore_hidden_width(self) -> None:
        """Run both linear advantage networks without a hidden width.

        Returns:
            None. Both branches produce finite weights. The simple branch also
            works without an advantage head count.
        """
        args = small_args("qplex", adv_hypernet_layers=1)
        del args.advantage_hypernet_hidden_dim
        weights = qplex.qplexAdvantageWeights(args)(self.states, self.actions)
        self.assertTrue(torch.isfinite(weights).all())
        del args.advantage_attention_heads
        weights = qatten.qplexSimpleAdvantageWeights(args)(self.states, self.actions)
        self.assertTrue(torch.isfinite(weights).all())

    def test_qplex_advantage_is_zero_for_greedy_actions_and_nonpositive_otherwise(self):
        for cls in (qplex.qplexMixer, qatten.qplexQattenMixer):
            for attention in (False, True):
                with self.subTest(mixer=cls.__name__, advantage_attention=attention):
                    args = small_args(
                        "emc",
                        use_advantage_attention=attention,
                        subtract_one_from_advantage_weights=False,
                    )
                    mixer = cls(args)
                    zero = mixer(self.qs, self.states, self.actions, max_q_i=self.qs, is_v=False)
                    adv = mixer(self.qs, self.states, self.actions, max_q_i=self.qs + 1, is_v=False)
                    value = mixer(self.qs, self.states, is_v=True)
                    if cls is qatten.qplexQattenMixer:
                        zero, adv, value = zero[0], adv[0], value[0]
                    torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=0)
                    self.assertTrue(torch.all(adv <= 0))
                    self.assertEqual(value.shape, (2, 4, 1))
                    (value + adv).square().sum().backward()
                    self.assertTrue(
                        any(
                            p.grad is not None and p.grad.abs().sum() > 0
                            for p in mixer.parameters()
                        )
                    )

    def test_advantage_weight_networks_are_positive_at_supported_depths(self):
        for cls, depths in (
            (qplex.qplexAdvantageWeights, (1, 2, 3)),
            (qatten.qplexSimpleAdvantageWeights, (1, 2)),
        ):
            for depth in depths:
                with self.subTest(network=cls.__name__, depth=depth):
                    weights = cls(small_args("qplex", adv_hypernet_layers=depth))(
                        self.states, self.actions
                    )
                    self.assertEqual(weights.shape, (8, 2))
                    self.assertTrue(torch.isfinite(weights).all())
                    self.assertTrue(torch.all(weights >= 0))

    def test_qatten_key_modes_and_joint_greedy_order(self) -> None:
        """Score two joint actions at one state with controlled attention weights.

        Returns:
            None. State keys preserve the greedy choice. The released nonlinear
            variant can increase the joint score when agent one takes a worse action.
        """
        selected = torch.tensor([[[2.0, 3.0], [0.0, 3.0]]])
        maxima = selected[:, :1].repeat(1, 2, 1)
        states = torch.zeros(1, 2, 6)
        actions = F.one_hot(torch.tensor([[[1, 1], [2, 1]]]), 3).float()
        for mode in ("state", "selected_q"):
            with self.subTest(mode=mode):
                args = small_args(
                    "cds",
                    attention_key_mode=mode,
                    use_mixer_state_weights=False,
                    mixing_embed_dim=1,
                    mixer_attention_heads=1,
                    adv_hypernet_layers=1,
                    advantage_attention_heads=1,
                    hypernet_hidden_dim=1,
                )
                mixer = qatten.qplexQattenMixer(args)
                with torch.no_grad():
                    for parameter in mixer.parameters():
                        parameter.zero_()
                    # A unit query gives zero logits for the zero state. Appending
                    # the selected utility makes that utility the entire logit.
                    attention = mixer.attention_weight
                    attention.selector_extractors[0][0].bias.fill_(1)
                    attention.selector_extractors[0][2].weight.fill_(1)
                    attention.key_extractors[0].weight.fill_(1)
                    # One advantage head gives lambda = 2 * sigmoid(0)^2 = 0.5.
                    mixer.si_weight.key_extractors[0].bias.fill_(2)

                value = mixer(selected, states, is_v=True)[0]
                advantage = mixer(selected, states, actions, max_q_i=maxima)[0]
                scores = (value + advantage).flatten()
                logits = selected if mode == "selected_q" else torch.zeros_like(selected)
                expected = (logits.softmax(-1) * (maxima + 0.5 * (selected - maxima))).sum(-1)
                torch.testing.assert_close(scores, expected.flatten())
                if mode == "state":
                    self.assertGreater(scores[0].item(), scores[1].item())
                else:
                    self.assertLess(scores[0].item(), scores[1].item())

    def test_qatten_attention_normalization_masking_and_diagnostics(self):
        args = small_args(
            "emc",
            use_mixer_state_weights=False,
            use_mixer_state_bias=False,
            mask_inactive_agents_in_attention=True,
        )
        network = qatten.qplexAttentionWeights(args)
        actions = torch.ones(2, 4, 2, dtype=torch.long)
        actions[..., 0] = 0
        weights, bias, penalty, entropies = network(self.qs, self.states, actions)
        torch.testing.assert_close(weights[:, 0], torch.zeros(8), atol=1e-7, rtol=0)
        torch.testing.assert_close(
            weights.sum(-1), torch.full((8,), float(args.mixer_attention_heads))
        )
        torch.testing.assert_close(bias, torch.zeros_like(bias))
        self.assertGreaterEqual(penalty.item(), 0)
        self.assertEqual(len(entropies), args.mixer_attention_heads)
        for entropy in entropies:
            self.assertGreaterEqual(entropy.item(), -1e-6)
            self.assertLessEqual(entropy.item(), math.log(args.n_agents) + 1e-6)

    def test_qtran_mixer_validates_dimensions_before_construction(self) -> None:
        """Exercise the standalone mixer without launcher or learner validation.

        Returns:
            None. Invalid network options fail even in optimized interpreters.
        """
        for key, value in (
            ("qtran_arch", "unsupported"),
            ("network_size", "unsupported"),
            ("hidden_dim", 0),
            ("mixing_embed_dim", False),
        ):
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(AssertionError, key):
                    qtran.qtranMixer(small_args("qtran", **{key: value}))

    def test_qtran_architectures_separate_joint_actions_from_state_values(self) -> None:
        """Check both mixer depths with a non-default controller width.

        Returns:
            None. Both critics use actions and preserve a state-only baseline.
            Only the paper architecture encodes per-agent histories.
        """
        for architecture in ("qtran_paper", "coma_critic"):
            for size in ("small", "big"):
                with self.subTest(architecture=architecture, size=size):
                    case = make_case(
                        "qtran",
                        qtran_arch=architecture,
                        network_size=size,
                        hidden_dim=11,
                    )
                    mixer = case.learner.mixer
                    self.assertEqual(
                        hasattr(mixer, "action_encoding"),
                        architecture == "qtran_paper",
                    )
                    hidden = torch.randn(2, 5, 2, case.args.hidden_dim, requires_grad=True)
                    actions = case.batch["actions_onehot"].clone().requires_grad_()
                    q, value = mixer(case.batch, hidden, actions)
                    changed_q, changed_value = mixer(case.batch, hidden, actions.roll(1, -1))
                    self.assertEqual(q.shape, (10, 1))
                    torch.testing.assert_close(value, changed_value, rtol=0, atol=0)
                    self.assertFalse(torch.equal(q, changed_q))
                    (q.square() + value.square()).sum().backward()
                    self.assertTrue(torch.isfinite(actions.grad).all())
                    self.assertGreater(actions.grad.abs().sum().item(), 0)
                    if architecture == "qtran_paper":
                        permuted, _ = mixer(case.batch, hidden.flip(2), actions.flip(2))
                        torch.testing.assert_close(q, permuted)


if __name__ == "__main__":
    unittest.main()
