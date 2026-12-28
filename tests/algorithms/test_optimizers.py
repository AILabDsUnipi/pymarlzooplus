from __future__ import annotations

import copy
import math
import tempfile
import unittest
from typing import Tuple
from unittest import mock

import torch
from torch.optim import Adam, Optimizer, RMSprop

from pymarlzooplus.components.optimizers import OptimizerSettings, build_optimizer
from pymarlzooplus.utils.learning.checkpoint_utils import load_optimizer_state
from tests.algorithm_catalog import ALGORITHMS
from tests.algorithms.test_algorithm_configs import validate_algorithm_config
from tests.helpers.component_helpers import (
    AlgorithmCase,
    assert_nested_equal,
    collect_actions,
    learner_units,
    make_case,
    policy_parameters,
    seed_everything,
    small_args,
    train_case,
)


def auxiliary_optimizers(case: AlgorithmCase) -> Tuple[Optimizer, ...]:
    """Collect independently configurable models outside the main policy and value fit.

    Args:
        case: A real learner with its external or learner-owned explorer attached.

    Returns:
        Optimizers whose defaults are independent of the primary learner's family.
    """
    if case.args.name == "cds":
        explorer = case.learner.explorer
        return explorer.eval_predict_without_id.optimizer, explorer.eval_predict_with_id.optimizer
    if case.args.name == "commformer":
        return (case.learner.edge_optimizer,)
    if case.args.name == "emc":
        return (case.learner.vdn_learner.predict_optimiser,)
    if case.args.name == "eoi":
        trainer = case.explorer.trainer.eoi_trainer
        return trainer.optimizer_eoi, trainer.optimizer_ivf
    if case.args.name == "ices":
        return case.explorer.world_bl_optimizer_global, case.explorer.world_bl_optimizer_local
    if case.args.name == "maven":
        return (case.explorer.optimizer,)
    return ()


class TestOptimizers(unittest.TestCase):
    """Check optimizer selection, parameter ownership and checkpoint compatibility."""

    def test_defaults_and_alternative_update_every_algorithm(self) -> None:
        """Check each preset against its intended family, then train with the other one.

        Returns:
            None. All live policy groups are checked, including HAPPO agents, the
            EMC curiosity learner and the ICES intrinsic actor and critic.
        """
        rmsprop = {"cds", "coma", "coma_ns", "emc", "magic", "maser", "maven", "qplex", "qtran"}
        for name in ALGORITHMS:
            for alternate in (False, True):
                with self.subTest(algorithm=name, alternate=alternate):
                    seed_everything()
                    use_rmsprop = (name in rmsprop) != alternate
                    options = {}
                    if name == "eoi":
                        options["eoi_mode"] = "exploration"
                    if alternate:
                        options["optimizer"] = "rmsprop" if use_rmsprop else "adam"
                    case = make_case(name, **options)
                    aux = auxiliary_optimizers(case)
                    for optimizer in aux:
                        self.assertIsInstance(optimizer, Adam)
                        eps = 1e-5 if name == "ices" else 1e-8
                        self.assertEqual(optimizer.defaults["eps"], eps)
                    main = [
                        opt
                        for unit in learner_units(case)
                        for opt in vars(unit).values()
                        if isinstance(opt, Optimizer) and opt not in aux
                    ]
                    self.assertTrue(main)
                    eps = 1e-5 if name in rmsprop or name in {"mat_dec", "commformer"} else 1e-8
                    if name == "magic":
                        eps = 1e-6
                    alpha = 0.97 if name == "magic" else 0.99
                    for optimizer in main:
                        self.assertIsInstance(optimizer, RMSprop if use_rmsprop else Adam)
                        self.assertEqual(optimizer.defaults["eps"], eps)
                        if use_rmsprop:
                            self.assertEqual(optimizer.defaults["alpha"], alpha)
                    if alternate:
                        collect_actions(case)
                        parameters = policy_parameters(case)
                        before = [p.detach().clone() for p in parameters]
                        train_case(case)
                        changed = any(not torch.equal(p, q) for p, q in zip(parameters, before))
                        self.assertTrue(changed)
                        self.assertTrue(all(torch.isfinite(p).all() for p in parameters))

    def test_auxiliary_selection_is_independent(self) -> None:
        """Take a real RMSprop step on each auxiliary model without changing its rate.

        Returns:
            None. The selected optimizers own live, independently updated tensors.
        """
        for name in ("cds", "commformer", "emc", "eoi", "ices", "maven"):
            with self.subTest(algorithm=name):
                seed_everything()
                options = {"eoi_mode": "exploration"} if name == "eoi" else {}
                default = make_case(name, **options)
                case = make_case(name, aux_optimizer="rmsprop", **options)
                self.assertEqual(default.args.optimizer, case.args.optimizer)
                auxiliary = auxiliary_optimizers(case)
                self.assertTrue(auxiliary)
                for opt, original in zip(auxiliary, auxiliary_optimizers(default)):
                    self.assertIsInstance(opt, RMSprop)
                    for key in ("lr", "eps", "weight_decay"):
                        self.assertEqual(opt.defaults[key], original.defaults[key])
                    param = opt.param_groups[0]["params"][0]
                    before = param.detach().clone()
                    param.grad = torch.ones_like(param)
                    opt.step()
                    self.assertTrue(torch.isfinite(param).all())
                    self.assertFalse(torch.equal(before, param))

    def test_coma_rates_and_resume(self) -> None:
        """Restore different rates for the actor and critic while retaining their moments.

        Returns:
            None. Both COMA variants use the paper's defaults and can run the
            EPyMARL optimizer profile independently of the critic update sequence.
        """
        for name, old_lr in (("coma", 0.0003), ("coma_ns", 0.0005)):
            with self.subTest(algorithm=name), tempfile.TemporaryDirectory() as path:
                seed_everything()
                source = make_case(name)
                actor = source.learner.agent_optimiser
                critic = source.learner.critic_optimiser
                for opt in (actor, critic):
                    self.assertIsInstance(opt, RMSprop)
                    self.assertEqual(opt.defaults["lr"], 0.0005)
                    self.assertEqual(opt.defaults["alpha"], 0.99)
                    self.assertEqual(opt.defaults["eps"], 1e-5)
                    self.assertEqual(opt.defaults["weight_decay"], 0)
                collect_actions(source)
                train_case(source)
                source.learner.save_models(path)
                resumed = make_case(name, lr=0.0, critic_lr=0.0007)
                with self.assertLogs("pymarlzooplus", level="WARNING"):
                    resumed.learner.load_models(path)
                for saved, live, rate in (
                    (actor, resumed.learner.agent_optimiser, 0.0),
                    (critic, resumed.learner.critic_optimiser, 0.0007),
                ):
                    self.assertEqual(live.param_groups[0]["lr"], rate)
                    expected = saved.state_dict()["state"]
                    assert_nested_equal(self, live.state_dict()["state"], expected)
                previous = make_case(
                    name,
                    optimizer="adam",
                    lr=old_lr,
                    critic_lr=old_lr,
                    optim_eps=1e-8,
                )
                for opt in (previous.learner.agent_optimiser, previous.learner.critic_optimiser):
                    self.assertIsInstance(opt, Adam)
                    self.assertEqual(opt.defaults["lr"], old_lr)
                    self.assertEqual(opt.defaults["eps"], 1e-8)
                with self.assertRaisesRegex(ValueError, "saved=rmsprop, current=adam"):
                    previous.learner.load_models(path)

    def test_coma_evaluation_accepts_adam_policies(self) -> None:
        """Evaluate previously trained policies under either COMA preset's new defaults.

        Returns:
            None. Standalone inference restores the policy without importing Adam
            history into RMSprop. Training with that mismatch fails explicitly.
        """
        for name in ("coma", "coma_ns"):
            with self.subTest(algorithm=name), tempfile.TemporaryDirectory() as path:
                seed_everything()
                source = make_case(name, optimizer="adam", optim_eps=1e-8)
                collect_actions(source)
                train_case(source)
                source.learner.save_models(path)
                expected = source.mac.agent.state_dict()
                with self.assertRaisesRegex(ValueError, "saved=adam, current=rmsprop"):
                    make_case(name).learner.load_models(path)
                for flag in ("evaluate", "save_replay", "save_video"):
                    case = make_case(name, **{flag: True})
                    case.learner.load_models(path)
                    assert_nested_equal(self, case.mac.agent.state_dict(), expected)
                    self.assertFalse(case.learner.agent_optimiser.state)
                    self.assertFalse(case.learner.critic_optimiser.state)

    def test_incompatible_history_is_rejected_before_restore(self) -> None:
        """Reject cross-family loads before and after the first update in either direction.

        Returns:
            None. A failed restore leaves the receiving optimizer untouched.
        """
        for source, target in ((Adam, RMSprop), (RMSprop, Adam)):
            parameter = torch.nn.Parameter(torch.ones(2))
            saved = source([parameter])
            receiving = target([parameter])
            for trained in (False, True):
                with self.subTest(source=source.__name__, trained=trained):
                    if trained:
                        parameter.grad = torch.ones_like(parameter)
                        saved.step()
                        receiving.step()
                    original = copy.deepcopy(receiving.state_dict())
                    with self.assertRaisesRegex(ValueError, "Incompatible optimizer for policy"):
                        load_optimizer_state(receiving, saved.state_dict(), "policy")
                    assert_nested_equal(self, receiving.state_dict(), original)

    def test_optimizer_rates_before_training(self) -> None:
        """Check startup, direct learners and the independent auxiliary optimizers.

        Returns:
            None. Zero is explicit, never a fallback for a missing or underflowing
            rate. Reward shaping builds no intrinsic value network in EOI.
        """
        groups = (
            ("qmix", "lr"),
            ("mat_dec", "weight_decay"),
            ("coma", "critic_lr"),
            ("coma_ns", "critic_lr"),
            ("commformer", "edge_lr"),
            ("eoi", "eoi_lr"),
            ("eoi", "ivf_lr"),
            ("ices", "intrinsic_actor_lr"),
            ("ices", "intrinsic_critic_lr"),
            ("ices", "world_lr"),
            ("ices", "world_baseline_lr"),
        )
        for name, field in groups:
            active = {"eoi_mode": "exploration"} if field == "ivf_lr" else {}
            with self.subTest(algorithm=name, field=field):
                validate_algorithm_config(small_args(name, **active, **{field: 0}))
            for value in (True, None, 1e-50, 1e40, math.inf):
                options = {**active, field: value}
                with self.subTest(algorithm=name, field=field, value=value):
                    with self.assertRaisesRegex(AssertionError, field):
                        validate_algorithm_config(small_args(name, **options))
                    with self.assertRaisesRegex((AssertionError, ValueError), field):
                        make_case(name, **options)

        shaping = dict(eoi_mode="reward_shaping", ivf_lr=None)
        validate_algorithm_config(small_args("eoi", **shaping))
        case = make_case("eoi", **shaping)
        self.assertIsNone(case.explorer.trainer.eoi_trainer.optimizer_ivf)

    def test_direct_optimizer_rates(self) -> None:
        """Exercise both optimizer factories with raw values and real FP32 updates.

        Returns:
            None. Invalid values fail before consuming parameters. An explicit
            zero rate freezes the weights and can still accumulate moments.
        """
        invalid = (1e-50, 1e40, 10**400, -1, True, False, math.nan, math.inf, None, "0.001")
        for name in ("adam", "rmsprop"):
            parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
            for field in ("lr", "weight_decay"):
                for value in invalid:
                    with self.subTest(optimizer=name, field=field, value=value):
                        options = {"lr": 0.001, field: value}
                        params = iter([parameter])
                        with self.assertRaisesRegex(ValueError, f"^{field} "):
                            build_optimizer(name, params, OptimizerSettings(**options))
                        self.assertIs(next(params), parameter)

            settings = OptimizerSettings(lr=0.0, weight_decay=0.123456789)
            optimizer = build_optimizer(name, [parameter], settings)
            self.assertEqual(optimizer.param_groups[0]["weight_decay"], settings.weight_decay)
            parameter.grad = torch.tensor([0.0, 1.0], dtype=parameter.dtype)
            optimizer.step()
            self.assertTrue(torch.equal(parameter, torch.ones_like(parameter)))
            self.assertTrue(optimizer.state[parameter])

    def test_epsilon_validation_before_training(self) -> None:
        """Reject unsafe denominators in merged settings and direct learner construction.

        Returns:
            None. Every learner rejects zero even with gradient clipping disabled.
            ICES diagnoses its baseline and learner settings independently.
        """
        for name in ALGORITHMS:
            field = "learner_optim_eps" if name == "ices" else "optim_eps"
            options = {field: 0.0, "use_grad_norm_clip": False}
            with self.subTest(algorithm=name):
                with self.assertRaisesRegex(ValueError, f"^{field} "):
                    validate_algorithm_config(small_args(name, **options))
                with self.assertRaisesRegex(ValueError, f"^{field} "):
                    make_case(name, **options)

        invalid = (1e-50, 1e40, 10**400, -1, True, False, math.nan, math.inf, None, "1e-8")
        for field in ("optim_eps", "learner_optim_eps"):
            for value in invalid:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, f"^{field} .*FP32"):
                        validate_algorithm_config(small_args("ices", **{field: value}))
                    with self.assertRaisesRegex(ValueError, f"^{field} .*FP32"):
                        make_case("ices", **{field: value})

        for name, value in (("qmix", True), ("mat_dec", None), ("commformer", 10**400)):
            with self.subTest(algorithm=name, value=value):
                with self.assertRaisesRegex(ValueError, "^optim_eps "):
                    make_case(name, optim_eps=value)

    def test_epsilon_in_direct_optimizer_steps(self) -> None:
        """Exercise the shared factories with a zero-gradient coordinate on the first step.

        Returns:
            None. Validation precedes parameter consumption. Valid settings retain
            their precision and update only the coordinate with a nonzero gradient.
        """
        for name in ("adam", "rmsprop"):
            parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
            for value in (0, 1e-50, 1e40, True, math.nan, math.inf):
                with self.subTest(optimizer=name, eps=value):
                    params = iter([parameter])
                    with self.assertRaisesRegex(ValueError, "^optim_eps "):
                        build_optimizer(name, params, OptimizerSettings(lr=0.001, eps=value))
                    self.assertIs(next(params), parameter)

            with self.subTest(optimizer=name):
                settings = OptimizerSettings(lr=0.001, eps=1.23456789e-8)
                optimizer = build_optimizer(name, [parameter], settings)
                self.assertEqual(optimizer.param_groups[0]["eps"], settings.eps)
                parameter.grad = torch.tensor([0.0, 1.0], dtype=parameter.dtype)
                optimizer.step()
                self.assertTrue(torch.isfinite(parameter).all())
                self.assertEqual(parameter[0].item(), 1.0)
                self.assertLess(parameter[1].item(), 1.0)

    def test_rmsprop_alpha_validation(self) -> None:
        """Reject invalid decay before startup or direct RMSprop construction.

        Returns:
            None. The factory checks the raw value before consuming parameters,
            including when a learner overrides its preset's optimizer.
        """
        parameter = torch.nn.Parameter(torch.ones(1))
        invalid = (-0.01, 1, 1.01, True, False, math.nan, math.inf, -math.inf, 10**400, None, "0.9")
        for value in invalid:
            with self.subTest(alpha=value):
                with self.assertRaisesRegex(ValueError, "^optim_alpha "):
                    validate_algorithm_config(small_args("qplex", optim_alpha=value))
                params = iter([parameter])
                with self.assertRaisesRegex(ValueError, "^optim_alpha "):
                    build_optimizer("rmsprop", params, OptimizerSettings(lr=0.001, alpha=value))
                self.assertIs(next(params), parameter)
        with self.assertRaisesRegex(ValueError, "^optim_alpha "):
            make_case("qmix", optimizer="rmsprop", optim_alpha=True)

    def test_rmsprop_alpha_updates_squared_gradients(self) -> None:
        """Exercise zero decay and values close to one with actual RMSprop updates.

        Returns:
            None. The first step records (1 - alpha) times the squared gradient.
            Only the coordinate with a nonzero gradient moves.
        """
        for alpha in (0, 0.97, 0.99, 0.9999):
            with self.subTest(alpha=alpha):
                validate_algorithm_config(small_args("qplex", optim_alpha=alpha))
                parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
                settings = OptimizerSettings(lr=0.001, alpha=alpha)
                optimizer = build_optimizer("rmsprop", [parameter], settings)
                parameter.grad = torch.tensor([0.0, 2.0])
                optimizer.step()
                torch.testing.assert_close(
                    optimizer.state[parameter]["square_avg"],
                    torch.tensor([0.0, 4.0 * (1 - alpha)]),
                )
                self.assertTrue(torch.isfinite(parameter).all())
                self.assertEqual(parameter[0].item(), 1.0)
                self.assertLess(parameter[1].item(), 1.0)

    def test_adam_ignores_learner_alpha_with_auxiliary_rmsprop(self) -> None:
        """Keep the auxiliary model's decay independent of an Adam learner.

        Returns:
            None. An unused learner setting cannot block training or replace the
            auxiliary optimizer's own valid decay.
        """
        options = dict(optimizer="adam", optim_alpha=1.01, aux_optimizer="rmsprop")
        validate_algorithm_config(small_args("maven", **options))
        case = make_case("maven", **options)
        self.assertIsInstance(case.learner.optimiser, Adam)
        self.assertIsInstance(case.explorer.optimizer, RMSprop)
        self.assertEqual(case.explorer.optimizer.defaults["alpha"], 0.99)

    def test_gradient_clipping_validation(self) -> None:
        """Check startup and direct construction with the same shared settings.

        Returns:
            None. Every preset clips by default. Only a boolean switch can
            disable clipping. Active limits must stay finite and positive in FP32.
        """
        for name in ALGORITHMS:
            with self.subTest(algorithm=name):
                args = small_args(name)
                self.assertIs(args.use_grad_norm_clip, True)
                self.assertEqual(args.grad_norm_clip, 10)
                args.grad_norm_clip = -1
                with self.assertRaisesRegex(ValueError, "grad_norm_clip"):
                    validate_algorithm_config(args)
                with self.assertRaisesRegex(ValueError, "grad_norm_clip"):
                    make_case(name, grad_norm_clip=-1)
                args.use_grad_norm_clip = False
                validate_algorithm_config(args)

        invalid = (0, -0.5, True, False, math.nan, math.inf, 1e-50, 1e40, 10**400, None, "1")
        for field in ("grad_norm_clip", "world_grad_clip"):
            for value in invalid:
                with self.subTest(field=field, value=value):
                    args = small_args("ices", **{field: value})
                    with self.assertRaisesRegex(ValueError, field):
                        validate_algorithm_config(args)
                    with self.assertRaisesRegex(ValueError, field):
                        make_case("ices", **{field: value})
                    args.use_grad_norm_clip = False
                    validate_algorithm_config(args)
        for name in ("qmix", "mat_dec", "commformer"):
            for flag in (0, 1, "False", None):
                with self.subTest(algorithm=name, use_grad_norm_clip=flag):
                    with self.assertRaisesRegex(ValueError, "use_grad_norm_clip"):
                        validate_algorithm_config(small_args(name, use_grad_norm_clip=flag))
                    with self.assertRaisesRegex(ValueError, "use_grad_norm_clip"):
                        make_case(name, use_grad_norm_clip=flag)

    def test_gradient_clipping_switch_on_every_learner(self) -> None:
        """Exercise both clipping modes through actual actor and critic updates.

        Returns:
            None. Disabled clipping leaves real gradients for the optimizers
            and preserves norm logging. CDS retains its own two predictor limits.
        """
        for name in ALGORITHMS:
            for enabled in (True, False):
                with self.subTest(algorithm=name, enabled=enabled):
                    seed_everything()
                    case = make_case(
                        name,
                        use_grad_norm_clip=enabled,
                        grad_norm_clip=0.25 if enabled else 0,
                    )
                    collect_actions(case)
                    params = policy_parameters(case)
                    before = [p.detach().clone() for p in params]
                    with mock.patch.object(
                        torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
                    ) as clip:
                        train_case(case)
                    limits = [call.args[1] for call in clip.call_args_list]
                    if not enabled:
                        clip.assert_not_called()
                    elif name == "cds":
                        self.assertCountEqual(limits, [1.0, 1.0, 0.25])
                    else:
                        self.assertEqual(set(limits), {0.25})
                    self.assertTrue(all(torch.isfinite(p).all() for p in params))
                    self.assertTrue(any(not torch.equal(p, q) for p, q in zip(params, before)))
                    norms = [
                        float(value)
                        for key, value in case.learner.logger.stats.items()
                        if "grad_norm" in key
                    ]
                    self.assertTrue(norms)
                    self.assertTrue(all(math.isfinite(norm) for norm in norms))
                    self.assertGreater(max(norms), 0)

    def test_invalid_settings(self) -> None:
        """Reject misspelled keys and invalid COMA rates before training.

        Returns:
            None. Errors identify the setting before any parameters are consumed.
        """
        with self.assertRaisesRegex(ValueError, "optimizer"):
            validate_algorithm_config(small_args("coma", optimizer="adma"))
        with self.assertRaisesRegex(ValueError, "aux_optimizer"):
            validate_algorithm_config(small_args("maven", aux_optimizer="rms"))
        with self.assertRaisesRegex(ValueError, "optimizer"):
            build_optimizer("missing", [], OptimizerSettings(lr=0.001))
        for rate in (None, True, -0.1, float("nan"), float("inf")):
            with self.subTest(critic_lr=rate), self.assertRaisesRegex(AssertionError, "critic_lr"):
                validate_algorithm_config(small_args("coma", critic_lr=rate))
