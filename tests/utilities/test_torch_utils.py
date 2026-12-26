"""Numerical and gradient contracts for the shared PyTorch helpers."""

from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

# The package initializer imports optional simulators; these tests only need PyTorch.
spec = importlib.util.spec_from_file_location(
    "torch_utils_under_test",
    Path(__file__).resolve().parents[2] / "pymarlzooplus/utils/torch_utils.py",
)
torch_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(torch_utils)


class TestTorchUtils(unittest.TestCase):
    """Check device handling, initialization, target updates, and differentiable operations."""

    @classmethod
    def setUpClass(cls) -> None:
        """Use one CPU thread for the small numerical fixtures."""
        torch.set_num_threads(1)

    def test_thread_limit_validation_preserves_process_state(self) -> None:
        """Reject invalid configuration without changing the caller's PyTorch thread pool.

        Returns:
            None: Both settings accept positive integers and reject ambiguous or invalid
            values, with the offending configuration key included in the error.
        """
        before = torch.get_num_threads()
        for name in ("torch_num_threads", "worker_torch_num_threads"):
            for value in (1, 2, 4):
                with self.subTest(parameter=name, value=value):
                    self.assertEqual(torch_utils.validate_torch_num_threads(value, name), value)
            for value in (0, -1, True, False, 1.0, 1.5, "2", None, float("inf")):
                with self.subTest(parameter=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        torch_utils.validate_torch_num_threads(value, name)
        self.assertEqual(torch.get_num_threads(), before)

    def test_explicit_cpu_transfer_is_not_skipped(self) -> None:
        """Both string and torch.device destinations must reach the transfer method."""
        module = nn.Linear(3, 2).double()
        for device in ("cpu", torch.device("cpu")):
            with self.subTest(device=device), mock.patch.object(
                module, "to", wraps=module.to
            ) as transfer:
                self.assertIs(torch_utils.to_cuda(module, device), module)
                transfer.assert_called_once_with(device)
                self.assertEqual(module.weight.dtype, torch.float64)
        tensor = torch.arange(3, dtype=torch.float64)
        torch.testing.assert_close(torch_utils.to_cuda(tensor, "cpu"), tensor)

    def test_device_transfer_returns_tensor_results_and_in_place_controllers(self) -> None:
        """Support transfer methods returning either a new object or None without a GPU."""
        controller = mock.Mock()
        controller.cuda.return_value = None
        controller.to.return_value = None
        self.assertIs(torch_utils.to_cuda(controller), controller)
        controller.cuda.assert_called_once_with()
        self.assertIs(torch_utils.to_cuda(controller, "cuda:2"), controller)
        controller.to.assert_called_once_with("cuda:2")
        moved = torch.zeros(2)
        controller.to.return_value = moved
        self.assertIs(torch_utils.to_cuda(controller, "cpu"), moved)

    def test_initialization_handles_optional_bias_without_replacing_parameters(self) -> None:
        """Custom in-place initializers run without autograd, and biasless layers are valid."""
        def fill_weight(weight, gain):
            return weight.fill_(gain)

        for with_bias in (False, True):
            with self.subTest(bias=with_bias):
                module = nn.Linear(3, 2, bias=with_bias).double()
                weight = module.weight
                module.weight.grad = torch.ones_like(weight)
                bias_init = mock.Mock(side_effect=nn.init.zeros_)
                self.assertIs(torch_utils.init(module, fill_weight, bias_init, gain=2), module)
                self.assertIs(module.weight, weight)
                torch.testing.assert_close(weight, torch.full_like(weight, 2))
                torch.testing.assert_close(weight.grad, torch.ones_like(weight))
                self.assertTrue(weight.requires_grad)
                if with_bias:
                    bias_init.assert_called_once_with(module.bias)
                    torch.testing.assert_close(module.bias, torch.zeros_like(module.bias))
                else:
                    bias_init.assert_not_called()

    def test_orthogonal_initialization_preserves_gains_and_rng_sequence(self) -> None:
        """The shared initializer matches PyTorch with the former hidden/output gains."""
        for activate, gain in ((False, 0.01), (False, 0.7), (True, 0.01)):
            for with_bias in (False, True):
                with self.subTest(activate=activate, gain=gain, bias=with_bias):
                    actual = nn.Linear(3, 5, bias=with_bias).double()
                    expected = copy.deepcopy(actual)
                    torch.manual_seed(17)
                    nn.init.orthogonal_(
                        expected.weight, gain=nn.init.calculate_gain("relu") if activate else gain
                    )
                    if with_bias:
                        nn.init.zeros_(expected.bias)
                    expected_rng = torch.get_rng_state()
                    torch.manual_seed(17)
                    torch_utils.init_orthogonal(actual, gain=gain, activate=activate)
                    torch.testing.assert_close(actual.weight, expected.weight, rtol=0, atol=0)
                    self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
                    if with_bias:
                        torch.testing.assert_close(actual.bias, expected.bias)

    def test_soft_update_preserves_gradients_parameter_identity_and_buffers(self) -> None:
        """Polyak updates only modify the supplied parameters and do not build a graph."""
        for tau in (0.0, 0.25, 1.0):
            with self.subTest(tau=tau):
                target, source = nn.BatchNorm1d(3).double(), nn.BatchNorm1d(3).double()
                with torch.no_grad():
                    for parameter in target.parameters():
                        parameter.fill_(2)
                        parameter.grad = torch.full_like(parameter, 7)
                    for parameter in source.parameters():
                        parameter.fill_(6)
                        parameter.grad = torch.full_like(parameter, 9)
                    target.running_mean.fill_(11)
                    source.running_mean.fill_(19)
                identities = [id(p) for p in target.parameters()]
                torch_utils.soft_update(target.parameters(), source.parameters(), tau)
                self.assertEqual([id(p) for p in target.parameters()], identities)
                for parameter in target.parameters():
                    torch.testing.assert_close(parameter, torch.full_like(parameter, 2 + 4 * tau))
                    torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 7))
                    self.assertIsNone(parameter.grad_fn)
                for parameter in source.parameters():
                    torch.testing.assert_close(parameter, torch.full_like(parameter, 6))
                    torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 9))
                torch.testing.assert_close(
                    target.running_mean, torch.full_like(target.running_mean, 11)
                )

    def test_soft_update_rejects_mismatches_before_changing_any_target(self) -> None:
        """A truncated zip or late shape mismatch must not silently update only some weights."""
        targets = [nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(3))]
        cases = [([torch.zeros(2)], 0.5), ([torch.zeros(2), torch.zeros(4)], 0.5)]
        cases += [([torch.zeros(2), torch.zeros(3)], tau) for tau in (-0.1, 1.1, float("nan"))]
        for sources, tau in cases:
            with self.subTest(shapes=[x.shape for x in sources], tau=tau):
                with self.assertRaises(ValueError):
                    torch_utils.soft_update(iter(targets), iter(sources), tau)
                for target in targets:
                    torch.testing.assert_close(target, torch.ones_like(target))

    def test_optional_gradient_clipping_preserves_the_original_norm(self) -> None:
        """Check clipping and logging independently with one-shot parameter iterators.

        Returns:
            None. A limit of one scales a norm-five gradient only when enabled.
            An unlogged, unclipped step skips the norm reduction entirely.
        """
        parameter = nn.Parameter(torch.zeros(2))
        original = torch.tensor([3.0, 4.0])
        for enabled in (False, True):
            for logging in (False, True):
                with self.subTest(enabled=enabled, logging=logging):
                    parameter.grad = original.clone()
                    with mock.patch.object(
                        torch_utils, "get_grad_norm", wraps=torch_utils.get_grad_norm
                    ) as measure:
                        norm = torch_utils.clip_grad_norm(
                            iter([parameter]),
                            1.0,
                            enabled=enabled,
                            collect_stats=logging,
                        )
                    self.assertEqual(measure.call_count, int(logging and not enabled))
                    if logging:
                        self.assertEqual(norm.item(), 5.0)
                        self.assertFalse(norm.requires_grad)
                    else:
                        self.assertIsNone(norm)
                    expected = original / 5 if enabled else original
                    torch.testing.assert_close(parameter.grad, expected)

    def test_gradient_norm_does_not_clip_or_modify_gradients(self) -> None:
        """Measure the norm of concatenated dense gradients while ignoring missing gradients."""
        parameters = [nn.Parameter(torch.zeros(2, dtype=torch.float64)) for _ in range(3)]
        parameters[0].grad = torch.tensor([3.0, 0.0], dtype=torch.float64)
        parameters[2].grad = torch.tensor([0.0, 4.0], dtype=torch.float64)
        before = [p.grad.clone() if p.grad is not None else None for p in parameters]
        norm = torch_utils.get_grad_norm(iter(parameters))
        self.assertEqual(norm.item(), 5.0)
        self.assertFalse(norm.requires_grad)
        self.assertEqual(norm.dtype, torch.float64)
        for parameter, old_grad in zip(parameters, before):
            if old_grad is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(parameter.grad, old_grad)
        empty_grad = torch_utils.get_grad_norm([parameters[1]])
        self.assertEqual(empty_grad.item(), 0)
        self.assertEqual(empty_grad.dtype, torch.float64)
        self.assertEqual(empty_grad.device, parameters[1].device)
        self.assertEqual(torch_utils.get_grad_norm(iter(())).item(), 0)

    def test_gradient_norm_groups_devices_before_reduction(self) -> None:
        """Combine encoder and policy gradients without stacking across devices.

        Returns:
            None. Exercise a second device on CPU-only builds using shape-only meta
            tensors. On CUDA hosts also verify the numeric norm in both device orders.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "meta")
        encoder = nn.Parameter(torch.zeros(2, device=device))
        policy = nn.Parameter(torch.zeros(2))
        encoder.grad = torch.tensor([3.0, 0.0], device=device)
        policy.grad = torch.tensor([0.0, 4.0])
        norm = torch_utils.get_grad_norm([encoder, policy])
        self.assertEqual(norm.device, encoder.device)
        self.assertFalse(norm.requires_grad)
        self.assertEqual(policy.grad.device.type, "cpu")
        self.assertEqual(encoder.grad.device, encoder.device)
        if device.type == "cuda":
            self.assertEqual(norm.item(), 5.0)
            reverse = torch_utils.get_grad_norm([policy, encoder])
            self.assertEqual(reverse.device, policy.device)
            self.assertEqual(reverse.item(), 5.0)

    def test_huber_penalizes_both_error_signs(self) -> None:
        """Check values and gradients against PyTorch, including both threshold boundaries."""
        for dtype in (torch.float32, torch.float64):
            for delta in (1.0, 10.0):
                with self.subTest(dtype=dtype, delta=delta):
                    errors = torch.tensor(
                        [-20.0, -delta, -0.5, 0.0, 0.5, delta, 20.0],
                        dtype=dtype,
                        requires_grad=True,
                    )
                    reference = errors.detach().clone().requires_grad_()
                    actual = torch_utils.huber_loss(errors, delta)
                    expected = F.huber_loss(
                        reference, torch.zeros_like(reference), delta=delta, reduction="none"
                    )
                    torch.testing.assert_close(actual, expected)
                    actual.sum().backward()
                    expected.sum().backward()
                    torch.testing.assert_close(errors.grad, reference.grad)
                    self.assertEqual(errors.grad[0].item(), -delta)
                    self.assertEqual(errors.grad[-1].item(), delta)

    def test_top_one_sampling_matches_pytorch(self) -> None:
        """Seeded soft and hard samples retain PyTorch's categorical sampling behavior."""
        logits = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4) / 10
        for hard in (False, True):
            for dim in (1, -1):
                with self.subTest(hard=hard, dim=dim):
                    torch.manual_seed(23)
                    expected = F.gumbel_softmax(logits, tau=0.7, hard=hard, dim=dim)
                    torch.manual_seed(23)
                    actual = torch_utils.gumbel_softmax_topk(logits, tau=0.7, hard=hard, dim=dim)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_top_k_mask_keeps_soft_sample_gradients(self) -> None:
        """Hard masks select exactly k entries but differentiate through the soft sample."""
        for dim in (1, -1):
            with self.subTest(dim=dim):
                logits = torch.linspace(-1, 1, 24).reshape(2, 3, 4).requires_grad_()
                reference = logits.detach().clone().requires_grad_()
                weights = torch.arange(24).reshape_as(logits)
                torch.manual_seed(29)
                soft = F.gumbel_softmax(reference, tau=0.6, hard=False, dim=dim)
                torch.manual_seed(29)
                hard = torch_utils.gumbel_softmax_topk(logits, topk=2, tau=0.6, hard=True, dim=dim)
                self.assertTrue(torch.all((hard == 0) | (hard == 1)))
                torch.testing.assert_close(hard.sum(dim), torch.full_like(hard.sum(dim), 2))
                self.assertEqual(hard.dtype, logits.dtype)
                self.assertEqual(hard.device, logits.device)
                (hard * weights).sum().backward()
                (soft * weights).sum().backward()
                torch.testing.assert_close(logits.grad, reference.grad)


if __name__ == "__main__":
    unittest.main()
