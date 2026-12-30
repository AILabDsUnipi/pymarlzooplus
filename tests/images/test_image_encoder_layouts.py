from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Dict, List
from unittest import mock

import numpy as np
import torch
from numpy import ndarray
from torch import Tensor, nn

from pymarlzooplus.utils.media.image_encoder_utils import ImageEncoder, TrainableImageEncoder


def process_images(images: ndarray, return_tensors: str) -> Dict[str, Tensor]:
    """Convert fixture RGB batches to channel-first tensors without model downloads.

    Args:
        images (ndarray): Uint8 pixels shaped ``[B, H, W, 3]``. The first pixel
            encodes an image ID used to distinguish agents in the output features.
        return_tensors (str): The production wrapper must request PyTorch tensors.

    Returns:
        Dict[str, Tensor]: Processor-compatible mapping with float32 BCHW pixels.
    """
    assert return_tensors == "pt"
    return {"pixel_values": torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float()}


class StridedEmbeddingModel(nn.Module):
    """Produce distinct, differentiable features in explicitly chosen memory layouts.

    Args:
        layout (str): One of contiguous, transposed, channels_last, or sliced.

    Attributes:
        outputs (List[Tensor]): Returned embedding tensors, retained for ownership
            and stride assertions. Their first axis always indexes input images.
        grad_modes (List[bool]): Gradient-recording state during each model call.
        scale (nn.Parameter): Trainable scalar exposing accidental gradient tracking.
    """

    def __init__(self, layout: str) -> None:
        """Initialize a small model whose output values identify channels and agents.

        Args:
            layout (str): Memory layout selected for all calls to this fixture.

        Returns:
            None: Initializes model state and empty call records.
        """
        super().__init__()
        self.layout: str = layout
        self.outputs: List[Tensor] = []
        self.grad_modes: List[bool] = []
        self.scale: nn.Parameter = nn.Parameter(torch.ones(()))

    def get_image_embeddings(self, pixel_values: Tensor) -> Tensor:
        """Return image IDs plus channel/spatial offsets, retaining the chosen strides.

        Args:
            pixel_values (Tensor): Float32 BCHW pixels supplied by the processor.

        Returns:
            Tensor: Features with logical shape ``[B, 2, 3, 4]`` before a transpose
                or slice. Image ``i`` receives a distinct ``100 * image_id`` offset.
        """
        self.grad_modes.append(torch.is_grad_enabled())
        ids = pixel_values[:, 0, 0, 0].reshape(-1, 1, 1, 1)
        offsets = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
        embeddings = (ids * 100 + offsets) * self.scale
        if self.layout == "transposed":
            embeddings = embeddings.transpose(2, 3)
        elif self.layout == "channels_last":
            embeddings = embeddings.contiguous(memory_format=torch.channels_last)
        elif self.layout == "sliced":
            embeddings = embeddings[:, :, ::2, :]
        self.outputs.append(embeddings)
        return embeddings


class TestTrainableEncoderSettings(unittest.TestCase):
    """Verify direct trainable encoder construction without loading simulator assets."""

    def test_invalid_settings_fail_before_allocating_layers(self) -> None:
        """Check the same integer constraints used by training and search.

        Returns:
            None. Zero is valid only for the frame limit, and no rejected
            setting reaches a convolution or needs a configured GPU.
        """
        defaults = {"cnn_features_dim": 8, "cnn_microbatch_size": 0}
        with mock.patch.object(nn, "Conv2d") as convolution:
            for key, invalid in (
                ("cnn_features_dim", (0, -1, True, False, 2.0, "4", None)),
                ("cnn_microbatch_size", (-1, True, False, 2.0, "4", None)),
            ):
                for value in invalid:
                    args = SimpleNamespace(**{**defaults, key: value})
                    with self.subTest(key=key, value=value), self.assertRaisesRegex(
                        ValueError,
                        key,
                    ):
                        TrainableImageEncoder(((3, 40, 44), 0), args)
            convolution.assert_not_called()

    def test_single_feature_projection_retains_image_signal(self) -> None:
        """Confirm that the smallest valid projection still responds to pixels.

        Returns:
            None. A white frame produces a larger feature than a black frame
            and backpropagation reaches the convolution through the projection.
        """
        args = SimpleNamespace(
            cnn_features_dim=1,
            cnn_microbatch_size=0,
            device="cpu",
            device_cnn_modules="cpu",
        )
        encoder = TrainableImageEncoder(((3, 40, 44), 0), args)
        # Keep every ReLU on its positive branch for the white frame.
        with torch.no_grad():
            for parameter in encoder.parameters():
                parameter.fill_(0.01)
        frames = torch.zeros((2, 3, 40, 44), dtype=torch.uint8)
        frames[1].fill_(255)
        features = encoder(frames)
        self.assertEqual(tuple(features.shape), (2, 1))
        difference = features[1, 0] - features[0, 0]
        self.assertGreater(difference.item(), 0)
        difference.backward()
        gradient = encoder.cnn[0].weight.grad
        self.assertTrue(torch.isfinite(gradient).all().item())
        self.assertGreater(gradient.abs().sum().item(), 0)


class TestSamEmbeddingLayouts(unittest.TestCase):
    """Exercise production SlimSAM conversion and batching with controlled tensor strides."""

    @staticmethod
    def encoder(layout: str, batch_size: int = 2, centralized: bool = False) -> ImageEncoder:
        """Construct the production wrapper around a small deterministic embedding model.

        Args:
            layout (str): Requested embedding layout, independent of input pixels.
            batch_size (int): Maximum images per call through observation().
            centralized (bool): Exercise parent-runner rather than environment encoding.

        Returns:
            ImageEncoder: Real conversion/batching methods with test-only model and
                processor dependencies; no pretrained assets are loaded by this fixture.
        """
        encoder = ImageEncoder.__new__(ImageEncoder)
        nn.Module.__init__(encoder)
        encoder.device = "cpu"
        encoder.trainable_cnn = False
        encoder.centralized_image_encoding = centralized
        encoder.called_from = "parallel_runner" if centralized else "env"
        encoder.image_encoder_batch_size = batch_size
        encoder.processor = process_images
        encoder.image_encoder = StridedEmbeddingModel(layout).eval()
        encoder.image_encoder_predict = encoder.sam_predict
        return encoder

    @staticmethod
    def expected(image_ids: List[int], layout: str) -> ndarray:
        """Build independent NumPy reference features in logical channel/row/column order.

        Args:
            image_ids (List[int]): IDs in the exact expected agent/batch order.
            layout (str): Logical transpose or slice used by the fixture model.

        Returns:
            ndarray: Float32 rows whose values enumerate each image's expected features.
        """
        features = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        if layout == "transposed":
            features = features.swapaxes(1, 2)
        elif layout == "sliced":
            features = features[:, ::2, :]
        return np.stack([(features + 100 * image_id).ravel(order="C") for image_id in image_ids])

    def test_exact_features_for_contiguous_and_strided_embeddings(self) -> None:
        """Flatten singleton and multi-image embeddings without changing values or pixels.

        Returns:
            None: Assertions require exact ordering, float32 output, no recorded
                gradients, and genuinely incompatible strides in every strided case.
        """
        for layout in ("contiguous", "transposed", "channels_last", "sliced"):
            for count in (1, 3):
                with self.subTest(layout=layout, batch=count):
                    ids = list(range(count))
                    pixels = np.stack([np.full((4, 5, 3), i, dtype=np.uint8) for i in ids])
                    before = pixels.copy()
                    encoder = self.encoder(layout)
                    actual = encoder.sam_predict(pixels)
                    expected = self.expected(ids, layout)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(pixels, before)
                    self.assertEqual(actual.dtype, np.float32)
                    model = encoder.image_encoder
                    self.assertEqual(model.grad_modes, [False])
                    self.assertIsNone(model.scale.grad)
                    output = model.outputs[0]
                    self.assertFalse(output.requires_grad)
                    if layout != "contiguous":
                        self.assertFalse(output.is_contiguous())
                        # Establish that these inputs actually reproduce the old failure.
                        with self.assertRaises(RuntimeError):
                            output.view(count, -1)
                    np.testing.assert_array_equal(output.numpy().reshape(count, -1), expected)

    def test_invalid_frozen_batch_limits_fail_before_backend_loading(self) -> None:
        """Check standalone encoder construction for both model owners.

        Returns:
            None. No pretrained assets or optional backend imports are needed.
        """
        for owner in ("env", "parallel_runner"):
            options = {
                "called_from": owner,
                "centralized_image_encoding": owner == "parallel_runner",
                "trainable_cnn": False,
                "image_encoder": "unused",
                "image_encoder_batch_size": 1,
                "image_encoder_use_cuda": False,
            }
            for key, invalid in (
                ("image_encoder_batch_size", (False, True, 0, -1, 1.5, "2", None)),
                ("image_encoder_use_cuda", ("False", 1)),
                ("trainable_cnn", ("True", 0)),
                ("centralized_image_encoding", ("False", 1)),
            ):
                for value in invalid:
                    with self.subTest(owner=owner, field=key, value=value):
                        with self.assertRaisesRegex(ValueError, key):
                            ImageEncoder(**{**options, key: value})
        with self.assertRaisesRegex(ValueError, "centralized_image_encoding"):
            ImageEncoder(**{**options, "trainable_cnn": True})

    def test_agent_order_across_minibatches_and_encoding_locations(self) -> None:
        """Keep agent rows stable for local/central encoding and final singleton batches.

        Returns:
            None: Exact feature and call-size checks cover batch sizes below, equal
                to, and above the number of images, without relying on sorted agent keys.
        """
        ids = [2, 0, 1]
        observations = {
            name: np.full((4, 5, 3), image_id, dtype=np.uint8)
            for name, image_id in zip(("third", "first", "second"), ids)
        }
        originals = {name: image.copy() for name, image in observations.items()}
        for centralized in (False, True):
            for batch_size in (1, 2, 3, 5):
                with self.subTest(centralized=centralized, batch_size=batch_size):
                    encoder = self.encoder("channels_last", batch_size, centralized)
                    actual = encoder.observation(observations)
                    self.assertIsInstance(actual, tuple)
                    np.testing.assert_array_equal(
                        np.stack(actual),
                        self.expected(ids, "channels_last"),
                    )
                    expected_batches = [min(batch_size, 3 - i) for i in range(0, 3, batch_size)]
                    self.assertEqual(
                        [output.shape[0] for output in encoder.image_encoder.outputs],
                        expected_batches,
                    )
                    for name, image in observations.items():
                        np.testing.assert_array_equal(image, originals[name])


if __name__ == "__main__":
    unittest.main()
