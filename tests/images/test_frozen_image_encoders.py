from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from pymarlzooplus.utils.media.image_encoder_utils import ImageEncoder


class TestFrozenImageEncoders(unittest.TestCase):
    """Exercise real pretrained models and their installed preprocessing libraries.

    These CPU integration checks download the same public weights as production.
    They complement the raw-pixel tests by validating ResNet18, SlimSAM, and CLIP
    across the dependency stacks selected for each supported Python version.
    """

    def test_features_preserve_batching_and_input_pixels(self) -> None:
        """Check finite image features, agent ordering, and independent minibatches.

        Three images span two minibatches, including a final singleton. Repeating
        inference one image at a time must retain the features in agent order;
        small floating-point differences from batched CPU kernels are permitted.
        SlimSAM's vectors are also compared exactly with the real model's BCHW
        embeddings flattened independently in NumPy, preserving channel/spatial order.

        Returns:
            None: All backends must return finite float32 features of their declared
                width, leave uint8 inputs intact, and create no parameter gradients.
                When PYMARL_COMPAT_ARTIFACTS is set, save dimensions, layout metadata,
                and completed assertions as a JSON report in that directory.
        """
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        image[:32, :48] = (255, 128, 1)
        image[32:, 48:] = (2, 127, 254)
        observations = {
            "first": image,
            "second": image[::-1, ::-1].copy(),
            "third": np.full_like(image, 255),
        }
        originals = {agent: pixels.copy() for agent, pixels in observations.items()}
        # Report fields combine backend names, dimensions, strides and booleans.
        report: Dict[str, Dict[str, Any]] = {}

        for backend in ("ResNet18", "SlimSAM", "CLIP"):
            with self.subTest(backend=backend):
                report[backend] = {"verified": False}
                encoder = ImageEncoder(
                    called_from="env",
                    centralized_image_encoding=False,
                    trainable_cnn=False,
                    image_encoder=backend,
                    image_encoder_batch_size=2,
                    image_encoder_use_cuda=False,
                )
                try:
                    features = encoder.observation(observations)
                    self.assertIsInstance(features, tuple)
                    self.assertEqual(len(features), len(observations))
                    self.assertFalse(encoder.image_encoder.training)
                    for feature in features:
                        self.assertEqual(feature.shape, encoder.observation_space)
                        self.assertEqual(feature.dtype, np.float32)
                        self.assertTrue(np.isfinite(feature).all())

                    if backend == "SlimSAM":
                        # Use the actual model output as the oracle: a layout fix must
                        # preserve feature identities, not merely avoid an exception.
                        pixels = np.stack(list(observations.values())[:2])
                        with torch.no_grad():
                            processed = encoder.processor(pixels, return_tensors="pt")
                            embeddings = encoder.image_encoder.get_image_embeddings(
                                pixel_values=processed["pixel_values"]
                            )
                        reference = np.stack(
                            [image.cpu().numpy().ravel(order="C") for image in embeddings]
                        )
                        np.testing.assert_array_equal(np.stack(features[:2]), reference)
                        report[backend].update(
                            embedding_shape=list(embeddings.shape),
                            embedding_strides=list(embeddings.stride()),
                            contiguous=embeddings.is_contiguous(),
                            exact_logical_feature_order=True,
                        )

                    # Different RGB scenes must not collapse to empty/constant features.
                    self.assertGreater(float(np.linalg.norm(features[0] - features[2])), 1e-6)
                    encoder.image_encoder_batch_size = 1
                    individual = encoder.observation(observations)
                    for batched, single in zip(features, individual):
                        np.testing.assert_allclose(batched, single, rtol=1e-4, atol=1e-4)
                    for agent, pixels in observations.items():
                        np.testing.assert_array_equal(pixels, originals[agent])
                    self.assertTrue(
                        all(parameter.grad is None for parameter in encoder.parameters())
                    )
                    report[backend].update(
                        verified=True,
                        feature_shape=list(features[0].shape),
                        dtype=str(features[0].dtype),
                        agent_count=len(features),
                        minibatch_consistent=True,
                        input_pixels_unchanged=True,
                        no_parameter_gradients=True,
                    )
                finally:
                    # Release model weights before loading the next backend on CI.
                    del encoder
                    artifacts = os.environ.get("PYMARL_COMPAT_ARTIFACTS")
                    if artifacts:
                        directory = Path(artifacts)
                        directory.mkdir(parents=True, exist_ok=True)
                        (directory / "image-encoders.json").write_text(
                            json.dumps(report, indent=2) + "\n",
                            encoding="utf-8",
                        )


if __name__ == "__main__":
    unittest.main()
