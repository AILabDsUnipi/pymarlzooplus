from __future__ import annotations

import unittest

import numpy as np

from pymarlzooplus.utils.image_encoder_utils import ImageEncoder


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

        Returns:
            None: All backends must return finite float32 features of their declared
                width, leave uint8 inputs intact, and create no parameter gradients.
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

        for backend in ("ResNet18", "SlimSAM", "CLIP"):
            with self.subTest(backend=backend):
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
                finally:
                    # Release model weights before loading the next backend on CI.
                    del encoder


if __name__ == "__main__":
    unittest.main()
