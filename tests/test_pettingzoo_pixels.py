from __future__ import annotations

import unittest
from typing import Dict, Tuple

import numpy as np
import torch
from numpy import ndarray

from pymarlzooplus.envs.pettingzoo_wrapper import ObservationPZ, _PettingZooWrapper
from pymarlzooplus.utils.image_encoder_utils import ImageEncoder


class TestPettingZooPixels(unittest.TestCase):
    """Check exact RGB arithmetic independently of ROMs and simulator installation.

    The fixtures contain actual palette values used by the Atari wrappers, including
    channels above 127. Assertions cover ownership, channel order, saturating addition,
    and the established per-agent masking convention on both NumPy generations.
    """

    @staticmethod
    def wrapper(partial: bool) -> ObservationPZ:
        """Construct only the frame-combination part of the production wrapper.

        Args:
            partial: Whether the returned images should contain per-agent masks.

        Returns:
            ObservationPZ: Real production methods without an unused image model or ROM.
        """
        wrapper = ObservationPZ.__new__(ObservationPZ)
        wrapper.partial_observation = partial
        return wrapper

    def assert_rgb(self, images: Dict[str, ndarray], shape: Tuple[int, int, int]) -> None:
        """Assert two independently owned uint8 RGB observations.

        Args:
            images: Agent-keyed results from a production frame-combination method.
            shape: Expected spatial and channel dimensions, ``(height, width, 3)``.

        Returns:
            None: Assertions report a changed pixel representation or shared storage.
        """
        self.assertEqual(list(images), ["first_0", "second_0"])
        for image in images.values():
            self.assertEqual(image.dtype, np.uint8)
            self.assertEqual(image.shape, shape)
            self.assertTrue(image.flags.writeable)
        self.assertFalse(np.shares_memory(images["first_0"], images["second_0"]))

    def test_exact_palette_replacement_on_strided_pixels(self) -> None:
        """Preserve near-matching pixels and replace all matching high-valued channels.

        Returns:
            None: A regression in comparison, broadcasting, or mutation fails the test.
        """
        storage = np.zeros((4, 8, 3), dtype=np.uint8)
        image = storage[:, ::2, :]
        image[0, 0] = (232, 232, 74)
        image[1, 1] = (232, 232, 74)
        image[2, 2] = (231, 232, 74)
        image[3, 3] = (255, 128, 0)
        expected = image.copy()
        expected[0, 0] = expected[1, 1] = (197, 124, 238)
        actual = ObservationPZ.replace_color(image, (232, 232, 74), (197, 124, 238))
        self.assertIs(actual, image)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(storage[0, 0, 0], 197)

    def test_space_invaders_full_and_partial_frames(self) -> None:
        """Check shield motion, player masks, shared pixels, and uint8 saturation.

        Returns:
            None: Every output pixel must match the independent expected frame.
        """
        first = np.zeros((6, 8, 3), dtype=np.uint8)
        second = np.zeros_like(first)
        first[0, 0] = second[0, 0] = (20, 30, 40)
        first[1, 1], second[1, 2] = (181, 83, 40), (181, 83, 40)
        first[4, 1], second[4, 2] = (50, 132, 50), (50, 132, 50)
        first[4, 5], second[4, 6] = (162, 134, 56), (162, 134, 56)
        first[2, 3], second[2, 3] = (200, 150, 100), (100, 150, 200)
        expected = second.copy()
        # OpenCV addition saturates at 255; unsigned NumPy addition would wrap.
        expected[2, 3] = (255, 255, 255)
        for partial in (False, True):
            with self.subTest(partial=partial):
                result = self.wrapper(partial).space_invaders_v2_get_combined_images(
                    first.copy(), second.copy()
                )
                self.assert_rgb(result, first.shape)
                for agent, hidden in (("first_0", (4, 6)), ("second_0", (4, 2))):
                    agent_expected = expected.copy()
                    if partial:
                        agent_expected[hidden] = (0, 0, 0)
                    np.testing.assert_array_equal(result[agent], agent_expected)

    def test_space_invaders_sensitivity_retains_common_pixels(self) -> None:
        """Check that a nonzero threshold retains common areas without doubling them.

        Returns:
            None: Threshold and grayscale conversion must preserve the expected value.
        """
        first = np.full((2, 3, 3), 10, dtype=np.uint8)
        second = np.full_like(first, 11)
        result = self.wrapper(False).space_invaders_v2_get_combined_images(
            first, second, sensitivity=1
        )
        for image in result.values():
            np.testing.assert_array_equal(image, np.full_like(first, 10))

    def test_entombed_palette_and_frame_order(self) -> None:
        """Preserve Entombed's established player masking in either flicker-frame order.

        Returns:
            None: Palette matching, frame selection, and view isolation are checked.
        """
        first = np.full((5, 7, 3), 20, dtype=np.uint8)
        second = first.copy()
        first[1, 1] = (232, 232, 74)
        second[3, 5] = (197, 124, 238)
        expected = second.copy()
        expected[1, 1] = (232, 232, 74)
        for partial in (False, True):
            for reverse in (False, True):
                with self.subTest(partial=partial, reverse=reverse):
                    frames = (second.copy(), first.copy()) if reverse else (
                        first.copy(), second.copy()
                    )
                    result = self.wrapper(partial).entombed_cooperative_v3_get_combined_images(
                        *frames
                    )
                    self.assert_rgb(result, first.shape)
                    for agent, hidden in (("first_0", (1, 1)), ("second_0", (3, 5))):
                        agent_expected = expected.copy()
                        if partial:
                            agent_expected[hidden] = (0, 0, 0)
                        np.testing.assert_array_equal(result[agent], agent_expected)

    def test_raw_preprocessing_preserves_rgb_values_and_state_order(self) -> None:
        """Exercise real image preprocessing and the wrapper's float32 state boundary.

        Returns:
            None: RGB becomes CHW without scaling, clipping, channel swaps, or overflow.
        """
        encoder = ImageEncoder("env", False, True, "ResNet18", 2, False)
        first = np.empty((224, 224, 3), dtype=np.uint8)
        first[:] = (0, 127, 255)
        second = np.empty_like(first)
        second[:] = (232, 197, 74)
        output = encoder.observation({"first_0": first, "second_0": second})
        self.assertEqual(len(output), 2)
        for raw, processed in zip((first, second), output):
            self.assertEqual(processed.dtype, np.uint8)
            np.testing.assert_array_equal(processed, raw.transpose(2, 0, 1))
            tensor = torch.as_tensor(processed, dtype=torch.float32)
            np.testing.assert_array_equal(tensor.numpy(), processed.astype(np.float32))
        wrapper = _PettingZooWrapper.__new__(_PettingZooWrapper)
        wrapper._is_image = True
        wrapper.trainable_cnn = True
        wrapper.centralized_image_encoding = False
        wrapper._obs = output
        state = wrapper.get_state()
        self.assertEqual(state.dtype, np.float32)
        self.assertEqual(state.shape, (2, 3, 224, 224))
        np.testing.assert_array_equal(state, np.stack(output).astype(np.float32))

    def test_centralized_encoder_passes_original_pixel_values(self) -> None:
        """Keep raw agent order and uint8 values when encoding is deferred to the parent.

        Returns:
            None: The worker must not normalize or reinterpret image bytes.
        """
        encoder = ImageEncoder("env", True, False, "ResNet18", 2, False)
        images = {"first_0": np.full((3, 4, 3), 255, dtype=np.uint8)}
        result = encoder.observation(images)
        self.assertIs(result[0], images)
        self.assertEqual(result[0]["first_0"].dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
