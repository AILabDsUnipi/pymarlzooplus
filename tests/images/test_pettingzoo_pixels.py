from __future__ import annotations

import unittest
from typing import Dict, Tuple

import numpy as np
import torch
from numpy import ndarray

from pymarlzooplus.envs.pettingzoo_wrapper import ObservationPZ, _PettingZooWrapper
from pymarlzooplus.utils.media.image_encoder_utils import ImageEncoder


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
        first = np.zeros((210, 160, 3), dtype=np.uint8)
        second = np.zeros_like(first)
        first[20, 0] = second[20, 0] = (20, 30, 40)
        first[160, 45], second[160, 46] = (181, 83, 40), (181, 83, 40)
        first[190, 30], second[190, 31] = (50, 132, 50), (50, 132, 50)
        first[190, 120], second[190, 121] = (162, 134, 56), (162, 134, 56)
        first[50, 3], second[50, 3] = (200, 150, 100), (100, 150, 200)
        for frame in (first, second):
            frame[10, 5] = frame[198, 33] = (50, 132, 50)
            frame[10, 85] = frame[198, 122] = (162, 134, 56)
        expected = second.copy()
        # OpenCV addition saturates at 255; unsigned NumPy addition would wrap.
        expected[50, 3] = (255, 255, 255)
        for partial in (False, True):
            with self.subTest(partial=partial):
                result = self.wrapper(partial).space_invaders_v2_get_combined_images(
                    first.copy(),
                    second.copy(),
                )
                self.assert_rgb(result, first.shape)
                for agent, hidden in (("first_0", (190, 121)), ("second_0", (190, 31))):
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
            first,
            second,
            sensitivity=1,
        )
        for image in result.values():
            np.testing.assert_array_equal(image, np.full_like(first, 10))

    def test_space_invaders_saucer_uses_only_current_pixels(self) -> None:
        """Remove saucer trails without hiding its current sprite in either agent's view.

        Returns:
            None: Exact full-frame comparisons cover motion in both directions, a
                stationary saucer, appearance, disappearance, and an older projectile
                overlapping its current position. Nearby RGB values remain unchanged,
                and the newer input frame retains its original pixels.
        """
        color = (151, 25, 122)
        for old_x, new_x in ((20, 21), (21, 20), (20, 20), (None, 20), (20, None)):
            for partial in (False, True):
                with self.subTest(old_x=old_x, new_x=new_x, partial=partial):
                    first = np.zeros((210, 160, 3), dtype=np.uint8)
                    second = np.zeros_like(first)
                    # Near-matching RGB and unchanged HUD pixels are not saucer pixels.
                    first[14, 100] = second[14, 100] = (151, 25, 121)
                    first[10, 5] = second[10, 5] = (50, 132, 50)
                    first[10, 85] = second[10, 85] = (162, 134, 56)
                    if old_x is not None:
                        first[14:16, old_x:old_x + 3] = color
                    if new_x is not None:
                        second[14:16, new_x:new_x + 3] = color
                        # The newer saucer must win over the old gray projectile,
                        # even where saturating frame addition would change its RGB.
                        first[14, new_x + 2] = (142, 142, 142)
                    expected = second.copy()
                    result = self.wrapper(partial).space_invaders_v2_get_combined_images(
                        first,
                        second,
                    )
                    self.assert_rgb(result, expected.shape)
                    for image in result.values():
                        np.testing.assert_array_equal(image, expected)
                    np.testing.assert_array_equal(second, expected)

    def test_current_object_colors_survive_old_projectiles(self) -> None:
        """Keep newer cannons and shields intact when old projectile pixels overlap them.

        Returns:
            None: Frame combination must preserve current object colors so every gold
                cannon pixel remains recognizable and hidden in the green player's view.
                Stale cannon positions must disappear from the combined full view.
        """
        first = np.zeros((210, 160, 3), dtype=np.uint8)
        second = np.zeros_like(first)
        for position, color in (
            ((190, 31), (50, 132, 50)),
            ((190, 121), (162, 134, 56)),
            ((160, 46), (181, 83, 40)),
        ):
            first[position] = (142, 142, 142)  # Previous-frame projectile.
            second[position] = color
        first[190, 30] = (50, 132, 50)
        first[190, 120] = (162, 134, 56)
        full = self.wrapper(False).space_invaders_v2_get_combined_images(
            first.copy(),
            second.copy(),
        )
        for image in full.values():
            np.testing.assert_array_equal(image, second)
        partial = self.wrapper(True).space_invaders_v2_get_combined_images(
            first.copy(),
            second.copy(),
        )
        self.assertFalse(partial["first_0"][190, 121].any())
        np.testing.assert_array_equal(partial["first_0"][190, 31], second[190, 31])

    def test_entombed_palette_and_frame_order(self) -> None:
        """Preserve Entombed's established player masking in either flicker-frame order.

        Returns:
            None: Palette matching, frame selection, and view isolation are checked.
        """
        first = np.full((210, 160, 3), 20, dtype=np.uint8)
        second = first.copy()
        first[50, 30] = (232, 232, 74)
        second[100, 130] = (197, 124, 238)
        for frame in (first, second):
            frame[10, 30] = frame[198, 30] = (232, 232, 74)
            frame[10, 130] = frame[198, 130] = (197, 124, 238)
        expected = second.copy()
        expected[50, 30] = (232, 232, 74)
        for partial in (False, True):
            for reverse in (False, True):
                with self.subTest(partial=partial, reverse=reverse):
                    frames = (second.copy(), first.copy()) if reverse else (
                        first.copy(),
                        second.copy(),
                    )
                    result = self.wrapper(partial).entombed_cooperative_v3_get_combined_images(
                        *frames
                    )
                    self.assert_rgb(result, first.shape)
                    for agent, hidden in (("first_0", (50, 30)), ("second_0", (100, 130))):
                        agent_expected = expected.copy()
                        if partial:
                            agent_expected[hidden] = (0, 0, 0)
                        np.testing.assert_array_equal(result[agent], agent_expected)

    def test_space_invaders_lives_hud_and_crossing_cannon(self) -> None:
        """Preserve a displayed lives numeral without creating a permanent unmasked rectangle.

        Returns:
            None: The same gold pixels remain when they represent the visible HUD and
                disappear when a gold cannon occupies that area during active play.
                Top scores and bottom status markers remain unchanged in both phases.
        """
        frame = np.zeros((210, 160, 3), dtype=np.uint8)
        frame[185:195, 84:96] = (162, 134, 56)
        frame[10:20, 84:96] = (162, 134, 56)
        frame[196:201, 122:124] = (162, 134, 56)
        frame[185:195, 33:35] = (50, 132, 50)
        for visible in (False, True):
            with self.subTest(lives_visible=visible):
                result = self.wrapper(True).space_invaders_v2_get_combined_images(
                    frame.copy(),
                    frame.copy(),
                    lives_visible=visible,
                )
                expected = frame.copy()
                if not visible:
                    expected[185:195, 84:96] = 0
                np.testing.assert_array_equal(result["first_0"], expected)
                np.testing.assert_array_equal(
                    result["second_0"][185:195, 84:96],
                    frame[185:195, 84:96],
                )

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
