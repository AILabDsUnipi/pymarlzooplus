from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import pygame
from pygame.locals import DOUBLEBUF, HWSURFACE, QUIT, RESIZABLE, VIDEORESIZE

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import load_from_json

if TYPE_CHECKING:
    from pygame import Surface


def run_static_resizeable_window(surface: Surface, fps: int = 30) -> None:
    """window that can be resized and closed using gui

    Args:
        surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
            relative to that surface.
        fps (int): Maximum rendered frames per second. Defaults to ``30``.

    Returns:
        None: No value is returned.
    """
    pygame.init()
    clock = pygame.time.Clock()
    window = pygame.display.set_mode(surface.get_size(), HWSURFACE | DOUBLEBUF | RESIZABLE)
    window.blit(surface, (0, 0))
    pygame.display.flip()
    try:
        while True:
            pygame.event.pump()
            event = pygame.event.wait()
            if event.type == QUIT:
                pygame.display.quit()
                pygame.quit()
            elif event.type == VIDEORESIZE:
                window = pygame.display.set_mode(
                    event.dict["size"], HWSURFACE | DOUBLEBUF | RESIZABLE
                )
                window.blit(pygame.transform.scale(surface, event.dict["size"]), (0, 0))
                pygame.display.flip()
                clock.tick(fps)
    except:
        pygame.display.quit()
        pygame.quit()
        if event.type != QUIT:  # if user meant to quit, error does not matter
            raise


def vstack_surfaces(
    surfaces: Sequence[Surface], background_color: Optional[Tuple[int, ...]] = None
) -> Surface:
    """stack surfaces vertically (on y-axis)
    if surfaces have different width fill the remaining area with background color

    Args:
        surfaces (Sequence[Surface]): Pygame surfaces to arrange or combine in the requested
            order.
        background_color (Optional[Tuple[int, ...]]): RGB or RGBA channel values used for
            pixel matching, replacement, or surface fill. Defaults to ``None``.

    Returns:
        Surface: New or composed Pygame surface containing the requested grid, sprites, or
            HUD content.
    """
    result_width = max(surface.get_width() for surface in surfaces)
    result_height = sum(surface.get_height() for surface in surfaces)
    result_surface = pygame.surface.Surface((result_width, result_height))
    if background_color:
        result_surface.fill(background_color)
    next_surface_y_position = 0
    for surface in surfaces:
        result_surface.blit(surface, (0, next_surface_y_position))
        next_surface_y_position += surface.get_height()
    return result_surface


def scale_surface_by_factor(surface: Surface, scale_by_factor: float) -> Surface:
    """return scaled input surface (with size multiplied by scale_by_factor param)
    scales also content of the surface

    Args:
        surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
            relative to that surface.
        scale_by_factor (float): Geometric size, coordinate, or scale in the coordinate
            system of the current renderer.

    Returns:
        Surface: New or composed Pygame surface containing the requested grid, sprites, or
            HUD content.
    """
    unscaled_size = surface.get_size()
    scaled_size = tuple(int(dim * scale_by_factor) for dim in unscaled_size)
    return pygame.transform.scale(surface, scaled_size)


def blit_on_new_surface_of_size(
    surface: Surface, size: Tuple[int, int], background_color: Optional[Tuple[int, ...]] = None
) -> Surface:
    """blit surface on new surface of given size of surface (with no resize of its content),
    filling not covered parts of result area with background color

    Args:
        surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
            relative to that surface.
        size (Tuple[int, int]): Width and height in pixels of the new destination surface.
        background_color (Optional[Tuple[int, ...]]): RGB or RGBA channel values used for
            pixel matching, replacement, or surface fill. Defaults to ``None``.

    Returns:
        Surface: New or composed Pygame surface containing the requested grid, sprites, or
            HUD content.
    """
    result_surface = pygame.surface.Surface(size)
    if background_color:
        result_surface.fill(background_color)
    result_surface.blit(surface, (0, 0))
    return result_surface


class MultiFramePygameImage:
    """use to read frames of images from overcooked-demo repo easily

    Args:
        img_path (str): Directory or file path used to load or save the requested data.
        frames_path (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.
    """

    def __init__(self, img_path: str, frames_path: str) -> None:
        """Load the sprite sheet and its mapping from frame names to source rectangles.

        Args:
            img_path (str): Directory or file path used to load or save the requested data.
            frames_path (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.

        Returns:
            None: Initializes the instance in place.
        """
        self.image = pygame.image.load(img_path)
        self.frames_rectangles = MultiFramePygameImage.load_frames_rectangles(frames_path)

    def blit_on_surface(
        self,
        surface: Surface,
        top_left_pixel_position: Tuple[int, int],
        frame_name: str,
        **kwargs: Any,
    ) -> None:
        """Copy a named sprite frame to the destination surface at a pixel coordinate.

        Args:
            surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                relative to that surface.
            top_left_pixel_position (Tuple[int, int]): Destination pixel coordinate for the
                surface blit.
            frame_name (str): Sprite-frame or orientation name selecting an image from the
                sprite sheet.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: No value is returned.
        """
        surface.blit(
            self.image, top_left_pixel_position, area=self.frames_rectangles[frame_name], **kwargs
        )

    @staticmethod
    def load_frames_rectangles(json_path: str) -> Dict[str, Any]:
        """Parse either supported sprite-metadata layout into name-to-Rect mappings.

        Scaled, rotated, and trimmed frames are rejected because their coordinate transforms are
        not implemented.

        Args:
            json_path (str): Filesystem path used to load or save the requested configuration,
                model, image, or result data.

        Returns:
            Dict[str, Any]: Parse either supported sprite-metadata layout into name-to-Rect
                mappings.
        """
        frames_json = load_from_json(json_path)

        if "textures" in frames_json.keys():  # check if its format of soups.json
            assert (
                frames_json["textures"][0]["scale"] == 1
            )  # not implemented support for scale here
            frames = frames_json["textures"][0]["frames"]

        else:  # assume its format of objects.json, terrain.json and chefs.json
            frames = []
            for filename, frame_dict in frames_json["frames"].items():
                frame_dict["filename"] = filename
                frames.append(frame_dict)

        result = {}
        for frame_dict in frames:
            assert not frame_dict.get("rotated")  # not implemented support yet
            assert not frame_dict.get("trimmed")  # not implemented support yet
            frame_name = frame_dict["filename"].split(".")[0]
            frame = frame_dict["frame"]
            rect = pygame.Rect(frame["x"], frame["y"], frame["w"], frame["h"])
            result[frame_name] = rect
        return result
