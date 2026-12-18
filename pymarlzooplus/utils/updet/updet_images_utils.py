from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from numpy import ndarray


# One row per detector slot. Repeated names share parameters and carry no slot index.
# Only these four tasks use the cooperative PettingZoo training contract.
VISUAL_ENTITIES: Dict[str, Tuple[str, ...]] = {
    "pistonball_v6": ("own_piston", "neighbor", "neighbor", "ball"),
    "cooperative_pong_v5": ("own_paddle", "partner", "ball"),
    "entombed_cooperative_v3": ("player", "partner") + ("maze_region",) * 12,
    "space_invaders_v2": (
        ("player", "partner", "saucer") + ("shield",) * 3 + ("shot",) * 4 + ("invader",) * 36
    ),
}

Box = Tuple[int, int, int, int]


def _bounds(mask: ndarray) -> List[Box]:
    """Return a single half-open foreground box or an empty list for an invisible sprite."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return []
    cols = np.flatnonzero(mask.any(axis=0))
    return [(int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)]


def _components(mask: ndarray) -> List[Box]:
    """Return eight-connected foreground boxes, largest first if a slot budget is exceeded."""
    from scipy import ndimage

    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    boxes = [(x.start, y.start, x.stop, y.stop) for y, x in ndimage.find_objects(labels)]
    return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


def _pistons(rgb: ndarray) -> Dict[str, List[Box]]:
    """Separate blue stems from the blue ball in Pistonball's three-piston crop.

    Args:
        rgb: The acting piston's unresized local frame. Edge crops include a gray wall.

    Returns:
        Boxes for visible piston heads and the visible portion of the ball.
    """
    height, width = rgb.shape[:2]
    band = width // 3
    blue = (rgb[..., 0] == 65) & (rgb[..., 1] == 159) & (rgb[..., 2] == 221)
    result: Dict[str, List[Box]] = {"own_piston": [], "neighbor": []}
    for i in range(3):
        left, right = i * band, (i + 1) * band
        # A retracted piston shows only the light rim of its 11-pixel head.
        # The blue stem reaches the bottom of the frame at other extensions.
        lane = rgb[:, left:right]
        rim = (lane[..., 0] == 167) & (lane[..., 1] == 186) & (lane[..., 2] == 186)
        heads = np.flatnonzero(rim.sum(axis=1) >= band // 3)
        stem = blue[:, left:right]
        if heads.size:
            head = int(heads[0])
        elif stem[-1].sum() >= band // 3:
            gaps = np.flatnonzero(stem.sum(axis=1) < band // 3)
            head = max(0, int(gaps[-1]) + 1 - 11) if gaps.size else 0
        else:
            continue
        kind = "own_piston" if i == 1 else "neighbor"
        result[kind].append((left, head, right, height))
        stem[head:] = False
    result["ball"] = _bounds(blue)
    return result


def _pong(rgb: ndarray, second: bool) -> Dict[str, List[Box]]:
    """Identify the two edge paddles and the free white ball on the black court.

    Args:
        rgb: Local Pong observation.
        second: Whether this observer controls the right paddle.

    Returns:
        Own and partner paddle boxes and the ball if separately visible.
    """
    result: Dict[str, List[Box]] = {"own_paddle": [], "partner": [], "ball": []}
    for box in _components(rgb[..., 0] > 127):
        left, top, right, bottom = box
        if bottom - top > rgb.shape[0] // 16 and (left == 0 or right == rgb.shape[1]):
            kind = "own_paddle" if (left > 0) == second else "partner"
            result[kind].append(box)
        else:
            result["ball"].append(box)
    return result


def _atari(rgb: ndarray, second: bool, invaders: bool) -> Dict[str, List[Box]]:
    """Detect sprites after the wrapper's frame combination and player masking.

    Args:
        rgb: One agent's final Atari frame. HUD rows are excluded from detection.
        second: Whether this observer controls the second sprite.
        invaders: Select Space Invaders palettes or Entombed's maze.

    Returns:
        Visible boxes in the local view. Maze regions approximate connected parts
        of the scene and make no assumptions about hidden game state.
    """
    first, stop = (20, 195) if invaders else (14, 190)
    colors = ((50, 132, 50), (162, 134, 56)) if invaders else ((197, 124, 238), (232, 232, 74))

    def palette(color: Tuple[int, int, int], top: int = first) -> ndarray:
        """Mask an exact RGB color within the playfield, keeping coordinates frame-relative."""
        mask = (rgb[..., 0] == color[0]) & (rgb[..., 1] == color[1]) & (rgb[..., 2] == color[2])
        mask[:top] = False
        mask[stop:] = False
        if invaders and color == colors[1]:
            # The gold lives glyph spans 12 pixels. A seven-pixel cannon can cross
            # this same rectangle once the HUD clears. Use only visible pixels.
            hud = mask[185:195, 84:96]
            if (hud.sum(axis=1) > 7).any():
                hud[:] = False
        return mask

    player_top = 180 if invaders else 20
    own = palette(colors[int(second)], top=player_top)
    partner = palette(colors[int(not second)], top=player_top)
    result = {"player": _bounds(own), "partner": _bounds(partner)}
    if invaders:
        # Saucers fly above the player playfield and have a unique palette.
        result["saucer"] = _bounds(palette((151, 25, 122), top=0))
        result["invader"] = _components(palette((134, 134, 29)))
        result["shot"] = _components(palette((142, 142, 142)))
        # Shields move across the screen. Group fragments by their horizontal gaps
        # so a damaged shield remains one object even as it crosses a lane boundary.
        shield = palette((181, 83, 40))
        result["shield"] = []
        columns = np.flatnonzero(shield.any(axis=0))
        if columns.size:
            for group in np.split(columns, np.flatnonzero(np.diff(columns) > 8) + 1):
                left, right = int(group[0]), int(group[-1]) + 1
                rows = np.flatnonzero(shield[:, left:right].any(axis=1))
                result["shield"].append((left, int(rows[0]), right, int(rows[-1]) + 1))
    else:
        maze = (rgb != 0).any(axis=2) & ~own & ~partner
        maze[:first] = False
        maze[stop:] = False
        result["maze_region"] = _components(maze)
    return result


def local_boxes(key: str, agents: Sequence[str], observations: Dict[str, ndarray]) -> ndarray:
    """Extract compact visual tokens before the local RGB image is encoded or discarded.

    Args:
        key: Fully cooperative PettingZoo task ID.
        agents: Fixed possible-agent order used by actions, observations and replay.
        observations: Current local frames, potentially missing departed agents.

    Returns:
        Uint8 array (agents, slots, 5) containing normalized x, y, width, height and
        a presence byte. An absent record is all zeros. No frame or simulator reference
        is retained, and no detector can read a different observer's pixels.
    """
    kinds = VISUAL_ENTITIES[key]
    result = np.zeros((len(agents), len(kinds), 5), dtype=np.uint8)
    for index, name in enumerate(agents):
        if name not in observations:
            continue
        rgb = observations[name]
        height, width = rgb.shape[:2]
        if key == "pistonball_v6":
            detected = _pistons(rgb)
        elif key == "cooperative_pong_v5":
            detected = _pong(rgb, name == "paddle_1")
        else:
            detected = _atari(rgb, name == "second_0", key == "space_invaders_v2")

        used: Dict[str, int] = {}
        for slot, kind in enumerate(kinds):
            count = used.get(kind, 0)
            if count >= len(detected[kind]):
                continue
            x, y, right, bottom = detected[kind][count]
            result[index, slot] = (
                round(255 * x / width),
                round(255 * y / height),
                max(1, round(255 * (right - x) / width)),
                max(1, round(255 * (bottom - y) / height)),
                255,
            )
            used[kind] = count + 1
    return result
