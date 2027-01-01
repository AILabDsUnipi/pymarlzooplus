from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import List, NamedTuple, Tuple

from pymarlzooplus.utils.environments.task_settings import (
    mpe_scenario,
    warehouse_observation_options,
)


class Entity(NamedTuple):
    """Describe one token using offsets in the acting agent's observation only.

    Attributes:
        kind: Semantic type shared by interchangeable entities.
        fields: Ordered local indices. The row width itself selects constant zero.
        visibility: Presence rule evaluated before adding spatial information.
        offset: Relative (column, row) for a cell in a local sensor grid.
    """

    kind: str
    fields: Tuple[int, ...] = ()
    visibility: str = "always"
    offset: Tuple[int, int] = (0, 0)


Layout = List[Entity]


def _span(start: int, count: int) -> Tuple[int, ...]:
    """Return consecutive local feature indices starting at start, spanning count values."""
    return tuple(range(start, start + count))


def _foraging(width: int, agents: int, foods: int) -> Layout:
    """Read LBF v2/v3 food triples followed by self and visible player records.

    Args:
        width: Local vector width, including unused observation slots.
        agents: Player capacity.
        foods: Number of food slots reserved by the simulator, including
            slots for unplaced, collected and out-of-sight items.

    Returns:
        Self first, then other players and foods. Both coordinates of an absent
        record are -1. Player levels are optional in the simulator.

    Raises:
        ValueError: The remaining fields cannot encode one record per player.
    """
    start = foods * 3
    size, remainder = divmod(width - start, agents)
    if remainder or size not in (2, 3):
        raise ValueError(f"Invalid Foraging width {width} for {foods} foods and {agents} players")
    result = [Entity("self", _span(start, size))]
    for i in range(1, agents):
        result.append(Entity("player", _span(start + i * size, size), "position"))
    for i in range(foods):
        result.append(Entity("food", _span(i * 3, 3), "position"))
    return result


def _warehouse(width: int, radius: int, bits: int) -> Layout:
    """Separate robots and shelves, including a shelf underneath the observer.

    Args:
        width: Vector width. The coordinate and carrying prefix differs across versions.
        radius: Number of sensor cells either side of the robot.
        bits: Message features per robot.

    Returns:
        Robot state and distinct records for each potentially occupied sensor cell.
    """
    side = 2 * radius + 1
    stride = 7 + bits
    start = width - side * side * stride
    if start < 8:
        raise ValueError(f"Invalid warehouse width {width} for {side}x{side} sensors")
    # The central robot's heading duplicates the prefix, but its message is local input.
    center = start + (side * side // 2) * stride
    result = [Entity("self", _span(0, start) + _span(center + 5, bits))]
    for i in range(side * side):
        offset = (i % side - radius, i // side - radius)
        base = start + stride * i
        if offset != (0, 0):
            result.append(Entity("robot", _span(base, 5 + bits), "present", offset))
        result.append(Entity("shelf", _span(base + 5 + bits, 2), "present", offset))
    return result


def _spatial(width: int, side: int, channels: int, prefix: int = 0) -> Layout:
    """Tokenize a flattened channel-first crop in its observer's coordinate frame.

    Args:
        width: Actual Gymma row length after flattening the native space.
        side: Odd number of rows and columns around the observer.
        channels: Number of planes, in the simulator's order.
        prefix: Leading robot features from RWARE's image dictionary, if any.

    Returns:
        The central patch as self, then surrounding patches in row-major order.
        Offsets are (column, row) in cells relative to the observer. RWARE
        may already have rotated the crop, so no heading transform is applied.

    Raises:
        ValueError: The configured crop does not match the flattened observation.
    """
    if side < 1 or side % 2 == 0 or channels < 1 or width != prefix + channels * side**2:
        raise ValueError(
            f"Invalid spatial width {width} for {prefix} features and "
            f"{channels} layers of {side}x{side} cells"
        )

    # A token per cell gives a fourth-power attention cost in the side
    # length. Use the smallest odd patch side that fits at most 7x7 tokens.
    # Odd sizes put the observer at the exact center of its patch. For a
    # 3x3 through 7x7 view this is simply one token per cell. Larger crops
    # keep every value in a distinct projection column, without averaging.
    patch = (side + 6) // 7
    if patch % 2 == 0:
        patch += 1
    radius = side // 2
    half = patch // 2
    reach = (radius + half) // patch
    centers = range(-reach * patch, reach * patch + 1, patch)
    result: Layout = []
    for dy in centers:
        for dx in centers:
            # Compile the gather once. VectorTokens appends a constant zero
            # at index width. Use it for partial edge patches so every patch
            # has identical channel and within-patch positions on the device.
            fields = tuple(
                prefix + layer * side**2 + row * side + col
                if 0 <= row < side and 0 <= col < side
                else width
                for layer in range(channels)
                for row in range(radius + dy - half, radius + dy + half + 1)
                for col in range(radius + dx - half, radius + dx + half + 1)
            )
            if dx == dy == 0:
                # The center can also contain a shelf. Keep all layers and
                # append the private features after the shared spatial fields.
                result.insert(0, Entity("self", fields + _span(0, prefix)))
            else:
                # Accessible empty cells carry a nonzero access flag. Only
                # patches with no observed signal at all are masked out.
                kind = "cell" if patch == 1 else "patch"
                result.append(Entity(kind, fields, "nonempty", (dx, dy)))
    return result


def _pressure_plate(width: int) -> Layout:
    """Decode four row-major sensor planes and the observer's absolute coordinates.

    Args:
        width: Four equal square grids followed by x and y.

    Returns:
        Self and one token per occupied cell, retaining all overlapping layers.
    """
    cells = (width - 2) // 4
    side = math.isqrt(cells)
    if side % 2 != 1 or 4 * side * side + 2 != width:
        raise ValueError(f"Invalid PressurePlate sensor width {width}")
    # The observer always occupies the middle cell. Fold any plate, door or goal
    # under it into self so the observer cannot also appear as a second agent.
    center = cells // 2
    underfoot = tuple(layer * cells + center for layer in (1, 2, 3))
    result = [Entity("self", (width - 2, width - 1) + underfoot)]
    for i in range(cells):
        if i == center:
            continue
        offset = (i % side - side // 2, i // side - side // 2)
        # Agents, plates, doors and goals can coincide.
        fields = tuple(layer * cells + i for layer in range(4))
        result.append(Entity("cell", fields, "nonempty", offset))
    return result


def _kitchen(width: int) -> Layout:
    """Read Overcooked's two local chef descriptions and final relative/absolute positions.

    Args:
        width: Size of the featurized two-player observation.

    Returns:
        Chef records, nearest objects and pot records in each chef's reference frame.
        Held objects are already encoded in the chef's inventory. Soup counts stay
        available even when a held soup has zero displacement.
    """
    pots, remainder = divmod(width - 56, 20)
    if remainder or pots < 0:
        raise ValueError(f"Invalid Overcooked width {width}")
    stride = 26 + 10 * pots
    result = []
    for owner, start, pos in (("self", 0, width - 2), ("partner", stride, width - 4)):
        # Orientation, held item, four adjacent walls, then absolute or relative position.
        chef = _span(start, 8) + _span(start + stride - 4, 4) + _span(pos, 2)
        result.append(Entity(owner, chef))
        cursor = start + 8
        for item in ("onion", "tomato", "dish", "soup", "serving", "counter"):
            size = 4 if item == "soup" else 2
            result.append(Entity(f"{owner}_{item}", _span(cursor, size), "nonempty"))
            cursor += size
        for _ in range(pots):
            result.append(Entity(f"{owner}_pot", _span(cursor, 10), "present"))
            cursor += 10
    return result


def _pursuit(observer: int, world_comm: bool) -> Layout:
    """Pair other agents' positions and prey velocities in MPE's skip-self order.

    Args:
        observer: Role index in the fixed predator-first agent order.
        world_comm: Use WorldComm's food, forests, occlusion and leader broadcast.

    Returns:
        The observer's own motion and role, scenery and observed agents. WorldComm
        places forest flags before the velocities for prey and after them for predators.
    """
    predators, agents = (4, 6) if world_comm else (3, 4)
    predator = observer < predators
    role = "predator" if predator else "prey"
    if world_comm and observer == 0:
        role = "leader"
    result = [Entity(role, _span(0, 4)), Entity("obstacle", (4, 5))]
    if world_comm:
        flags = 28 if predator else 24
        result.extend(
            [
                Entity("food", (6, 7)),
                Entity("food", (8, 9)),
                Entity("forest", (10, 11, flags)),
                Entity("forest", (12, 13, flags + 1)),
            ]
        )
        if predator:
            result.append(Entity("broadcast", _span(30, 4)))
        position = 14
        velocity = 24 if predator else 26
    else:
        result.append(Entity("obstacle", (6, 7)))
        position, velocity = 8, 14

    for other in range(agents):
        if other == observer:
            continue
        fields = _span(position, 2)
        position += 2
        kind = "predator"
        if other >= predators:
            kind = "prey"
            fields += _span(velocity, 2)
            velocity += 2
        elif world_comm and other == 0:
            kind = "leader"
        # WorldComm masks both position and velocity in a different forest.
        rule = "nonempty" if world_comm and observer != 0 else "always"
        result.append(Entity("other_" + kind, fields, rule))
    return result


def _particles(task: str, agents: int, observer: int, *, landmark_ids: bool) -> Layout:
    """Describe the real fields of an MPE role, ignoring Gymma's right padding.

    Args:
        task: Effective scenario module name after any factory override.
        agents: Total number of particles controlled by the policy.
        observer: Index selecting the local observation format, never another row.
        landmark_ids: Give each ClimbingSpread landmark its own learnable type.

    Returns:
        A self query followed by landmarks, messages, goals and visible agents.
        Named colors or roles retain their identity where the task depends on it.
    """
    if task == "simple":
        return [Entity("self", (0, 1)), Entity("landmark", (2, 3))]

    if task in ("simple_spread", "simple_doublespread", "climbing_spread"):
        count = {"simple_spread": agents, "simple_doublespread": 2, "climbing_spread": 3}[task]
        result = [Entity("self", _span(0, 4))]
        # Attention on the self token is invariant to permutations of landmarks
        # with a shared type. ClimbingSpread assigns different payoffs by slot.
        # Encode that slot without giving the model the payoff or changing replay.
        distinct = task == "climbing_spread" and landmark_ids
        for i in range(count):
            kind = f"landmark_{i}" if distinct else "landmark"
            result.append(Entity(kind, _span(4 + 2 * i, 2)))
        start = 4 + 2 * count
        for i in range(agents - 1):
            fields = _span(start + 2 * i, 2)
            if task != "simple_doublespread":
                fields += _span(start + 2 * (agents - 1 + i), 2)
            result.append(Entity("teammate", fields))
        return result

    if task in ("simple_speaker_listener", "simple_reference"):
        if task == "simple_speaker_listener" and observer == 0:
            return [Entity("speaker"), Entity("goal", (0, 1, 2))]
        result = [Entity("listener", (0, 1))]
        for i in range(3):
            result.append(Entity(f"landmark_{i}", _span(2 + 2 * i, 2)))
        if task == "simple_reference":
            result.extend([Entity("goal", _span(8, 3)), Entity("message", _span(11, 10))])
        else:
            result.append(Entity("message", _span(8, 3)))
        return result

    if task == "multi_speaker_listener":
        if observer < agents // 2:
            return [Entity("listener", _span(9, 4)), Entity("speaker_link", _span(0, 9))]
        return [
            Entity("speaker", _span(0, 4)),
            Entity("goal_a", (4, 5)),
            Entity("goal_b", (6, 7)),
        ]

    if task == "simple_crypto":
        if observer == 0:
            return [Entity("adversary"), Entity("message", _span(0, 4))]
        if observer == 1:
            return [Entity("listener", _span(0, 4)), Entity("message", _span(4, 4))]
        return [Entity("speaker", _span(4, 4)), Entity("goal", _span(0, 4))]

    if task == "simple_adversary":
        start = 0 if observer == 0 else 2
        result = [Entity("adversary")] if observer == 0 else [Entity("self", (0, 1))]
        result.extend(Entity("landmark", _span(start + 2 * i, 2)) for i in range(2))
        second = "opponent" if observer == 0 else "teammate"
        result.append(Entity("opponent", _span(start + 4, 2)))
        result.append(Entity(second, _span(start + 6, 2)))
        return result

    if task == "simple_push":
        if observer == 0:
            return [
                Entity("adversary", (0, 1)),
                Entity("landmark", (2, 3)),
                Entity("landmark", (4, 5)),
                Entity("opponent", (6, 7)),
            ]
        return [
            Entity("self", (0, 1, 4, 5, 6)),
            Entity("goal", (2, 3)),
            Entity("landmark", (7, 8, 11, 12, 13)),
            Entity("landmark", (9, 10, 14, 15, 16)),
            Entity("opponent", (17, 18)),
        ]

    if task in (
        "simple_tag",
        "sparse_predator_prey",
        "cooperative_predator_prey",
        "simple_world_comm",
    ):
        # A scripted prey still contributes its position and velocity to
        # each predator's observation, even though it has no policy row.
        return _pursuit(observer, task == "simple_world_comm")
    raise ValueError(f"Unknown MPE observation layout {task}")


def vector_layouts(args: SimpleNamespace, width: int) -> List[Layout]:
    """Build observation layouts once, before allocating the policy's parameters.

    Args:
        args: Configured environment, scenario options and real agent count.
        width: Width after Gymma's padding of unequal observation spaces.

    Returns:
        One layout per local role, or an empty list for images and custom environments
        which supply an opaque observation. Every declared layout starts with self.

    Raises:
        ValueError: A known scenario and the observed feature dimensions disagree.
    """
    agents = args.n_agents
    options = args.env_args
    if args.env == "gymma":
        family, task = options["key"].split(":", 1)
        sight = re.search(r"-(\d+)s-", task)
        grid = options.get("grid_observation", task.startswith("Foraging-grid-"))
        if family == "lbforaging" and grid:
            # Player, food and accessibility planes can have exactly the
            # same width as food/player triples. Select by mode before width.
            side = math.isqrt(width // 3)
            if "sight" in options:
                side = 2 * options["sight"] + 1
            elif sight:
                side = 2 * int(sight.group(1)) + 1
            layout = _spatial(width, side, 3)
        elif family == "lbforaging":
            # Gymnasium applies explicit kwargs after the task's registered
            # defaults. The simulator always writes three fields per food
            # slot, even on an incomplete native draw. Using the ID alone
            # can silently move self into a teammate's slot. A width of 12
            # fits one food and three player triples just as well as two
            # foods and three player pairs without levels.
            if "max_num_food" in options:
                foods = options["max_num_food"]
            else:
                match = re.search(r"-(\d+)f-", task)
                if not match:
                    raise ValueError(f"Missing food count in {task}")
                foods = int(match.group(1))
            layout = _foraging(width, agents, foods)
        elif family == "rware":
            # Both versions' extended registrations encode the sensor radius
            # in the task ID (e.g. rware-2s-tiny-8h-2ag-easy-v2). Gymnasium
            # applies explicit overrides after the registered defaults. A
            # fixed radius of one would silently fold the extra sensor cells
            # into the variable-width self record and shift every local offset.
            radius = options.get("sensor_range", int(sight.group(1)) if sight else 1)
            view = warehouse_observation_options(task, options)
            kind = view.get("observation_type")
            if kind in ("IMAGE", "IMAGE_DICT"):
                # Gymnasium sorts Dict keys, so features precede the image.
                # V1 has two carrying categories, v2 has a single flag.
                prefix = (7 if task.endswith("-v1") else 6) if kind == "IMAGE_DICT" else 0
                channels = len(view["image_observation_layers"])
                layout = _spatial(width, 2 * radius + 1, channels, prefix)
            else:
                layout = _warehouse(width, radius, options.get("msg_bits", 0))
        elif family == "mpe" or family.endswith(".mpe"):
            # Scenario overrides may replace all roles and observation fields
            # while leaving the registered task ID unchanged.
            name = mpe_scenario(options["key"], options)
            if name is None:
                raise ValueError(f"Unknown MPE observation layout {task}")
            layouts = [
                _particles(name, agents, i, landmark_ids=args.climbing_spread_landmark_ids)
                for i in range(agents)
            ]
            required = max(index for row in layouts for token in row for index in token.fields) + 1
            if required != width:
                raise ValueError(f"{name} requires {required} features, received {width}")
            return layouts
        else:
            raise ValueError(f"Unknown Gymma observation layout {family}")
    elif args.env == "overcooked":
        layout = _kitchen(width)
    elif args.env == "pressureplate":
        layout = _pressure_plate(width)
    elif args.env == "capturetarget":
        size = width // 2
        rule = "nonempty" if options["obs_one_hot"] else "position"
        layout = [Entity("self", _span(0, size)), Entity("target", _span(size, size), rule)]
    elif args.env == "boxpushing":
        # A single front cell can contain both a teammate and a box.
        layout = [
            Entity("self", (2,)),
            Entity("small_box", (0,), "present"),
            Entity("large_box", (1,), "present"),
            Entity("wall", (3,), "present"),
            Entity("teammate", (4,), "present"),
        ]
    else:
        return []
    return [layout] * agents
