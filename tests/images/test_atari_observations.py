from __future__ import annotations

import json
import os
import unittest
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest import mock

import numpy as np
from numpy import ndarray
from pettingzoo import ParallelEnv
from PIL import Image

from pymarlzooplus.envs.pettingzoo_wrapper import ObservationPZ, _PettingZooWrapper
from pymarlzooplus.utils.environments.env_utils import pettingzoo_make


Color = Tuple[int, int, int]
PALETTES: Dict[str, Tuple[Color, Color]] = {
    "entombed_cooperative_v3": ((232, 232, 74), (197, 124, 238)),
    "space_invaders_v2": ((50, 132, 50), (162, 134, 56)),
}
AGENTS = ("first_0", "second_0")


def artifact_directory() -> Path:
    """Create the configured directory for measured values and unmodified RGB frames.

    Returns:
        Path: Directory receiving reproducible audit evidence from the real emulator.
    """
    directory = Path(os.environ.get("PYMARL_COMPAT_ARTIFACTS", "compatibility-artifacts"))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_rgb(name: str, pixels: ndarray) -> None:
    """Save an actual source or agent observation without palette conversion.

    Args:
        name: Artifact filename stem identifying game, agent, and rollout step.
        pixels: uint8 RGB image in HWC layout, before or after actual preprocessing.

    Returns:
        None: Writes a lossless PNG whose values can be inspected independently.
    """
    Image.fromarray(pixels).save(artifact_directory() / (name + ".png"))


def color_mask(
    frame: ndarray,
    color: Color,
    game: str,
    sprite_only: bool = True,
    lives_visible: bool = False,
) -> ndarray:
    """Locate palette pixels while optionally excluding the game's HUD and scenery.

    Args:
        frame: Emulator RGB image with shape (210, 160, 3) and dtype uint8.
        color: Candidate RGB value, without assuming which controller owns it.
        game: Game whose player region is being inspected.
        sprite_only: Restrict Space Invaders to the cannon rows and Entombed to the
            maze. The short movement trials remain within these screen regions.
        lives_visible: Exclude the overlapping lives numeral only while the ROM draws it.

    Returns:
        ndarray: Boolean (height, width) mask. HUD colors cannot establish identity.
    """
    mask = np.all(frame == color, axis=-1)
    if sprite_only:
        first, stop = (180, 195) if game == "space_invaders_v2" else (20, 190)
        mask[:first] = False
        mask[stop:] = False
        if game == "space_invaders_v2" and lives_visible:
            mask[185:195, 84:96] = False
    return mask


def centroid(
    frames: List[ndarray],
    color: Color,
    game: str,
    lives_visible: bool = False,
) -> Optional[ndarray]:
    """Measure a sprite across a short frame window to tolerate hardware flickering.

    Args:
        frames: Consecutive raw emulator frames from one deterministic rollout.
        color: Candidate sprite palette value; player identity is measured separately.
        game: Game selecting the region that excludes the HUD.
        lives_visible: Whether the temporary lives numeral must be excluded from this window.

    Returns:
        Optional[ndarray]: Mean (y, x) coordinates of visible candidate pixels, or None
            when the candidate sprite is absent from the entire window.
    """
    mask = np.logical_or.reduce(
        [color_mask(frame, color, game, lives_visible=lives_visible) for frame in frames]
    )
    points = np.argwhere(mask)
    return points.mean(axis=0) if len(points) else None


def hud_mask(frame: ndarray, game: str, lives_visible: bool) -> ndarray:
    """Identify the visible HUD independently of the production palette-masking helper.

    Args:
        frame: Native HWC RGB frame whose first two dimensions define the boolean mask.
        game: Selected ROM layout, with status bands around its playfield.
        lives_visible: Emulator visibility flag for the temporary Space Invaders numeral.

    Returns:
        ndarray: (height, width) mask covering status bands and the displayed lives box.
    """
    mask = np.ones(frame.shape[:2], dtype=bool)
    first, stop = (20, 195) if game == "space_invaders_v2" else (14, 190)
    mask[first:stop] = False
    if game == "space_invaders_v2" and lives_visible:
        mask[185:195, 84:96] = True
    return mask


def movement_trial(
    env: ParallelEnv,
    game: str,
    seed: int,
    agent: Optional[str],
    action: int,
) -> List[ndarray]:
    """Replay a fixed start with exactly one controller changed from the NOOP baseline.

    Args:
        env: Real Atari parallel environment, reused and reseeded between trials.
        game: Game selecting the identical startup sequence used by all interventions.
        seed: Shared seed for baseline and intervention, isolating the action effect.
        agent: Controller to move, or None for the baseline with both players idle.
        action: ALE action value, resolved through the environment's minimal action map.

    Returns:
        List[ndarray]: Last four raw RGB frames after startup and twenty-four intervention
            steps. Repeated HUD pixels do not contribute to movement.
    """
    env.reset(seed=seed)
    action_map = {int(value): index for index, value in enumerate(env.unwrapped.action_mapping)}
    frames = []
    warmup = 120 if game == "space_invaders_v2" else 16
    for step in range(warmup + 24):
        actions = {name: action_map[0] for name in env.agents}
        # Both counterfactual runs receive identical startup input. Space Invaders
        # must leave its opening pause before motion can identify a controller.
        if game == "space_invaders_v2" and step < 2:
            actions = {name: action_map[1] for name in env.agents}
        if agent is not None and step >= warmup:
            actions[agent] = action_map[action]
        observations, _, terminated, truncated, _ = env.step(actions)
        if any(terminated.values()) or any(truncated.values()):
            raise AssertionError("Movement trial ended before its controlled comparison")
        frames.append(next(iter(observations.values())).copy())
    return frames[-4:]


def identify_players(game: str, report: Dict[str, Any]) -> Dict[str, Color]:
    """Infer controller-to-color assignments from independent, reproducible movement.

    Args:
        game: Atari game to initialize with the production factory and default settings.
        report: JSON-compatible diagnostic fields updated with displacement measurements.

    Returns:
        Dict[str, Color]: A one-to-one mapping established by moving each agent alone.

    Raises:
        AssertionError: No trial moves exactly one candidate sprite, or the two agents
            appear to control the same palette. Labels in production are never the oracle.
    """
    env = pettingzoo_make(game, {"render_mode": "rgb_array", "max_cycles": 1000})
    if env is None:
        raise AssertionError("Atari factory did not return an environment")
    identities: Dict[str, Color] = {}
    measurements = []
    report["movement_trials"] = measurements
    try:
        available = {int(value) for value in env.unwrapped.action_mapping}
        report["action_mapping"] = [int(value) for value in env.unwrapped.action_mapping]
        for agent in AGENTS:
            for seed in (2024, 7):
                baseline = movement_trial(env, game, seed, None, 0)
                for action in (3, 4, 2, 5):  # ALE right, left, up, down; not API indices.
                    if action not in available:
                        continue
                    moved = movement_trial(env, game, seed, agent, action)
                    if seed == 2024 and action == 3:
                        save_rgb(f"{game}-{agent}-baseline-last", baseline[-1])
                        save_rgb(f"{game}-{agent}-controlled-last", moved[-1])
                    distances = []
                    for color in PALETTES[game]:
                        before = centroid(baseline, color, game)
                        after = centroid(moved, color, game)
                        distances.append(
                            None if before is None or after is None
                            else float(np.linalg.norm(after - before))
                        )
                    measurements.append(
                        {
                            "agent": agent,
                            "seed": seed,
                            "ale_action": action,
                            "displacements_in_palette_order": distances,
                        }
                    )
                    if any(value is None for value in distances):
                        continue
                    winner = int(np.argmax(distances))
                    # The other player must remain stationary relative to the same
                    # baseline, separating control from scrolling or animation.
                    if distances[winner] > 2.0 and distances[1 - winner] < 0.5:
                        identities[agent] = PALETTES[game][winner]
                        for index, frame in enumerate(moved):
                            save_rgb(f"{game}-{agent}-controlled-{index}", frame)
                        for index, frame in enumerate(baseline):
                            save_rgb(f"{game}-{agent}-baseline-{index}", frame)
                        break
                if agent in identities:
                    break
        report["controller_colors"] = identities
        if len(identities) != 2 or len(set(identities.values())) != 2:
            raise AssertionError("Controller identities could not be established: " + str(report))
        return identities
    finally:
        env.close()


@dataclass
class FrameTrace:
    """Own copied source frames and pre-encoder agent views for one real wrapper call.

    Attributes:
        sources: Raw images captured before the production combination can mutate them.
        agents: Actual agent-keyed images delivered to the real image encoder.
        lives_visible: HUD visibility flags paired with source images for Space Invaders.
    """

    sources: List[ndarray] = field(default_factory=list)
    agents: Dict[str, ndarray] = field(default_factory=dict)
    lives_visible: List[bool] = field(default_factory=list)


@contextmanager
def trace_frames(env: _PettingZooWrapper) -> Iterator[FrameTrace]:
    """Observe real reset/step/preprocessing calls without replacing their behavior.

    Args:
        env: Raw-image production wrapper whose outputs are being audited.

    Yields:
        FrameTrace: Independent snapshots; patched methods always call their originals
            and are restored on exit, including when a semantic assertion fails.
    """
    trace = FrameTrace()
    reset, step, encode = env.original_env.reset, env.original_env.step, env._env.observation

    def record_reset(*args: Any, **kwargs: Any) -> Any:
        """Delegate reset and snapshot its raw RGB observations.

        Args:
            *args: Positional reset options accepted by the selected backend.
            **kwargs: Seed and other reset options, forwarded without modification.

        Returns:
            Any: The original observation/info tuple, including backend-specific info.
        """
        result = reset(*args, **kwargs)
        trace.sources.append(next(iter(result[0].values())).copy())
        trace.lives_visible.append(
            bool(env.original_env.unwrapped.ale.getRAM()[120])
            if env.key == "space_invaders_v2" else False
        )
        return result

    def record_step(*args: Any, **kwargs: Any) -> Any:
        """Delegate a transition and snapshot its raw RGB observations.

        Args:
            *args: Original agent-keyed actions passed to the backend.
            **kwargs: Any backend transition options, forwarded without modification.

        Returns:
            Any: Original observations, rewards, terminations, truncations, and infos.
        """
        result = step(*args, **kwargs)
        trace.sources.append(next(iter(result[0].values())).copy())
        trace.lives_visible.append(
            bool(env.original_env.unwrapped.ale.getRAM()[120])
            if env.key == "space_invaders_v2" else False
        )
        return result

    def record_observations(images: Dict[str, ndarray]) -> Tuple[ndarray, ...]:
        """Observe the encoder boundary while preserving real preprocessing.

        Args:
            images: Agent-keyed uint8 HWC images produced by the timing adapter.

        Returns:
            Tuple[ndarray, ...]: Actual uint8 CHW observations in the same agent order.
        """
        trace.agents = {agent: frame.copy() for agent, frame in images.items()}
        return encode(images)

    with mock.patch.object(env.original_env, "reset", side_effect=record_reset):
        with mock.patch.object(env.original_env, "step", side_effect=record_step):
            with mock.patch.object(env._env, "observation", side_effect=record_observations):
                yield trace


def prepare_firing_trial(env: _PettingZooWrapper) -> Dict[int, int]:
    """Set up the same playable position for wrapper and native firing trials.

    Args:
        env: Real production wrapper with the minimal or full action set.

    Returns:
        Dict[int, int]: ALE commands mapped to the selected PettingZoo action indices.
    """
    env.reset(seed=2024)
    mapping = {
        int(value): index for index, value in enumerate(env.original_env.unwrapped.action_mapping)
    }
    idle = [mapping[0]] * 2
    # Start the game, wait out the opening pause, then move both cannons one
    # pixel inward so either direction is possible and the shots clear the shields.
    env.step([mapping[1]] * 2)
    for _ in range(78):
        env.step(idle)
    env.step([mapping[3], mapping[4]])
    return mapping


def firing_trial(env: _PettingZooWrapper, commands: Tuple[int, int]) -> List[ndarray]:
    """Replay a joint Space Invaders action from a fixed, playable position.

    Args:
        env: Real production wrapper with the minimal or full action set.
        commands: ALE commands for the first and second controllers, respectively.

    Returns:
        List[ndarray]: Six raw RGB frames spanning the joint action and two idle steps.

    Raises:
        AssertionError: The game ends before the comparison is complete.
    """
    mapping = prepare_firing_trial(env)
    idle = [mapping[0]] * 2
    joint = [mapping[code] for code in commands]
    with trace_frames(env) as trace:
        for actions in (joint, idle, idle):
            _, done, _ = env.step(actions)
            if done:
                raise AssertionError("Space Invaders ended during the firing trial")
    return trace.sources


class TestAtariObservations(unittest.TestCase):
    """Validate observation meaning against actual controlled Atari trajectories.

    Player labels come from movement, not comments or duplicated implementation.
    Lossless artifacts distinguish raw screens, combined images, masked agent views,
    and the final resized observations delivered to the training framework.
    """

    def test_space_invaders_combined_actions_fire_while_moving(self) -> None:
        """Compare real movement and projectile trajectories with matched controls.

        Returns:
            None: For each controller and direction, adding FIRE must preserve
            displacement and launch a projectile from the moved cannon. Joint
            fire requests must match the frames from native simultaneous inputs.
        """
        game = "space_invaders_v2"
        for full in (False, True):
            env = _PettingZooWrapper(
                key=game,
                seed=2024,
                time_limit=256,
                render_mode="rgb_array",
                trainable_cnn=True,
                centralized_image_encoding=False,
                image_encoder_use_cuda=False,
                kwargs={"full_action_space": full},
            )
            self.addCleanup(env.close)
            idle = firing_trial(env, (0, 0))
            for player, color in enumerate(PALETTES[game]):
                for move, combined, delta in ((3, 11, 1), (4, 12, -1)):
                    with self.subTest(full=full, player=player, command=combined):
                        motion = firing_trial(env, (move, 0) if player == 0 else (0, move))
                        pair = (combined, 0) if player == 0 else (0, combined)
                        firing = firing_trial(env, pair)
                        centers = [
                            centroid(frames[-2:], color, game)
                            for frames in (idle, motion, firing)
                        ]
                        for center in centers:
                            self.assertIsNotNone(center, "Missing cannon in firing trial")
                        x = centers[0][1] + delta
                        self.assertEqual(centers[1][1], x)
                        self.assertEqual(centers[2][1], x)

                        # The ROM draws the shot on alternate frames. Subtract the
                        # movement-only run to isolate it from other gray sprites.
                        rows = []
                        for index in (1, 3, 5):
                            frame = firing[index][160:180]
                            changed = np.any(frame != motion[index][160:180], axis=-1)
                            shot = np.all(frame == (142, 142, 142), axis=-1)
                            y, columns = np.nonzero(changed & shot)
                            self.assertGreater(y.size, 0, "No projectile after combined action")
                            self.assertTrue(np.all(columns == x + 1))
                            rows.append(y.min())
                        self.assertTrue(rows[0] > rows[1] > rows[2], rows)

            with self.subTest(full=full, players="both"):
                # The ROM can draw only one shot even with both buttons down.
                # Replay the same move, simultaneous FIRE and four idle frames
                # directly in PettingZoo so the ROM determines the outcome.
                joint = firing_trial(env, (11, 12))
                mapping = prepare_firing_trial(env)
                commands = [(3, 4), (1, 1)] + [(0, 0)] * 4
                self.assertEqual(len(joint), len(commands))
                for actual, pair in zip(joint, commands):
                    actions = {agent: mapping[code] for agent, code in zip(AGENTS, pair)}
                    expected, _, _, _, _ = env.original_env.step(actions)
                    np.testing.assert_array_equal(actual, expected[AGENTS[0]])

    def test_controlled_players_and_actual_observations(self) -> None:
        """Check ownership, hidden teammates, temporal positions, and intact HUD pixels.

        Returns:
            None: Every short controlled rollout must retain the acting player's sprite,
                remove the teammate's palette, and preserve the other combined pixels.
        """
        report: Dict[str, Any] = {}
        for game in PALETTES:
            with self.subTest(game=game):
                details: Dict[str, Any] = {"palette_order": PALETTES[game]}
                report[game] = details
                try:
                    identities = identify_players(game, details)
                    self.check_wrapper_views(game, identities, details)
                finally:
                    (artifact_directory() / "observation-semantics.json").write_text(
                        json.dumps(report, indent=2),
                        encoding="utf-8",
                    )

    def check_wrapper_views(
        self,
        game: str,
        identities: Dict[str, Color],
        report: Dict[str, Any],
    ) -> None:
        """Compare paired full/partial environments following identical action sequences.

        Args:
            game: Game used by both wrappers with the same seed and timing adapter.
            identities: Controller colors measured by moving one player at a time.
            report: Heterogeneous JSON fields receiving violations and removed HUD counts.

        Returns:
            None: Raw and processed observations are recorded; assertions collect all
                semantic mismatches before failing so both games can be inspected.
        """
        wrappers = []
        violations = []
        removed_hud: Dict[str, int] = {agent: 0 for agent in AGENTS}
        observations: Dict[str, List[Dict[str, Any]]] = {agent: [] for agent in AGENTS}
        report["violations"] = violations
        report["maximum_removed_hud_pixels"] = removed_hud
        report["observed_player_pixels"] = observations
        crossed_lives_region = False
        try:
            for partial in (False, True):
                wrappers.append(
                    _PettingZooWrapper(
                        key=game,
                        seed=2024,
                        time_limit=512,
                        render_mode="rgb_array",
                        partial_observation=partial,
                        trainable_cnn=True,
                        centralized_image_encoding=False,
                        collect_entities=True,
                    )
                )
            full, partial = wrappers
            mapping = {
                int(value): index
                for index, value in enumerate(full.original_env.unwrapped.action_mapping)
            }
            with trace_frames(full) as full_trace:
                with trace_frames(partial) as partial_trace:
                    full_obs, _ = full.reset()
                    partial_obs, _ = partial.reset()
                    reset_hud = hud_mask(
                        full_trace.agents[AGENTS[0]],
                        game,
                        full_trace.lives_visible[-1],
                    )
                    for agent in AGENTS:
                        np.testing.assert_array_equal(
                            partial_trace.agents[agent][reset_hud],
                            full_trace.agents[agent][reset_hud],
                        )
                    if game == "space_invaders_v2":
                        # The timing wrapper advances two emulator frames per step.
                        # Start both games identically before testing moving cannons.
                        for warmup in range(60):
                            action = mapping[1] if warmup == 0 else mapping[0]
                            _, full_done, _ = full.step([action, action])
                            _, partial_done, _ = partial.step([action, action])
                            self.assertFalse(full_done or partial_done)
                        full_obs, partial_obs = full.get_obs(), partial.get_obs()
                    last_tick = 72 if game == "space_invaders_v2" else 24
                    for tick in range(last_tick + 1):
                        full_image = full_trace.agents[AGENTS[0]]
                        np.testing.assert_array_equal(full_image, full_trace.agents[AGENTS[1]])
                        self.assertEqual(full.get_updet_boxes().shape[0], len(full_obs))
                        lives_visible = full_trace.lives_visible[-1]
                        protected = hud_mask(full_image, game, lives_visible)
                        for index, agent in enumerate(AGENTS):
                            own, other = identities[agent], identities[AGENTS[1 - index]]
                            view = partial_trace.agents[agent]
                            own_mask = color_mask(
                                full_image,
                                own,
                                game,
                                lives_visible=lives_visible,
                            )
                            # Compare local detections to independently verified controller
                            # colors, including a cannon crossing the reserve-lives area.
                            own_visible = bool(own_mask.any())
                            detected = full.get_updet_boxes()[index, 0, 4]
                            self.assertEqual(bool(detected), own_visible)
                            boxes = partial.get_updet_boxes()[index]
                            self.assertEqual(bool(boxes[0, 4]), own_visible)
                            self.assertFalse(boxes[1, 4])
                            if not np.all(view[own_mask] == own):
                                violations.append(f"step {tick}: {agent} loses its own sprite")
                            if color_mask(
                                view,
                                other,
                                game,
                                lives_visible=lives_visible,
                            ).any():
                                violations.append(f"step {tick}: {agent} still sees its teammate")
                            # The user-facing contract preserves every visible HUD pixel,
                            # even when its RGB is identical to the hidden teammate.
                            expected = full_image.copy()
                            all_other = color_mask(full_image, other, game, sprite_only=False)
                            expected[all_other & ~protected] = 0
                            if not np.array_equal(view, expected):
                                violations.append(
                                    f"step {tick}: {agent} has unexpected pixel changes"
                                )
                            removed_hud[agent] = max(
                                removed_hud[agent],
                                int(np.any(view != full_image, axis=-1)[protected].sum()),
                            )
                            np.testing.assert_array_equal(view[protected], full_image[protected])
                            raw_masks = [
                                color_mask(frame, own, game, lives_visible=visible)
                                for frame, visible in zip(
                                    full_trace.sources[-2:],
                                    full_trace.lives_visible[-2:],
                                )
                            ]
                            # A ROM can deliberately blink a cannon out of both source
                            # frames. Reconstruct only pixels that actually existed;
                            # absence from both inputs is different from losing a sprite
                            # that was visible in the older flicker frame.
                            reference = next(
                                (mask for mask in reversed(raw_masks) if mask.any()),
                                np.zeros_like(own_mask),
                            )
                            if not np.array_equal(own_mask, reference):
                                violations.append(
                                    f"step {tick}: {agent} has stale/missing sprite pixels"
                                )
                                prefix = f"{game}-mismatch-step{tick}-{agent}"
                                save_rgb(prefix + "-combined", full_image)
                                for source_index, frame in enumerate(full_trace.sources[-2:]):
                                    save_rgb(prefix + f"-source{source_index}", frame)
                            position = centroid([full_image], own, game, lives_visible)
                            if (
                                game == "space_invaders_v2"
                                and agent == "second_0"
                                and not lives_visible
                                and own_mask[185:195, 84:96].any()
                            ):
                                crossed_lives_region = True
                            observations[agent].append(
                                {
                                    "step": tick,
                                    "raw_counts": [int(mask.sum()) for mask in raw_masks],
                                    "combined_count": int(own_mask.sum()),
                                    "centroid_yx": None if position is None else position.tolist(),
                                }
                            )
                            self.assertEqual(partial_obs[index].dtype, np.uint8)
                            self.assertEqual(partial_obs[index].shape, (3, 224, 224))
                            if tick in (0, 1, 2, 6, 12, 24, 36, 48, 72):
                                prefix = f"{game}-step{tick}-{agent}"
                                save_rgb(prefix + "-full", full_image)
                                save_rgb(prefix + "-partial", view)
                                save_rgb(
                                    prefix + "-delivered",
                                    partial_obs[index].transpose(1, 2, 0),
                                )
                        if tick in (0, 1, 2, 6, 12, 24, 36, 48, 72):
                            for index, frame in enumerate(full_trace.sources[-2:]):
                                save_rgb(f"{game}-step{tick}-source{index}", frame)
                        if tick == last_tick:
                            break
                        # Isolate each controller and reverse direction to expose
                        # swapped labels and remnants of previous sprite positions.
                        agent_index = (tick // 12) % 2
                        action = 3 if tick % 12 < 6 else 4
                        if game == "space_invaders_v2" and tick >= 12:
                            # Drive the gold cannon across the lives rectangle while
                            # the numeral is absent; the teammate must stay hidden.
                            agent_index = 1
                            action = 4 if tick < 48 else 3
                        actions = [mapping[0], mapping[0]]
                        actions[agent_index] = mapping[action]
                        full_trace.sources.clear()
                        partial_trace.sources.clear()
                        full_trace.lives_visible.clear()
                        partial_trace.lives_visible.clear()
                        _, full_done, _ = full.step(actions)
                        _, partial_done, _ = partial.step(actions)
                        self.assertEqual(full_done, partial_done)
                        self.assertFalse(full_done, "Controlled rollout terminated unexpectedly")
                        full_obs, partial_obs = full.get_obs(), partial.get_obs()
            for agent in AGENTS:
                positions = [
                    item["centroid_yx"][1] for item in observations[agent]
                    if item["centroid_yx"] is not None
                ]
                self.assertGreater(len(positions), 10, f"Too few visible frames for {agent}")
                self.assertGreater(
                    max(positions) - min(positions),
                    1.0,
                    f"The actual wrapper rollout did not move {agent}",
                )
            self.assertFalse(violations, "\n".join(violations[:20]))
            if game == "space_invaders_v2":
                self.assertTrue(crossed_lives_region, "Gold cannon did not cross the HUD box")
                report["gold_cannon_crossed_lives_region"] = crossed_lives_region
        finally:
            for env in reversed(wrappers):
                env.close()

    def test_space_invaders_shields_use_latest_position(self) -> None:
        """Identify the moving shields and check their latest pixels after frame combination.

        Returns:
            None: The orange objects in shield rows must move; their combined mask
                must equal the newer source frame without a stale trail. This palette
                belongs to shields, despite the old production variable saying ship.
        """
        game = "space_invaders_v2"
        color = (181, 83, 40)
        env = pettingzoo_make(game, {"render_mode": "rgb_array", "max_cycles": 6000})
        self.assertIsNotNone(env)
        found = False
        try:
            actions = {
                int(value): index for index, value in enumerate(env.unwrapped.action_mapping)
            }
            for seed in (2024, 7):
                observations, _ = env.reset(seed=seed)
                previous = next(iter(observations.values())).copy()
                for tick in range(2400):
                    # Sweep and fire using ALE meanings resolved to minimal API actions.
                    action = 11 if (tick // 24) % 2 else 12
                    observations, _, terminated, truncated, _ = env.step(
                        {agent: actions[action] for agent in env.agents}
                    )
                    current = next(iter(observations.values())).copy()
                    old_mask = np.all(previous[150:180] == color, axis=-1)
                    new_mask = np.all(current[150:180] == color, axis=-1)
                    if old_mask.any() and new_mask.any() and not np.array_equal(old_mask, new_mask):
                        combiner = ObservationPZ.__new__(ObservationPZ)
                        combiner.partial_observation = False
                        combined = combiner.space_invaders_v2_get_combined_images(
                            previous.copy(),
                            current.copy(),
                        )["first_0"]
                        save_rgb("space_invaders-shields-previous", previous)
                        save_rgb("space_invaders-shields-current", current)
                        save_rgb("space_invaders-shields-combined", combined)
                        np.testing.assert_array_equal(
                            np.all(combined[150:180] == color, axis=-1),
                            new_mask,
                        )
                        found = True
                        break
                    previous = current
                    if any(terminated.values()) or any(truncated.values()):
                        break
                if found:
                    break
            self.assertTrue(found, "No moving shields encountered; their palette was not validated")
        finally:
            env.close()

    def test_space_invaders_hud_and_saucer_use_latest_frame(self) -> None:
        """Preserve a real moving saucer without stale pixels in full and partial views.

        The ROM's RAM locations are documented by OCAtari's Space Invaders decoder:
        https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/spaceinvaders.py
        RAM is an independent test oracle here, not part of an agent observation.

        Returns:
            None: Save raw frames, visible lives counts, and measured saucer masks.
                Every moving pair must retain exactly the newer saucer pixels in both
                agents' full and partial views, including the vacated sprite positions.
                Failure to encounter a moving saucer is reported as an incomplete audit.
        """
        env = pettingzoo_make(
            "space_invaders_v2",
            {"render_mode": "rgb_array", "max_cycles": 8000},
        )
        self.assertIsNotNone(env)
        report: Dict[str, Any] = {
            "lives_phases": {},
            "saucer": None,
            "episodes": [],
            "moving_saucer_pairs": 0,
        }
        try:
            actions = {
                int(value): index for index, value in enumerate(env.unwrapped.action_mapping)
            }
            for seed, period in ((2024, 24), (2024, 96), (7, 192)):
                observations, _ = env.reset(seed=seed)
                previous = next(iter(observations.values())).copy()
                previous_ram = env.unwrapped.ale.getRAM().copy()
                saucer_positions = set()
                for tick in range(6000):
                    action = 11 if (tick // period) % 2 else 12
                    observations, _, terminated, truncated, _ = env.step({
                        agent: actions[action] for agent in env.agents
                    })
                    current = next(iter(observations.values())).copy()
                    ram = env.unwrapped.ale.getRAM().copy()
                    saucer_positions.add(int(ram[30]))
                    phase = f"{int(ram[73])}-{bool(ram[120])}"
                    if phase not in report["lives_phases"]:
                        report["lives_phases"][phase] = {
                            "seed": seed,
                            "step": tick,
                            "flag": int(ram[120]),
                            "cannon_x": [int(ram[28]), int(ram[29])],
                            "gold_hud_pixels": int(
                                np.all(
                                    current[185:195, 84:96] == (162, 134, 56),
                                    axis=-1,
                                ).sum()
                            ),
                        }
                        save_rgb("space_invaders-lives-" + phase, current)
                    old_x, new_x = int(previous_ram[30]), int(ram[30])
                    if (
                        1 <= old_x < 153 and 1 <= new_x < 153
                        and abs(new_x - old_x) <= 8
                    ):
                        # The saucer is a 7x8 sprite at (RAM[30]-1, 12). Determine
                        # its actual nonblack color instead of assuming the shield RGB.
                        crop = current[12:20, new_x - 1:new_x + 6]
                        colors, counts = np.unique(
                            crop.reshape(-1, 3),
                            axis=0,
                            return_counts=True,
                        )
                        counts[np.all(colors == 0, axis=-1)] = 0
                        color = colors[int(np.argmax(counts))]
                        old_mask = np.all(previous[:24] == color, axis=-1)
                        new_mask = np.all(current[:24] == color, axis=-1)
                        if (
                            counts.max()
                            and old_mask.any()
                            and new_mask.any()
                            and not np.array_equal(old_mask, new_mask)
                        ):
                            # RAM and rendering can update on different emulator phases.
                            # Require actual RGB movement, rather than only a changed x.
                            combiner = ObservationPZ.__new__(ObservationPZ)
                            combiner.partial_observation = False
                            combined = combiner.space_invaders_v2_get_combined_images(
                                previous.copy(),
                                current.copy(),
                            )["first_0"]
                            retained = np.all(combined[:24] == color, axis=-1)
                            report["moving_saucer_pairs"] += 1
                            measurement = {
                                "seed": seed,
                                "step": tick,
                                "color": color.tolist(),
                                "old_x": old_x,
                                "new_x": new_x,
                                "old_pixels": int(old_mask.sum()),
                                "current_pixels": int(new_mask.sum()),
                                "combined_pixels": int(retained.sum()),
                                "stale_pixels": int((old_mask & ~new_mask & retained).sum()),
                                "vacated_pixels": int((old_mask & ~new_mask).sum()),
                            }
                            # Select the largest actual displacement independently of
                            # the implementation's success at removing its old pixels.
                            if (
                                report["saucer"] is None
                                or (
                                    measurement["vacated_pixels"]
                                    > report["saucer"]["vacated_pixels"]
                                )
                            ):
                                report["saucer"] = measurement
                                save_rgb("space_invaders-saucer-previous", previous)
                                save_rgb("space_invaders-saucer-current", current)
                                save_rgb("space_invaders-saucer-combined", combined)
                            for partial in (False, True):
                                combiner.partial_observation = partial
                                views = combiner.space_invaders_v2_get_combined_images(
                                    previous.copy(),
                                    current.copy(),
                                    lives_visible=bool(ram[120]),
                                )
                                for agent, view in views.items():
                                    with self.subTest(
                                        seed=seed,
                                        step=tick,
                                        partial=partial,
                                        agent=agent,
                                    ):
                                        np.testing.assert_array_equal(
                                            np.all(view[:24] == color, axis=-1),
                                            new_mask,
                                            err_msg="Combined saucer differs from its latest mask",
                                        )
                                        # Also reject old saucer pixels whose RGB was
                                        # changed by overlap with another current object.
                                        vacated = old_mask & ~new_mask
                                        np.testing.assert_array_equal(
                                            view[:24][vacated],
                                            current[:24][vacated],
                                            err_msg="Vacated saucer pixels were not cleared",
                                        )
                    previous, previous_ram = current, ram
                    if any(terminated.values()) or any(truncated.values()):
                        break
                report["episodes"].append(
                    {
                        "seed": seed,
                        "period": period,
                        "steps": tick + 1,
                        "saucer_positions": sorted(saucer_positions),
                    }
                )
                if report["saucer"] is not None:
                    break
            self.assertIsNotNone(report["saucer"], "A real moving saucer was not encountered")
        finally:
            (artifact_directory() / "space-invaders-hud-saucer.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
            env.close()


if __name__ == "__main__":
    unittest.main()
