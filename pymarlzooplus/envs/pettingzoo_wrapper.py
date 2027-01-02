from __future__ import annotations

import logging
from copy import copy
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from gymnasium.spaces import Box, Discrete
from gymnasium.utils import seeding

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.utils.environments.env_utils import pettingzoo_make
from pymarlzooplus.utils.environments.episode_utils import (
    checked_time_limit,
    episode_end_info,
    shared_team_score,
)
from pymarlzooplus.utils.environments.task_settings import (
    PETTINGZOO_SHARED_SCORE_TASKS,
    BackendOptions,
    pettingzoo_options,
)
from pymarlzooplus.utils.media.image_encoder_utils import ImageEncoder
from pymarlzooplus.utils.media.rendering_utils import RGBFrameViewer, display_available
from pymarlzooplus.utils.updet.updet_images_utils import VISUAL_ENTITIES, local_boxes

if TYPE_CHECKING:
    from gymnasium.spaces import Space
    from numpy import ndarray
    from pettingzoo import ParallelEnv


def _space_invaders_commands(action_mapping: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """Translate each Space Invaders action into two PettingZoo action indices.

    After the reset NOOP, the ROM reads movement on the first frame of each
    pair and fire on the second. In controlled ROM trials, RIGHTFIRE followed
    by NOOP moved the cannon without launching a projectile. Sending RIGHT
    then FIRE launched a shot from the cannon's new position.

    Args:
        action_mapping: ALE commands in PettingZoo's minimal or full action order.

    Returns:
        Pairs of movement and firing indices, indexed by the original policy action.

    Raises:
        KeyError: The backend omits a required standalone command.
    """
    indices = {int(code): index for index, code in enumerate(action_mapping)}
    idle, fire = indices[0], indices[1]
    commands = []
    for index, value in enumerate(action_mapping):
        code = int(value)
        if code == 1:
            commands.append((idle, fire))
        elif 10 <= code <= 17:
            # ALE encodes directions 2..9 with FIRE as 10..17. Decode in
            # ALE space first. Index 4 means RIGHTFIRE in the minimal set
            # and LEFT in the full set.
            commands.append((indices[code - 8], fire))
        else:
            commands.append((index, idle))
    return tuple(commands)


class TimeLimitPZ(object):
    """PettingZoo step adapter handling time limits and synchronized Atari frames.

    Args:
        env (ParallelEnv): Underlying environment whose transition state, spaces, and
            rendering data are used by this wrapper or helper.
        key (str): Registered environment identifier or HUD field name selected by this
            operation.
        max_episode_steps (int): Maximum number of environment transitions before the
            episode is truncated.
    """

    def __init__(self, env: ParallelEnv, key: str, max_episode_steps: int) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        PettingZoo step adapter handling time limits and synchronized Atari frames.

        Args:
            env (ParallelEnv): Underlying environment whose transition state, spaces, and
                rendering data are used by this wrapper or helper.
            key (str): Registered environment identifier or HUD field name selected by this
                operation.
            max_episode_steps (int): Maximum number of environment transitions before the
                episode is truncated.

        Returns:
            None: Initializes the instance in place.

        Raises:
            ValueError: The native transition budget is not a positive integer.
            KeyError: The Space Invaders action map lacks a required command.
        """

        self.env = env
        self._key = key
        self._max_episode_steps = checked_time_limit(max_episode_steps)
        self._commands: Tuple[Tuple[int, int], ...] = ()
        if key == "space_invaders_v2":
            self._commands = _space_invaders_commands(env.unwrapped.action_mapping)

        # Placeholders
        self._elapsed_steps = None
        self._obs_wrapper = None
        self._last_frame: Optional[ndarray] = None
        self.print_info: Optional[str] = None

    def timelimit_step(
        self,
        actions: Dict[str, Union[int, float, ndarray]],
    ) -> Tuple[Any, Any, Dict[str, Any], Any, Any]:
        """Advance a logical joint action, synchronizing multiple Atari frames when required.

        Entombed and Space Invaders need game-specific substeps to align agent actions and
        observations. Accumulate rewards across those substeps, stop on termination/truncation,
        and count each underlying step toward the time limit. The limit is checked
        after every backend transition, including intermediate Atari substeps. Final
        images retain the ordinary observation processing for bootstrap estimates.

        Args:
            actions: Agent-keyed native actions. Scalars select discrete moves;
                array actions retain the selected backend's continuous action shape.

        Returns:
            Tuple[Any, Any, Dict[str, Any], Any, Any]: Tuple containing ``observations``,
                ``rewards``, ``terminations``, ``truncations``, ``infos`` in that order.
        """
        assert self._elapsed_steps is not None, "Cannot call env.step() before calling reset()"

        infos = {}
        observations_combined = False

        if self._key == "entombed_cooperative_v3":
            # Two movement frames followed by two no-ops. The last interval may
            # stop at any substep. Keep real consecutive frames across calls.
            idle = {agent: 0 for agent in actions}
            rewards = {}
            for command in (actions, actions, idle, idle):
                frames, reward, terminations, truncations, infos = self._step_with_limit(command)
                for agent, value in reward.items():
                    rewards[agent] = rewards.get(agent, 0.0) + value
                previous = self._last_frame
                self._last_frame = frames["first_0"].copy()
                if any(terminations.values()) or any(truncations.values()):
                    break
            observations = self._obs_wrapper.entombed_cooperative_v3_get_combined_images(
                previous if previous is not None else self._last_frame,
                frames["second_0"],
            )
            observations_combined = True

        elif self._key == "space_invaders_v2":
            # Send both FIRE requests on the same frame. Even in the default
            # non-alternating game the ROM can launch just one projectile.
            # Choosing a winner here or delaying a request would change play.
            move_actions, fire_actions = {}, {}
            for agent, action in actions.items():
                move_actions[agent], fire_actions[agent] = self._commands[int(action)]

            (
                previous_observations,
                previous_rewards,
                previous_terminations,
                previous_truncations,
                infos,
            ) = self._step_with_limit(move_actions)
            previous_obs = previous_observations["first_0"].copy()

            # A terminal or truncated movement frame leaves no frame for the shot.
            if not any(previous_terminations.values()) and not any(previous_truncations.values()):
                observations, rewards, terminations, truncations, infos = self._step_with_limit(
                    fire_actions,
                )
                current_obs = observations["second_0"]

                # Combine the two states to get the full state after applying the actions
                observations = self._obs_wrapper.space_invaders_v2_get_combined_images(
                    previous_obs,
                    current_obs,
                    # The lives numeral temporarily occupies the cannon row. The ROM
                    # flag distinguishes a visible numeral from a cannon crossing it.
                    lives_visible=bool(self.env.unwrapped.ale.getRAM()[120]),
                )

                observations_combined = True
                rewards = {
                    agent: value + previous_rewards[agent] for agent, value in rewards.items()
                }

            else:  # First step termination case
                # Keep the final observation for truncation bootstrapping.
                observations = previous_observations
                rewards = previous_rewards
                terminations = previous_terminations
                truncations = previous_truncations

        else:
            observations, rewards, terminations, truncations, infos = self._step_with_limit(actions)

        if not observations_combined and self._key == "space_invaders_v2":
            observations = self._obs_wrapper.space_invaders_v2_get_combined_images(
                observations["first_0"].copy(),
                observations["second_0"].copy(),
                lives_visible=bool(self.env.unwrapped.ale.getRAM()[120]),
            )
        infos = dict(infos)
        infos["TimeLimit.truncated"] = any(truncations.values())

        return observations, rewards, terminations, truncations, infos

    def _step_with_limit(
        self,
        actions: Dict[str, Union[int, float, ndarray]],
    ) -> Tuple[
        Dict[str, ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any],
    ]:
        """Apply one backend transition and mark external-budget truncation.

        Args:
            actions: Agent-keyed native actions for this single backend step.

        Returns:
            Tuple: Final agent observations, rewards, native terminal flags,
            truncation flags, and backend diagnostics. Only truncation flags are
            copied and changed at the cap; a simultaneous native terminal is kept.
        """
        assert self._elapsed_steps is not None, "Cannot call env.step() before calling reset()"
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        self._elapsed_steps += 1
        if self._elapsed_steps >= self._max_episode_steps:
            truncations = {agent: True for agent in truncations}
        return observations, rewards, terminations, truncations, infos

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, ndarray], Dict[str, Any]]:
        """Clear the elapsed-step counter and forward reset seed and options to the wrapped
        environment.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``None``.
            options (Optional[Dict[str, Any]]): Named configuration values passed to the
                selected component; supported keys depend on that component. Defaults to
                ``None``.

        Returns:
            Tuple[Dict[str, ndarray], Dict[str, Any]]: Initial agent-keyed observations and
                reset metadata from the wrapped parallel environment.
        """
        self._elapsed_steps = 0
        self._last_frame = None
        observations, infos = self.env.reset(seed=seed, options=options)
        if self._key == "entombed_cooperative_v3":
            self._last_frame = observations["first_0"].copy()
        return observations, infos

    def close(self) -> None:
        """Release the underlying environment and any rendering resources.

        Returns:
            None: Closes the wrapped environment or rendering resources.
        """
        return self.env.close()

    @property
    def action_space(self) -> Space:
        """Expose the wrapped environment's action-space accessor.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        return self.env.action_space

    @property
    def observation_space(self) -> Space:
        """Expose the wrapped environment's observation-space accessor.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        return self.env.observation_space


class ObservationPZ(object):
    """Observation preprocessing and image-encoding adapter around a PettingZoo environment.

    Args:
        env (ParallelEnv): Underlying environment whose transition state, spaces, and
            rendering data are used by this wrapper or helper.
        partial_observation (bool): Whether to expose an agent-specific view instead of the
            combined environment image.
        trainable_cnn (bool): Whether to use the configured trainable, centralized, or CUDA
            image-encoding path.
        image_encoder (str): Image-encoder backend selected by the environment wrapper.
        image_encoder_batch_size (int): Maximum number of images processed in one encoder
            minibatch.
        image_encoder_use_cuda (bool): Whether to use the configured trainable, centralized,
            or CUDA image-encoding path.
        centralized_image_encoding (bool): Whether to use the configured trainable,
            centralized, or CUDA image-encoding path.
        given_observation_space (Space): Gymnasium space defining the accepted observation
            or action representation.
    """

    entity_key: Optional[str] = None

    def __init__(
        self,
        env: ParallelEnv,
        partial_observation: bool,
        trainable_cnn: bool,
        image_encoder: str,
        image_encoder_batch_size: int,
        image_encoder_use_cuda: bool,
        centralized_image_encoding: bool,
        given_observation_space: Space,
    ) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Observation preprocessing and image-encoding adapter around a PettingZoo environment.

        Args:
            env (ParallelEnv): Underlying environment whose transition state, spaces, and
                rendering data are used by this wrapper or helper.
            partial_observation (bool): Whether to expose an agent-specific view instead of the
                combined environment image.
            trainable_cnn (bool): Whether to use the configured trainable, centralized, or CUDA
                image-encoding path.
            image_encoder (str): Image-encoder backend selected by the environment wrapper.
            image_encoder_batch_size (int): Maximum number of images processed in one encoder
                minibatch.
            image_encoder_use_cuda (bool): Whether to use the configured trainable, centralized,
                or CUDA image-encoding path.
            centralized_image_encoding (bool): Whether to use the configured trainable,
                centralized, or CUDA image-encoding path.
            given_observation_space (Space): Gymnasium space defining the accepted observation
                or action representation.

        Returns:
            None: Initializes the instance in place.
        """

        # Keep the parent environment
        self.env = env

        # Keep the original PettingZoo environment
        self.original_env = env.env

        # Keep the timelimit environment
        self.timelimit_env = env

        # Initialize 'ImageEncoder' and get useful attributes
        self.image_encoder = ImageEncoder(
            "env",
            centralized_image_encoding,
            trainable_cnn,
            image_encoder,
            image_encoder_batch_size,
            image_encoder_use_cuda,
        )
        self.print_info = self.image_encoder.print_info
        self.observation_agents: List[str] = []
        self.boxes: Optional[ndarray] = None
        self.observation_space = self.image_encoder.observation_space

        self.partial_observation = partial_observation
        self.original_observation_space = self.original_env.observation_space(
            self.original_env.possible_agents[0]
        )
        self.original_observation_space_shape = self.original_observation_space.shape
        self._is_image = (
            len(self.original_observation_space_shape) == 3
            and self.original_observation_space_shape[2] == 3
        )
        assert self._is_image, (
            f"Only images are supported, shape: {self.original_observation_space_shape}"
        )

        self.given_observation_space = given_observation_space
        if given_observation_space is not None:
            self.observation_space = given_observation_space
        assert not (given_observation_space is None and centralized_image_encoding is True)
        assert not (given_observation_space is not None and centralized_image_encoding is False)

    def step(
        self, actions: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Union[Dict[str, ndarray], ndarray, Sequence[ndarray]], Any, Any, Any, Any]:
        """Apply the time-limit adapter and encode observations while preserving rewards and
        termination dictionaries.

        Args:
            actions (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Union[Dict[str, ndarray], ndarray, Sequence[ndarray]], Any, Any, Any, Any]: Tuple
                containing ``self.observation(observations)``, ``rewards``, ``terminations``,
                ``truncations``, ``infos`` in that order.
        """
        observations, rewards, terminations, truncations, infos = (
            self.timelimit_env.timelimit_step(actions)
        )
        return self.observation(observations), rewards, terminations, truncations, infos

    def observation(
        self, observations: Union[ndarray, Sequence[ndarray], Dict[str, Any]]
    ) -> Union[Dict[str, ndarray], ndarray, Sequence[ndarray]]:
        """Preprocess or encode the observations with the configured shared image-encoder
        interface.

        Args:
            observations (Union[ndarray, Sequence[ndarray], Dict[str, Any]]): Observation/state
                representation supplied by the underlying environment or wrapper.

        Returns:
            Union[Dict[str, ndarray], ndarray, Sequence[ndarray]]: Preprocessed or encoded agent
                observations in the representation selected by the wrapper configuration.
        """
        if isinstance(observations, dict):
            # The backend may reorder or omit keys, including on an agent's final step.
            self.observation_agents = [
                agent for agent in self.env.env.possible_agents if agent in observations
            ]
            observations = {agent: observations[agent] for agent in self.observation_agents}
            # Atari has already hidden the other player in partial views. Record boxes
            # here, before either a worker or the shared encoder discards local pixels.
            if self.entity_key is not None:
                self.boxes = local_boxes(
                    self.entity_key,
                    self.env.env.possible_agents,
                    observations,
                )
            if not observations:
                return ()
        return self.image_encoder.observation(observations)

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Union[Dict[str, ndarray], ndarray, Sequence[ndarray]], Any]:
        """Reset the environment and apply the same observation preprocessing used after each step.

        Args:
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``None``.
            options (Optional[Dict[str, Any]]): Named configuration values passed to the
                selected component; supported keys depend on that component. Defaults to
                ``None``.

        Returns:
            Tuple[Union[Dict[str, ndarray], ndarray, Sequence[ndarray]], Any]: Tuple containing
                ``self.observation(obs)``, ``info`` in that order.
        """
        obs, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs), info

    @staticmethod
    def replace_color(
        image_: ndarray, target_color: Tuple[int, ...], replacement_color: Tuple[int, ...]
    ) -> ndarray:
        """Replace matching RGB pixels with the requested color in the supplied image.

        Args:
            image_ (ndarray): Image array whose spatial axes and channels follow the environment
                observation format.
            target_color (Tuple[int, ...]): RGB or RGBA channel values used for pixel matching,
                replacement, or surface fill.
            replacement_color (Tuple[int, ...]): RGB or RGBA channel values used for pixel
                matching, replacement, or surface fill.

        Returns:
            ndarray: Image array whose spatial axes and channels follow the environment
                observation format.
        """
        # Find all pixels matching the target color
        matches = np.all(image_ == target_color, axis=-1)
        # Replace these pixels with the replacement color
        image_[matches] = replacement_color

        return image_

    @staticmethod
    def mask_player_palette(
        image: ndarray,
        color: Union[Sequence[int], ndarray],
        playfield_rows: Tuple[int, int],
        protected_regions: Sequence[Tuple[int, int, int, int]] = (),
    ) -> ndarray:
        """Hide a player palette inside the playfield while preserving visible HUD pixels.

        Args:
            image: Combined uint8 RGB image in (height, width, 3) layout, left unchanged.
            color: Three RGB channel values identifying the hidden player's sprite.
            playfield_rows: Inclusive start and exclusive stop row of the game's playfield
                in native emulator coordinates, before resizing or image encoding.
            protected_regions: HUD rectangles inside the playfield, each given as
                (row_start, row_stop, column_start, column_stop), with exclusive stops.
                Supply only currently visible HUD regions so they cannot reveal a player
                passing through that position when the HUD is absent.

        Returns:
            ndarray: Independently owned HWC uint8 observation. Matching player pixels
                become black; all pixels outside the playfield and in protected HUD
                rectangles retain their values from the combined full observation.
        """
        observation = image.copy()
        first_row, stop_row = playfield_rows
        playfield = observation[first_row:stop_row]
        # RGB equality reduces the channel axis to a (playfield_height, width) mask.
        # Assignment updates only this view of the independently owned observation.
        playfield[np.all(playfield == color, axis=-1)] = 0
        for top, bottom, left, right in protected_regions:
            observation[top:bottom, left:right] = image[top:bottom, left:right]
        return observation

    def space_invaders_v2_get_combined_images(
        self,
        image_a: ndarray,
        image_b: ndarray,
        sensitivity: int = 0,
        *,
        lives_visible: bool = False,
    ) -> Dict[str, ndarray]:
        """Combine Space Invaders frames and optionally hide the teammate's palette.

        Keep the newer player, moving-shield, and flying-saucer positions while combining
        other flickering objects with saturating RGB addition. A saucer absent from the
        newer frame stays absent. Partial views hide the teammate only within the playfield
        and retain the scores, bottom markers, visible shared lives, and current saucer.

        Args:
            image_a (ndarray): Older uint8 RGB frame with shape (210, 160, 3). The four
                moving-object palettes are cleared in place before combination.
            image_b (ndarray): Newer uint8 RGB frame with shape (210, 160, 3), left unchanged.
            sensitivity (int): Maximum color difference tolerated when identifying flickering
                image pixels. Defaults to ``0``.
            lives_visible (bool): Whether the newer frame displays the shared lives numeral
                at rows 185:195, columns 84:96. Real reset/step callers read the ROM's
                display flag at RAM[120]. No RAM values are added to agent observations.
                Defaults to False for frames without this temporary HUD element.

        Returns:
            Dict[str, ndarray]: Independently owned HWC uint8 images for ``first_0`` (green)
                and ``second_0`` (gold), with the original emulator shape.
        """
        # Orange identifies the moving shields; magenta identifies the flying saucer.
        # Clear these and both cannons from the older frame so motion, disappearance,
        # and overlaps cannot leave pixels from their previous positions.
        shield_rgb_values = [181, 83, 40]
        saucer_rgb_values = [151, 25, 122]
        agent_1_rgb_values = [50, 132, 50]
        agent_2_rgb_values = [162, 134, 56]
        current_objects = np.zeros(image_b.shape[:2], dtype=bool)
        for color in (
            shield_rgb_values,
            saucer_rgb_values,
            agent_1_rgb_values,
            agent_2_rgb_values,
        ):
            image_a = self.replace_color(image_a, color, [0, 0, 0])
            current_objects |= np.all(image_b == color, axis=-1)
        # Calculate the absolute difference between images
        import cv2

        diff = cv2.absdiff(image_a, image_b)
        # Convert the difference to grayscale in order to handle a single threshold for all channels
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        # Mask for common areas: where the difference is less than or equal to sensitivity
        common_mask = np.where(diff_gray <= sensitivity, 255, 0).astype(np.uint8)
        # Mask for differences: where the difference is greater than sensitivity
        difference_mask = np.where(diff_gray > sensitivity, 255, 0).astype(np.uint8)
        # Create a 3-channel mask for common and difference areas
        common_mask_3channel = cv2.cvtColor(common_mask, cv2.COLOR_GRAY2RGB)
        difference_mask_3channel = cv2.cvtColor(difference_mask, cv2.COLOR_GRAY2RGB)
        # Extract common areas using common mask
        common_areas = cv2.bitwise_and(image_a, common_mask_3channel)
        # Extract differences from both images
        differences_from_a = cv2.bitwise_and(image_a, difference_mask_3channel)
        differences_from_b = cv2.bitwise_and(image_b, difference_mask_3channel)
        # Combine common areas with differences from both images
        combined_image = cv2.add(common_areas, differences_from_a)
        combined_image = cv2.add(combined_image, differences_from_b)
        # Older projectiles can overlap a newer cannon, shield, or saucer. Saturating
        # their RGB sum would distort the object and defeat exact teammate masking
        # for cannons. These (height, width) positions therefore retain the newer RGB.
        combined_image[current_objects] = image_b[current_objects]
        # Scores occupy the top 20 rows; bottom markers start at row 195. The lives
        # numeral appears in the cannon row only during the ROM's HUD display phase.
        # Protecting its rectangle unconditionally would expose a cannon crossing it.
        protected = ((185, 195, 84, 96),) if lives_visible else ()
        agent_1_obs_ = self.mask_player_palette(
            combined_image,
            agent_2_rgb_values,
            (20, 195),
            protected,
        )
        agent_2_obs_ = self.mask_player_palette(
            combined_image,
            agent_1_rgb_values,
            (20, 195),
            protected,
        )

        if self.partial_observation is True:
            obs = {"first_0": agent_1_obs_, "second_0": agent_2_obs_}
        else:
            obs = {"first_0": combined_image.copy(), "second_0": combined_image.copy()}

        return obs

    def entombed_cooperative_v3_get_combined_images(
        self,
        image_a: ndarray,
        image_b: ndarray,
    ) -> Dict[str, ndarray]:
        """Combine alternating Entombed frames into synchronized observations for both agents.

        Controlled movement identifies ``first_0`` as purple and ``second_0`` as yellow.
        The ROM draws these characters on alternating frames. Recover the yellow character
        from the frame containing more yellow pixels and retain the other frame's purple
        character. Partial observations remove the teammate's palette within the maze,
        preserving the top and bottom HUD bands.

        Args:
            image_a (ndarray): First uint8 RGB frame with shape (210, 160, 3), left unchanged.
            image_b (ndarray): Complementary uint8 RGB frame with the same shape, also
                left unchanged. Either input may be the frame containing the yellow sprite.

        Returns:
            Dict[str, ndarray]: Independently owned HWC uint8 images for both agents. Full
                observations contain both players; partial observations retain only self.
        """
        # Color names avoid confusing the alternating drawing order with controller order.
        yellow_rgb_values = np.array([232, 232, 74])  # second_0
        purple_rgb_values = np.array([197, 124, 238])  # first_0
        # Reduce RGB comparisons to (height, width) masks. Shared HUD pixels occur in
        # both inputs; additional yellow pixels identify the frame drawing second_0.
        mask = np.all(image_a == yellow_rgb_values, axis=-1)
        mask_ = np.all(image_b == yellow_rgb_values, axis=-1)
        if mask_.sum() > mask.sum():
            image_b = image_a
            mask = mask_
        # Overlay the recovered yellow pixels onto the complementary purple-player frame.
        combined_image = image_b.copy()
        combined_image[mask] = yellow_rgb_values
        # first_0 controls purple, so its partial view hides the yellow teammate.
        # The maze occupies rows 14:190 in the native 210x160 image. Matching colors
        # in the status bands above and below it must remain visible to both players.
        agent_1_obs_ = self.mask_player_palette(
            combined_image,
            yellow_rgb_values,
            (14, 190),
        )
        # second_0 controls yellow, so its partial view hides the purple teammate.
        agent_2_obs_ = self.mask_player_palette(
            combined_image,
            purple_rgb_values,
            (14, 190),
        )

        if self.partial_observation is True:
            obs = {"first_0": agent_1_obs_, "second_0": agent_2_obs_}
        else:
            obs = {"first_0": combined_image.copy(), "second_0": combined_image.copy()}

        return obs

    def close(self) -> None:
        """Release the underlying environment and any rendering resources.

        Returns:
            None: Closes the wrapped environment or rendering resources.
        """
        return self.env.close()

    @property
    def action_space(self) -> Space:
        """Expose the wrapped environment's action-space accessor.

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        return self.env.action_space


class _PettingZooWrapper(MultiAgentEnv):
    """Public adapter preserving agent order across PettingZoo action and observation dictionaries.

    Args:
        key (str): Registered environment identifier or HUD field name selected by this
            operation.
        time_limit (Optional[int]): Maximum number of environment transitions before the
            episode is truncated. Defaults to ``None``.
        seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
            selection to the underlying environment or generator. Defaults to ``1``.
        render_mode (Optional[str]): Gymnasium rendering mode; None disables rendering
            unless requested separately. Defaults to ``'rgb_array'``.
        partial_observation (bool): Whether to expose an agent-specific view instead of the
            combined environment image. Defaults to ``False``.
        trainable_cnn (bool): Whether to use the configured trainable, centralized, or CUDA
            image-encoding path. Defaults to ``False``.
        image_encoder (str): Image-encoder backend selected by the environment wrapper.
            Defaults to ``'ResNet18'``.
        image_encoder_batch_size (int): Maximum number of images processed in one encoder
            minibatch. Defaults to ``1``.
        image_encoder_use_cuda (bool): Whether to use the configured trainable, centralized,
            or CUDA image-encoding path. Defaults to ``False``.
        centralized_image_encoding (bool): Whether to use the configured trainable,
            centralized, or CUDA image-encoding path. Defaults to ``False``.
        kwargs: Backend options as a dictionary, name/value pair, sequence
            of pairs or a Python literal representing one of those forms.
        given_observation_space (Optional[Space]): Gymnasium space defining the accepted
            observation or action representation. Defaults to ``None``.
        collect_entities: Record visible objects for cooperative UPDeT observations.
    """

    def __init__(
        self,
        key: str,
        time_limit: Optional[int] = None,
        seed: Optional[int] = 1,
        render_mode: Optional[str] = "rgb_array",
        partial_observation: bool = False,
        trainable_cnn: bool = False,
        image_encoder: str = "ResNet18",
        image_encoder_batch_size: int = 1,
        image_encoder_use_cuda: bool = False,
        centralized_image_encoding: bool = False,
        kwargs: BackendOptions = "",
        given_observation_space: Optional[Space] = None,
        collect_entities: bool = False,
    ) -> None:
        """Initialize the wrapped environment, spaces, and episode bookkeeping.

        Public adapter preserving agent order across PettingZoo action and observation
        dictionaries.

        Args:
            key (str): Registered environment identifier or HUD field name selected by this
                operation.
            time_limit (Optional[int]): Maximum number of environment transitions before the
                episode is truncated. Defaults to ``None``.
            seed (Optional[int]): Random seed for reproducible initialization; None leaves seed
                selection to the underlying environment or generator. Defaults to ``1``.
            render_mode (Optional[str]): Gymnasium rendering mode; None disables rendering
                unless requested separately. Defaults to ``'rgb_array'``.
            partial_observation (bool): Whether to expose an agent-specific view instead of the
                combined environment image. Defaults to ``False``.
            trainable_cnn (bool): Whether to use the configured trainable, centralized, or CUDA
                image-encoding path. Defaults to ``False``.
            image_encoder (str): Image-encoder backend selected by the environment wrapper.
                Defaults to ``'ResNet18'``.
            image_encoder_batch_size (int): Maximum number of images processed in one encoder
                minibatch. Defaults to ``1``.
            image_encoder_use_cuda (bool): Whether to use the configured trainable, centralized,
                or CUDA image-encoding path. Defaults to ``False``.
            centralized_image_encoding (bool): Whether to use the configured trainable,
                centralized, or CUDA image-encoding path. Defaults to ``False``.
            kwargs: Backend options as a dictionary, pair, list of pairs
                or corresponding literal string. An empty string uses defaults.
            given_observation_space (Optional[Space]): Gymnasium space defining the accepted
                observation or action representation. Defaults to ``None``.
            collect_entities: Extract local visual records for cooperative UPDeT rollouts.

        Returns:
            None. Owns the backend on success and closes it if setup fails.

        Raises:
            ImportError: Required simulator dependencies are missing.
            OSError: The backend could not load an asset such as an Atari ROM.
            ValueError: The simulator settings or observation layout are invalid.
        """

        if type(partial_observation) is not bool:
            raise ValueError("partial_observation must be a boolean")
        if partial_observation and key not in ("entombed_cooperative_v3", "space_invaders_v2"):
            raise ValueError(f"{key} does not support partial_observation=True")

        super().__init__(seed=seed)

        self.key = key
        self.max_cycles = time_limit
        self._seed = seed
        self.render_mode = render_mode
        self.partial_observation = partial_observation
        self.trainable_cnn = trainable_cnn
        self._image_encoder = image_encoder
        self.image_encoder_batch_size = image_encoder_batch_size
        self.image_encoder_use_cuda = image_encoder_use_cuda
        self.centralized_image_encoding = centralized_image_encoding
        self._kwargs = kwargs
        self.given_observation_space = given_observation_space

        # Placeholders
        self.kwargs = None
        self.original_env = None
        self._env = None  # Observation wrapper
        self.__env = None  # TimeLimit wrapper
        self._obs = None
        self._info = None
        self.observation_space = None
        self._common_observation_space = None
        self.original_observation_space = None
        self._is_image = None
        self.action_space = None
        self._agent_prefix = None
        self.sum_rewards = None
        self.np_random = None
        self.step_function = None
        self.internal_print_info = None
        self._frame_viewer: Optional[RGBFrameViewer] = None

        # Check the consistency between the 'render_mode' and the display capabilities of the machine
        self.render_capable = True
        if self.render_mode == "human" and not display_available():
            self.render_mode = "rgb_array"
            self.internal_print_info = (
                "\n\n###########################################################"
                "\nThe 'render_mode' is set to 'rgb_array' due to the lack of display capabilities!"
                "\n###########################################################\n"
            )
            self.render_capable = False

        # Define the keys for fully cooperative and classic tasks
        self.fully_cooperative_task_keys = list(VISUAL_ENTITIES)
        self.collect_entities = collect_entities and key in self.fully_cooperative_task_keys
        self.classic_task_keys = [
            "chess_v6",
            "connect_four_v3",
            "gin_rummy_v4",
            "go_v5",
            "hanabi_v5",
            "leduc_holdem_v4",
            "rps_v2",
            "texas_holdem_no_limit_v6",
            "texas_holdem_v4",
            "tictactoe_v3",
        ]

        # A runner only acquires this instance once construction returns.
        # Until then we own any open emulator, display or simulator, including
        # during failures in image encoder setup and action-space checks.
        try:
            self.set_environment(
                self.key,
                self.max_cycles,
                self.render_mode,
                self.partial_observation,
                self.trainable_cnn,
                self._image_encoder,
                self.image_encoder_batch_size,
                self.image_encoder_use_cuda,
                self.centralized_image_encoding,
                self._kwargs,
                self.given_observation_space,
            )
        except BaseException:
            try:
                self.close()
            except BaseException:
                logging.getLogger(__name__).exception("PettingZoo cleanup failed during setup")
            raise

    def set_environment(
        self,
        key: str,
        max_cycles: Optional[int],
        render_mode: Optional[str],
        partial_observation: bool,
        trainable_cnn: bool,
        image_encoder: str,
        image_encoder_batch_size: int,
        image_encoder_use_cuda: bool,
        centralized_image_encoding: bool,
        kwargs: BackendOptions,
        given_observation_space: Optional[Space],
    ) -> None:
        """Construct the selected PettingZoo task and attach its time-limit and observation
        adapters.

        Record observation/action spaces and choose the step function used by the public API.

        Args:
            key (str): Registered environment identifier or HUD field name selected by this
                operation.
            max_cycles: Explicit wrapper limit, or None for a backend option or default.
            render_mode (Optional[str]): Gymnasium rendering mode; None disables rendering
                unless requested separately.
            partial_observation (bool): Whether to expose an agent-specific view instead of the
                combined environment image.
            trainable_cnn (bool): Whether to use the configured trainable, centralized, or CUDA
                image-encoding path.
            image_encoder (str): Image-encoder backend selected by the environment wrapper.
            image_encoder_batch_size (int): Maximum number of images processed in one encoder
                minibatch.
            image_encoder_use_cuda (bool): Whether to use the configured trainable, centralized,
                or CUDA image-encoding path.
            centralized_image_encoding (bool): Whether to use the configured trainable,
                centralized, or CUDA image-encoding path.
            kwargs: Options in the form supplied by Sacred or the direct API.
            given_observation_space: Optional feature space supplied by the parent encoder.

        Returns:
            None. Records the resolved horizon and spaces for the active backend.

        Raises:
            ValueError: Invalid backend options or insufficient native frames.
            OSError: A required backend resource could not be loaded.
        """

        # Normalize both Sacred's parsed lists and the direct API's arguments.
        self.kwargs = kwargs
        self.get_kwargs(max_cycles, render_mode)
        # Both synchronized Atari games consume one native frame on reset.
        # Validate the winning override before opening the backend. Most
        # turn-based games have no horizon and discard max_cycles entirely.
        synchronized = key in ("entombed_cooperative_v3", "space_invaders_v2")
        minimum = 2 if synchronized else 1
        if "max_cycles" in self.kwargs and (key not in self.classic_task_keys or key == "rps_v2"):
            self.kwargs["max_cycles"] = checked_time_limit(
                self.kwargs["max_cycles"],
                minimum=minimum,
            )

        # This flag selects the scalar team interface. Each game determines
        # whether that scalar is shared or a sum of individual scores.
        self.sum_rewards = key in self.fully_cooperative_task_keys

        # Define the environment
        self.original_env = pettingzoo_make(key, self.kwargs)

        # In the case of classic environments, return the original PettingZoo environment
        if self.key in self.classic_task_keys:
            return

        # PettingZoo environments expose the horizon at different wrapper depths.
        if hasattr(self.original_env.unwrapped, "max_cycles"):
            native_limit = self.original_env.unwrapped.max_cycles
        else:
            native_limit = self.original_env.unwrapped.env.max_cycles
        self.episode_limit = checked_time_limit(native_limit, minimum=minimum)

        # Define the number of agents
        self.n_agents = self.original_env.max_num_agents
        assert (self.n_agents == 2) or (
            key not in ["entombed_cooperative_v3", "space_invaders_v2"]
        ), (
            "Only 2 agents have been considered for 'entombed_cooperative_v3' and 'space_invaders_v2'! "
            "'n_agents': {}".format(self.n_agents)
        )

        # Define TimeLimit wrapper
        self.__env = TimeLimitPZ(self.original_env, key, max_episode_steps=self.episode_limit)
        # In the case of "entombed_cooperative_v3" and "space_invaders_v2" games,
        # fix the "self.episode_limit" after passing it to the "TimeLimitPZ"
        # Reset consumes one native frame for flicker correction. A final partial
        # action still needs a transition slot when the remaining budget is uneven.
        if synchronized:
            stride = 4 if key == "entombed_cooperative_v3" else 2
            self.episode_limit = (self.episode_limit - 1 + stride - 1) // stride

        # Define Observation wrapper
        self.original_observation_space = self.__env.observation_space(
            self.original_env.possible_agents[0]
        )
        self._common_observation_space = all(
            [
                self.original_observation_space
                == self.__env.observation_space(self.original_env.possible_agents[agent_id])
                for agent_id in range(self.n_agents)
            ]
        )
        self._is_image = (
            len(self.original_observation_space.shape) == 3
            and self.original_observation_space.shape[2] == 3
        )
        if self._is_image is True:
            self._env = ObservationPZ(
                self.__env,
                partial_observation,
                trainable_cnn,
                image_encoder,
                image_encoder_batch_size,
                image_encoder_use_cuda,
                centralized_image_encoding,
                given_observation_space,
            )
            self.__env._obs_wrapper = self._env
            if self.collect_entities:
                self._env.entity_key = key
            # Define the observation space
            self.observation_space = self._env.observation_space
            # Define the step function
            self.step_function = self._env.step
        else:
            # Define the observation space
            if self._common_observation_space is False:
                # Retain every possible agent's declared width even when a
                # later observation dictionary no longer contains that agent.
                self.original_observation_space = {
                    name: self.__env.observation_space(name)
                    for name in self.original_env.possible_agents
                }
            self._env = self.__env  # Just for consistency
            self.observation_space = self.original_observation_space
            # Define the step function
            self.step_function = self._env.timelimit_step

        self._obs = None
        self._info = None

        ## Define the action space
        tmp_action_spaces_list = [
            self.original_env.action_space(possible_agent)
            for possible_agent in self.original_env.possible_agents
        ]
        tmp_action_space = tmp_action_spaces_list[0]
        if key in self.fully_cooperative_task_keys:
            # Check that all agents have the same action space only for fully cooperation tasks
            assert not isinstance(tmp_action_space, tuple), (
                f"tmp_action_space: {tmp_action_space}"
            )
            for agent_idx, tmp_action_space_ in enumerate(tmp_action_spaces_list[1:], start=1):
                assert tmp_action_space_ == tmp_action_space, (
                    "Difference in action spaces found between agents:\n"
                    f"agent=0 - action_space={tmp_action_space}, agent={agent_idx} - action_space={tmp_action_space_}"
                )
            self.action_space = tmp_action_space.n.item()
        else:
            self.action_space = tmp_action_space
        self._agent_prefix = [
            agent_prefix for agent_prefix in self.original_env.possible_agents
        ]

        # Create the seed object to control the randomness of the environment reset()
        self.np_random, self._seed = seeding.np_random(self._seed)

    def get_kwargs(self, max_cycles: Optional[int], render_mode: Optional[str]) -> None:
        """Normalize PettingZoo options once before constructing the backend.

        Args:
            max_cycles: Explicit wrapper horizon, when supplied.
            render_mode: Effective wrapper rendering mode, when supplied.

        Returns:
            None. Stores a fresh options dictionary so backend defaults and
            wrapper overrides do not change the caller's mapping.

        Raises:
            ValueError: The supplied value is not a literal dictionary, a
                name/value pair or a sequence of pairs with string keys.
        """
        self.kwargs = pettingzoo_options(self.kwargs, max_cycles, render_mode)

    def common_observation_space(self) -> bool:
        """Return whether all agents share a common observation-space specification.

        Returns:
            bool: whether all agents share a common observation-space specification.
        """
        return self._common_observation_space

    def get_env_info(self) -> Dict[str, Any]:
        """Identify image states that can be reconstructed from ordered observations.

        Returns:
            Standard PyMARL dimensions plus the image layout for cooperative tasks.
            Probe the installed resize transform once so rounding matches the actual
            preprocessing. Only the known constant border can be dropped.
        """
        info = super().get_env_info()
        if self._is_image and self.key in self.fully_cooperative_task_keys:
            info["image_layout"] = "pixels" if self.trainable_cnn else "features"
            if self.collect_entities:
                info["updet_boxes"] = (len(VISUAL_ENTITIES[self.key]), 5)
            if self.trainable_cnn and self._common_observation_space:
                resize = self._env.image_encoder.transform[0]
                probe = np.zeros(self.original_observation_space.shape, dtype=np.uint8)
                height, width = resize(image=probe)["image"].shape[:2]
                info["image_content_shape"] = (height, width)
        return info

    def get_updet_boxes(self) -> ndarray:
        """Read the same timestep's visual records without re-encoding the observation.

        Returns:
            Uint8 boxes in possible-agent order with missing agents padded by zeros.

        Raises:
            RuntimeError: Called before reset or outside a cooperative UPDeT rollout.
        """
        if not self.collect_entities or self._env.boxes is None:
            raise RuntimeError("No current UPDeT visual observation")
        return self._env.boxes

    def is_image(self) -> bool:
        """Return whether this task provides image observations.

        Returns:
            bool: whether this task provides image observations.
        """
        return self._is_image

    def get_agent_prefix(self) -> List[Any]:
        """Return the ordered PettingZoo agent identifiers used to map joint actions and
        observations.

        Returns:
            List[Any]: the ordered PettingZoo agent identifiers used to map joint actions and
                observations.
        """
        return self._agent_prefix

    def get_print_info(self) -> Optional[str]:
        """Return the environment description used in experiment logging.

        Returns:
            Optional[str]: Pending environment diagnostic text, or None when no message is
                queued. Reading clears the stored message.
        """
        # Get print info from image encoder
        print_info = None
        if self._env is not None:
            print_info = self._env.print_info
            self._env.print_info = None

        # Get print info from the current class
        if self.internal_print_info is not None:
            if print_info is None:
                print_info = self.internal_print_info
            else:
                print_info += self.internal_print_info
            self.internal_print_info = None

        # Return all print info
        return print_info

    def _team_reward(self, rewards: Dict[str, float]) -> float:
        """Return the game score for one cooperative controller step.

        Args:
            rewards: Native agent scores after any Atari frames in this step
                have been accumulated separately for each player.

        Returns:
            One copy of the shared score in Pistonball, Cooperative Pong and
            Entombed Cooperative. Space Invaders adds both players' points,
            including when they happen to match.

        Raises:
            ValueError: A shared score is missing, inconsistent or assigned
                to an unexpected player.
        """
        if self.key in PETTINGZOO_SHARED_SCORE_TASKS:
            if rewards.keys() != set(self._agent_prefix):
                raise ValueError(f"{self.key} requires a team score for each registered agent")
            return shared_team_score(tuple(rewards.values()), self.n_agents)
        return float(sum(rewards.values()))

    def step(
        self,
        actions: Union[
            torch.Tensor,
            ndarray,
            Sequence[Union[int, float, torch.Tensor, ndarray, Sequence[float]]],
        ],
    ) -> Tuple[Union[float, Dict[str, float]], Union[bool, Dict[str, bool]], Dict[str, Any]]:
        """Convert a joint action into the backend's native agent-keyed actions.

        Args:
            actions: Fixed team slots or one action per live individual agent.
                Discrete actions may have a trailing singleton axis. Continuous
                actions retain the agent's Box shape. Tensors are detached on
                the simulator boundary, with one host copy for a joint tensor.

        Returns:
            Cooperative mode reports the shared score or the sum of individual
            scores, an any-agent ending and bootstrap flags.
            Individual mode returns reward and termination dictionaries, with
            truncations and backend diagnostics in the last mapping.

        Raises:
            ValueError: Invalid action counts, shapes or discrete indices fail
                before stepping. Missing or inconsistent copies of a shared
                score fail after the backend transition.
        """

        # Team policies use fixed slots. The public parallel API and sample_actions
        # follow the live list, which can shrink or change order after any step.
        live = list(self.original_env.agents)
        names = self._agent_prefix if self.sum_rewards else live
        if len(actions) != len(names):
            raise ValueError(f"Expected {len(names)} actions, received {len(actions)}")
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        fixed_actions: Dict[str, Union[int, ndarray]] = {}
        for agent, action in zip(names, actions):
            if agent not in live:
                continue
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().numpy()

            # Team policies have a shared discrete head. Individual backends
            # can have different spaces per agent. A singleton Box is still
            # an array even though its element count matches a discrete index.
            space = self.original_env.action_space(agent)
            if isinstance(space, Box):
                value = np.array(action, dtype=space.dtype, copy=True)
                if value.shape != space.shape:
                    raise ValueError(
                        f"Expected action shape {space.shape} for {agent}, received {value.shape}"
                    )
                fixed_actions[agent] = value
                continue

            index = np.asarray(action)
            if index.size != 1 or index.dtype.kind not in "iuf":
                raise ValueError(f"Expected a single discrete index for {agent}")
            scalar = index.item()
            if index.dtype.kind == "f" and not scalar.is_integer():
                raise ValueError(f"Expected an integer action for {agent}, received {scalar}")
            # Validate the API index before the Atari backend uses it to
            # index its action mapping. In NumPy, -1 selects the last command.
            # Other backends can have different ranges for each live agent.
            command = int(scalar)
            if isinstance(space, Discrete):
                start = int(space.start)
                stop = start + int(space.n)
                if not start <= command < stop:
                    raise ValueError(f"Action {command} for {agent} is outside [{start}, {stop})")
            fixed_actions[agent] = command

        # Apply action for each agent
        self._obs, rewards, terminations, truncations, self._info = self.step_function(
            fixed_actions
        )
        if self._is_image:
            self._align_images()

        if self.sum_rewards is True:
            reward = self._team_reward(rewards)
            # Preserve the existing any-agent team-stop rule. Only genuine terminal
            # states remove the final observation's contribution to learner targets.
            terminated = any(terminations.values())
            truncated = any(truncations.values())
            done = terminated or truncated
            self._info = {"TimeLimit.truncated": truncated}
            return reward, done, episode_end_info(terminated, truncated)

        else:  # The case of non-fully cooperative tasks
            # Handle the observation format. It should return a dictionary in the format of PettingZoo.
            timelimit_truncated = self._info["TimeLimit.truncated"]
            del self._info["TimeLimit.truncated"]
            return (
                rewards,
                terminations,
                {
                    "truncations": truncations,
                    "infos": self._info,
                    "TimeLimit.truncated": timelimit_truncated,
                },
            )

    def _align_images(self) -> None:
        """Restore named image ownership after encoding a compact observation batch.

        Returns:
            None: Keep returned IDs in individual mode. For teams, restore missing
            slots after encoding, here or in the worker for deferred RGB frames.
        """
        if self.centralized_image_encoding:
            # The worker encoder consumes the ordered RGB mapping directly.
            frames = self._obs[0] if self._obs else {}
            self._obs = (frames,) if self.sum_rewards else frames
            return
        named = dict(zip(self._env.observation_agents, self._obs))
        if not self.sum_rewards:
            self._obs = named
        elif len(named) != self.n_agents:
            dtype = np.uint8 if self.trainable_cnn else np.float32
            self._obs = tuple(
                named[agent] if agent in named else np.zeros(self.observation_space, dtype)
                for agent in self._agent_prefix
            )

    def get_obs(self) -> Union[ndarray, Sequence[ndarray]]:
        """Return the current observations in the environment's agent order.

        Returns:
            Union[ndarray, Sequence[ndarray]]: One observation per agent, in the ordering used
                by EpisodeBatch.
        """
        return self._obs

    def get_obs_agent(self, agent_id: int) -> ndarray:
        """Select one cached observation using the wrapper's joint-action order.

        Call after reset or step. Agent-keyed observations use the names recorded
        from ``possible_agents``; locally processed images already use that order
        in their per-agent tuple. Centralized encoding is deferred to the parent
        runner, so a worker can expose only the raw frame it currently holds.

        Args:
            agent_id (int): Zero-based position in ``get_agent_prefix()``.

        Returns:
            ndarray: Cached vector/features ``(features,)``, preprocessed CNN image
                ``(channels, height, width)``, or deferred RGB frame ``(height, width, 3)``.
                Dtype and storage are preserved without copying or running an encoder.
                Callers must treat the returned cache as read-only.

        Raises:
            KeyError: The selected agent is absent from the current backend observations.
        """
        if isinstance(self._obs, dict):
            return self._obs[self._agent_prefix[agent_id]]
        if self._is_image and self.centralized_image_encoding:
            # A worker transports one agent-keyed RGB dictionary inside a tuple;
            # that outer tuple is a payload envelope, not the agent axis.
            return self._obs[0][self._agent_prefix[agent_id]]
        return self._obs[agent_id]

    def get_obs_size(self) -> Union[int, Tuple[int, ...], Dict[str, Space]]:
        """Describe observation dimensions independently of the current roster.

        Returns:
            Encoded feature width, raw image shape or common vector shape.
            Heterogeneous vector environments expose their per-agent spaces.
        """
        if self._is_image:
            return self.observation_space if self.trainable_cnn else self.observation_space[0]
        if self._common_observation_space:
            return self.observation_space.shape
        return self.observation_space

    def get_state(self) -> Optional[ndarray]:
        """Build a fixed-size central state in possible-agent order.

        Returns:
            Float32 state. Equal-sized vectors and raw images have a leading
            agent axis. Unequal vectors and encoded features are concatenated.
            Missing observations contribute zeros without changing get_obs().
            A worker using the parent encoder returns None for deferred assembly.

        Raises:
            RuntimeError: No observation is available before the first reset.
        """
        if self._is_image and self.centralized_image_encoding:
            return None
        if self._obs is None:
            raise RuntimeError("Reset PettingZoo before reading its state")

        if isinstance(self._obs, dict):
            # A backend may still provide an agent's final observation after
            # removing it from the live roster. Preserve that observation. Fill
            # only missing keys, using the original agent's width for each gap.
            rows = []
            for name in self._agent_prefix:
                if name in self._obs:
                    rows.append(self._obs[name])
                elif self._is_image:
                    rows.append(np.zeros(self.observation_space, dtype=np.float32))
                elif self._common_observation_space:
                    rows.append(np.zeros(self.observation_space.shape, dtype=np.float32))
                else:
                    rows.append(np.zeros(self.observation_space[name].shape, dtype=np.float32))
        else:
            # Cooperative images already have fixed slots after _align_images.
            rows = self._obs

        stack = self.trainable_cnn if self._is_image else self._common_observation_space
        state = np.stack(rows, axis=0) if stack else np.concatenate(rows, axis=0)
        return state.astype(np.float32, copy=False)

    def get_state_size(self) -> Union[int, Tuple[int, ...]]:
        """Describe the central state before reset and after any agent departs.

        Returns:
            Shape including every possible agent for stacked observations,
            or the total width for concatenated observations.
        """
        if self._is_image:
            if self.trainable_cnn:
                return (self.n_agents, *self.observation_space)
            return self.n_agents * self.observation_space[0]
        if self._common_observation_space:
            return (self.n_agents, *self.observation_space.shape)
        return sum(self.observation_space[name].shape[0] for name in self._agent_prefix)

    def get_avail_actions(self) -> Sequence[Sequence[int]]:
        """Return action-availability masks for all agents in their established order.

        Returns:
            Sequence[Sequence[int]]: Binary legal-action masks, with an outer entry for each
                agent.
        """

        if isinstance(self.action_space, int):
            avail_actions = []
            for agent_id in range(self.n_agents):
                avail_agent = self.get_avail_agent_actions(agent_id)
                avail_actions.append(avail_agent)

            return avail_actions
        else:
            raise NotImplementedError

    def get_avail_agent_actions(self, agent_id: int) -> Sequence[int]:
        """Return a binary mask of actions supported by the selected agent.

        Args:
            agent_id (int): Zero-based index identifying the selected agent or player.

        Returns:
            Sequence[int]: Binary legal-action mask of length n_actions for the selected agent.
        """
        if isinstance(self.action_space, int):
            name = self._agent_prefix[agent_id]
            return [1] * int(self.original_env.action_space(name).n)
        else:
            raise NotImplementedError

    def get_total_actions(self) -> int:
        """Return the common action-space width exposed to the controller.

        Returns:
            int: Number of discrete action slots in the controller output.
        """
        if isinstance(self.action_space, int):
            return self.action_space
        else:
            raise NotImplementedError

    def sample_actions(self) -> Sequence[Union[int, ndarray]]:
        """Sample from the live roster using the wrapper's private action stream.

        Returns:
            Live actions in individual mode, or fixed team slots with a
            discarded zero for each departed agent. Continuous actions retain
            the backend space's shape, bounds and dtype.

        Raises:
            TypeError: A backend exposes an unsupported action space.
        """
        sampled_actions: List[Union[int, ndarray]] = []
        live = self.original_env.agents
        names = self._agent_prefix if self.sum_rewards else live
        for agent in names:
            if agent not in live:
                sampled_actions.append(0)
                continue
            space = self.original_env.action_space(agent)
            if isinstance(space, Discrete):
                start = int(space.start)
                sampled_actions.append(int(self._action_rng.integers(start, start + int(space.n))))
            elif isinstance(space, Box):
                # Gymnasium handles bounded and unbounded dimensions differently.
                # Seed a private copy for this draw so shared backend spaces keep
                # their own generators. Only the wrapper stream needs saving.
                private = copy(space)
                private.seed(int(self._action_rng.integers(2**63 - 1)))
                sampled_actions.append(private.sample())
            else:
                raise TypeError(f"Unsupported action space for {agent}: {space!r}")

        return sampled_actions

    def reset(
        self, seed: Optional[int] = None
    ) -> Tuple[Union[ndarray, Sequence[ndarray]], ndarray]:
        """Reset the underlying environment and refresh cached observations.

        A supplied seed restarts both the environment and the independent
        action sampler. An unseeded reset continues the two streams.

        Args:
            seed: Explicit reset seed, or None to draw the next backend seed.

        Returns:
            Tuple[Union[ndarray, Sequence[ndarray]], ndarray]: Initial per-agent observations
                and centralized state, in that order.

        Raises:
            RuntimeError: The game ended during Atari frame synchronization.
            ValueError: The synchronized frame has invalid shared score copies.
            AssertionError: Synchronization earned a nonzero score.
        """

        self._info = {"TimeLimit.truncated": False}
        if seed is None:
            self._seed = int(self.np_random.integers(np.iinfo(np.int32).max))
        else:
            self.np_random, self._seed = seeding.np_random(seed)
            self._seed_actions(seed)

        if self.key in ["entombed_cooperative_v3", "space_invaders_v2"]:
            # Here we fix the flickering issue of Atari 'entombed_cooperative_v3' and 'space_invaders_v2'
            # games when resetting the game.

            # Reset only the original environment and get the obs
            previous_observations, _ = self._env.env.reset(seed=self._seed)
            previous_obs = previous_observations["first_0"].copy()

            # Perform no action in order to sync obs and actions
            no_actions = {"first_0": 0, "second_0": 0}
            observations, rewards, terminations, truncations, infos = self.original_env.step(
                no_actions
            )
            current_obs = observations["second_0"]
            if any(terminations.values()) or any(truncations.values()):
                raise RuntimeError("Atari episode ended during reset synchronization")
            if self.key == "entombed_cooperative_v3":
                self._env.env._last_frame = observations["first_0"].copy()
            reward = self._team_reward(rewards)
            assert reward == 0, f"Unexpected reward during Atari reset: {reward}"

            # Get the first combined obs of agents
            if self.key == "entombed_cooperative_v3":
                obs = self._env.entombed_cooperative_v3_get_combined_images(
                    previous_obs, current_obs
                )
            elif self.key == "space_invaders_v2":
                obs = self._env.space_invaders_v2_get_combined_images(
                    previous_obs,
                    current_obs,
                    lives_visible=bool(self.original_env.unwrapped.ale.getRAM()[120]),
                )
            else:
                raise ValueError(f"self.key: {self.key}")

            # Preprocess obs
            self._obs = self._env.observation(obs)

            # Simulate TimeLimit wrapper
            self._env.env._elapsed_steps = 1

        else:
            self._obs, _ = self._env.reset(seed=self._seed)
        if self._is_image:
            self._align_images()

        return self.get_obs(), self.get_state()

    def render_frame(self) -> ndarray:
        """Capture a native frame without showing it in the interactive SDL viewer.

        Returns:
            The current RGB image from the backend initialized in rgb_array mode.
        """
        return self.original_env.render()

    def render(self) -> None:
        """Display RGB-array backends in an owned SDL window, retaining native human mode.

        RGB frames keep their (height, width, 3) channel order; policy observations
        are not modified. The window is created only on an explicit render call.
        Native human-mode backends continue to manage their own rendering.

        Returns:
            None: No value is returned.
        """
        if self.render_capable is True:
            try:
                if self.render_mode != "human":  # otherwise it is already rendered
                    # Get image
                    env_image = self.original_env.render()
                    if self._frame_viewer is None:
                        self._frame_viewer = RGBFrameViewer(f"Environment: {self.key}")
                    self.render_capable = self._frame_viewer.show(env_image)
            except (Exception, SystemExit) as e:
                self.internal_print_info = (
                    "\n\n###########################################################"
                    f"\nError during rendering: \n\n{e}"
                    f"\n\nRendering will be disabled to continue the training."
                    "\n###########################################################\n"
                )
                self.render_capable = False

    def get_info(self) -> Optional[Dict[str, Any]]:
        """Return information retained from the latest environment interaction.

        Returns:
            Optional[Dict[str, Any]]: Most recent environment information dictionary, or None
                before one has been recorded.
        """
        return self._info

    def get_n_agents(self) -> int:
        """Return the number of agents exposed by this environment.

        Returns:
            int: the number of agents exposed by this environment.
        """
        return self.n_agents

    def close(self) -> None:
        """Release the wrapper window before the backend can shut down its graphics.

        Returns:
            None: Repeatedly safe viewer cleanup followed by backend cleanup, even
                if releasing the viewer raises an exception.
        """
        backend = self._env if self._env is not None else self.original_env
        if backend is None:
            return
        self._env = None
        self.original_env = None
        try:
            if self._frame_viewer is not None:
                self._frame_viewer.close()
        finally:
            backend.close()

    def seed(self) -> Optional[int]:
        """Return the seed currently stored by this adapter.

        Returns:
            Optional[int]: Stored seed used for environment initialization; None permits random
                seed selection.
        """
        return self._seed

    def save_replay(self) -> None:
        """Satisfy the runner replay interface; this adapter does not write a replay.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        pass

    @staticmethod
    def get_stats() -> Dict[str, Any]:
        """Return environment-specific episode statistics; these adapters expose an empty
        dictionary.

        Returns:
            Dict[str, Any]: environment-specific episode statistics; these adapters expose an
                empty dictionary.
        """
        return {}
