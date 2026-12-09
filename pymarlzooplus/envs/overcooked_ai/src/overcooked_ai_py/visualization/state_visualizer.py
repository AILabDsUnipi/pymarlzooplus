from __future__ import annotations

import copy
import math
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import pygame

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.actions import (
    Action,
    Direction,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.layout_generator import (
    COUNTER,
    DISH_DISPENSER,
    EMPTY,
    ONION_DISPENSER,
    POT,
    SERVING_LOC,
    TOMATO_DISPENSER,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.static import (
    FONTS_DIR,
    GRAPHICS_DIR,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import (
    classproperty,
    cumulative_rewards_from_rew_list,
    generate_temporary_file_path,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.visualization.pygame_utils import (
    MultiFramePygameImage,
    blit_on_new_surface_of_size,
    run_static_resizeable_window,
    scale_surface_by_factor,
    vstack_surfaces,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.visualization.visualization_utils import (
    show_image_in_ipython,
    show_ipython_images_slider,
)

if TYPE_CHECKING:
    from numpy import ndarray
    from pygame import Surface
    from pygame.font import Font

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
        ObjectState,
        OvercookedState,
        PlayerState,
    )


roboto_path = os.path.join(FONTS_DIR, "Roboto-Regular.ttf")


class StateVisualizer:
    """Compose kitchen state images with configurable sprites, timers, HUD text, and policy
    overlays.

    Args:
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.
    """

    TERRAINS_IMG = MultiFramePygameImage(
        os.path.join(GRAPHICS_DIR, "terrain.png"),
        os.path.join(GRAPHICS_DIR, "terrain.json"),
    )
    OBJECTS_IMG = MultiFramePygameImage(
        os.path.join(GRAPHICS_DIR, "objects.png"),
        os.path.join(GRAPHICS_DIR, "objects.json"),
    )
    SOUPS_IMG = MultiFramePygameImage(
        os.path.join(GRAPHICS_DIR, "soups.png"),
        os.path.join(GRAPHICS_DIR, "soups.json"),
    )
    CHEFS_IMG = MultiFramePygameImage(
        os.path.join(GRAPHICS_DIR, "chefs.png"),
        os.path.join(GRAPHICS_DIR, "chefs.json"),
    )
    ARROW_IMG = pygame.image.load(os.path.join(GRAPHICS_DIR, "arrow.png"))
    INTERACT_IMG = pygame.image.load(os.path.join(GRAPHICS_DIR, "interact.png"))
    STAY_IMG = pygame.image.load(os.path.join(GRAPHICS_DIR, "stay.png"))
    UNSCALED_TILE_SIZE = 15
    DEFAULT_VALUES = {
        "height": None,  # if None use grid_width - NOTE: can chop down hud if hud is wider than grid
        "width": None,  # if None use (hud_height+grid_height)
        "tile_size": 75,
        "window_fps": 30,
        "player_colors": ["blue", "green"],
        "is_rendering_hud": True,
        "hud_font_size": 10,
        "hud_font_path": roboto_path,
        "hud_system_font_name": None,  # if set to None, use hud_font_path
        "hud_font_color": (255, 255, 255),  # white
        "hud_data_default_key_order": [
            "all_orders",
            "bonus_orders",
            "time_left",
            "score",
            "potential",
        ],
        "hud_interline_size": 10,
        "hud_margin_bottom": 10,
        "hud_margin_top": 10,
        "hud_margin_left": 10,
        "hud_distance_between_orders": 5,
        "hud_order_size": 15,
        "is_rendering_cooking_timer": True,
        "show_timer_when_cooked": True,
        "cooking_timer_font_size": 20,  # if set to None, use cooking_timer_font_path
        "cooking_timer_font_path": roboto_path,
        "cooking_timer_system_font_name": None,
        "cooking_timer_font_color": (255, 0, 0),  # red
        "grid": None,
        "background_color": (155, 101, 0),  # color of empty counter
        "is_rendering_action_probs": True,  # whatever represent visually on the grid what actions some given agent would make
    }
    TILE_TO_FRAME_NAME = {
        EMPTY: "floor",
        COUNTER: "counter",
        ONION_DISPENSER: "onions",
        TOMATO_DISPENSER: "tomatoes",
        POT: "pot",
        DISH_DISPENSER: "dishes",
        SERVING_LOC: "serve",
    }

    def __init__(self, **kwargs: Any) -> None:
        """Copy default rendering settings, apply overrides, and initialize enabled fonts.

        Args:
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: Initializes the instance in place.
        """
        params = copy.deepcopy(self.DEFAULT_VALUES)
        params.update(kwargs)
        self.configure(**params)
        self.reload_fonts()

    def reload_fonts(self) -> None:
        """Initialize fonts for enabled text layers and clear references for disabled layers.

        Returns:
            None: No value is returned.
        """
        pygame.font.init()
        # Reloading starts a fresh cache for the current rendering settings.
        self._fonts = {}
        # initializing fonts only if needed because it can take quite a long time,
        #   see https://pygame.readthedocs.io/en/latest/4_text/text.html#initialize-a-font
        if self.is_rendering_hud:
            self.hud_font = self._init_font(
                self.hud_font_size,
                self.hud_font_path,
                self.hud_system_font_name,
            )
        else:
            self.hud_font = None

        if self.is_rendering_cooking_timer:
            self.cooking_timer_font = self._init_font(
                self.cooking_timer_font_size,
                self.cooking_timer_font_path,
                self.cooking_timer_system_font_name,
            )
        else:
            self.cooking_timer_font = None

    @classmethod
    def configure_defaults(cls, **kwargs: Any) -> None:
        """Validate and copy overrides into the defaults used by future visualizers.

        Args:
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: No value is returned.
        """
        cls._check_config_validity(kwargs)
        cls.DEFAULT_VALUES.update(copy.deepcopy(kwargs))

    def configure(self, **kwargs: Any) -> None:
        """Validate setting names and copy their values onto this visualizer.

        Args:
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: No value is returned.
        """
        StateVisualizer._check_config_validity(kwargs)
        for param_name, param_value in copy.deepcopy(kwargs).items():
            setattr(self, param_name, param_value)

    @staticmethod
    def default_hud_data(state: OvercookedState, **kwargs: Any) -> Dict[str, Any]:
        """Build timestep and order metadata, then apply caller-provided HUD overrides.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            Dict[str, Any]: Build timestep and order metadata, then apply caller-provided HUD
                overrides.
        """
        result = {
            "timestep": state.timestep,
            "all_orders": [r.to_dict() for r in state.all_orders],
            "bonus_orders": [r.to_dict() for r in state.bonus_orders],
        }
        result.update(copy.deepcopy(kwargs))
        return result

    @staticmethod
    def default_hud_data_from_trajectories(
        trajectories: Dict[str, Any], trajectory_idx: int = 0
    ) -> List[Any]:
        """Build one HUD dictionary per state, using the score accumulated before its action.

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.
            trajectory_idx (int): Index of the recorded episode to inspect or render. Defaults
                to ``0``.

        Returns:
            List[Any]: Build one HUD dictionary per state, using the score accumulated before
                its action.
        """
        scores = cumulative_rewards_from_rew_list(trajectories["ep_rewards"][trajectory_idx])
        return [
            StateVisualizer.default_hud_data(state, score=scores[i])
            for i, state in enumerate(trajectories["ep_states"][trajectory_idx])
        ]

    def display_rendered_trajectory(
        self,
        trajectories: Dict[str, Any],
        trajectory_idx: int = 0,
        hud_data: Optional[Dict[str, Any]] = None,
        action_probs: Optional[ndarray] = None,
        img_directory_path: Optional[str] = None,
        img_extension: str = ".png",
        img_prefix: str = "",
        ipython_display: bool = True,
    ) -> Optional[str]:
        """saves images of every timestep from trajectory in img_directory_path (or temporary directory if not path is not specified)
        trajectories (dict): trajectories dict, same format as used by AgentEvaluator
        trajectory_idx(int): index of trajectory in case of multiple trajectories inside trajectories param
        img_path (str): img_directory_path - path to directory where consequtive images will be saved
        ipython_display(bool): if True render slider with rendered states
        hud_data(list(dict)): hud data for every timestep
        action_probs(list(list((list(float))))): action probs for every player and timestep acessed in the way action_probs[timestep][player][action]

        Args:
            trajectories (Dict[str, Any]): Trajectory dictionary containing aligned state,
                action, reward, length, and metadata collections.
            trajectory_idx (int): Index of the recorded episode to inspect or render. Defaults
                to ``0``.
            hud_data (Optional[Dict[str, Any]]): Named values displayed in the rendering
                heads-up display. Defaults to ``None``.
            action_probs (Optional[ndarray]): Categorical probabilities in the environment
                action ordering; entries must sum to one. Defaults to ``None``.
            img_directory_path (Optional[str]): Filesystem path used to load or save the
                requested configuration, model, image, or result data. Defaults to ``None``.
            img_extension (str): Filename suffix or extension used for generated output files.
                Defaults to ``'.png'``.
            img_prefix (str): Prefix attached to filenames for the rendered trajectory frames.
                Defaults to ``''``.
            ipython_display (bool): Whether to display the rendered image in a notebook or a
                Pygame window. Defaults to ``True``.

        Returns:
            Optional[str]: Filesystem location read from or written to by this operation; parent
                directories must satisfy the method's creation requirements.
        """
        states = trajectories["ep_states"][trajectory_idx]
        grid = trajectories["mdp_params"][trajectory_idx]["terrain"]
        if hud_data is None:
            if self.is_rendering_hud:
                hud_data = StateVisualizer.default_hud_data_from_trajectories(
                    trajectories, trajectory_idx
                )
            else:
                hud_data = [None] * len(states)

        if action_probs is None:
            action_probs = [None] * len(states)

        if not img_directory_path:
            img_directory_path = generate_temporary_file_path(
                prefix="overcooked_visualized_trajectory", extension=""
            )
        os.makedirs(img_directory_path, exist_ok=True)
        img_pathes = []
        for i, state in enumerate(states):
            img_name = img_prefix + str(i) + img_extension
            img_path = os.path.join(img_directory_path, img_name)
            img_pathes.append(
                self.display_rendered_state(
                    state=state,
                    hud_data=hud_data[i],
                    action_probs=action_probs[i],
                    grid=grid,
                    img_path=img_path,
                    ipython_display=False,
                    window_display=False,
                )
            )

        if ipython_display:
            return show_ipython_images_slider(img_pathes, "timestep")

        return img_directory_path

    def display_rendered_state(
        self,
        state: OvercookedState,
        hud_data: Optional[Dict[str, Any]] = None,
        action_probs: Optional[ndarray] = None,
        grid: Optional[Sequence[Sequence[str]]] = None,
        img_path: Optional[str] = None,
        ipython_display: bool = False,
        window_display: bool = False,
    ) -> Optional[str]:
        """renders state as image
        state (OvercookedState): state to render
        hud_data (dict): dict with hud data, keys are used for string that describes after using _key_to_hud_text on them
        grid (iterable): 2d map of the layout, when not supplied take grid from object attribute NOTE: when grid in both method param and object atribute is no supplied it will raise an error
        img_path (str): if it is not None save image to specific path
        ipython_display (bool): if True render state in ipython cell, if img_path is None create file with randomized name in /tmp directory
        window_display (bool): if True render state into pygame window
        action_probs(list(list(float))): action probs for every player acessed in the way action_probs[player][action]

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            hud_data (Optional[Dict[str, Any]]): Named values displayed in the rendering
                heads-up display. Defaults to ``None``.
            action_probs (Optional[ndarray]): Categorical probabilities in the environment
                action ordering; entries must sum to one. Defaults to ``None``.
            grid (Optional[Sequence[Sequence[str]]]): Procedural grid object or row-major
                terrain cells used to construct and render the cooking layout. Defaults to
                ``None``.
            img_path (Optional[str]): Directory or file path used to load or save the requested
                data. Defaults to ``None``.
            ipython_display (bool): Whether to display the rendered image in a notebook or a
                Pygame window. Defaults to ``False``.
            window_display (bool): Whether to display the rendered image in a notebook or a
                Pygame window. Defaults to ``False``.

        Returns:
            Optional[str]: Directory or file path used to load or save the requested data.
        """
        assert window_display or img_path or ipython_display, (
            "specify at least one of the ways to output result state image: window_display, img_path, or ipython_display"
        )
        surface = self.render_state(state, grid, hud_data, action_probs=action_probs)

        if img_path is None and ipython_display:
            img_path = generate_temporary_file_path(
                prefix="overcooked_visualized_state_", extension=".png"
            )

        if img_path is not None:
            pygame.image.save(surface, img_path)

        if ipython_display:
            show_image_in_ipython(img_path)

        if window_display:
            run_static_resizeable_window(surface, self.window_fps)

        return img_path

    def render_state(
        self,
        state: OvercookedState,
        grid: Sequence[Sequence[str]],
        hud_data: Optional[Dict[str, Any]] = None,
        action_probs: Optional[ndarray] = None,
    ) -> Surface:
        """returns surface with rendered game state scaled to selected size,
        decoupled from display_rendered_state function to make testing easier

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            grid (Sequence[Sequence[str]]): Procedural grid object or row-major terrain cells
                used to construct and render the cooking layout.
            hud_data (Optional[Dict[str, Any]]): Named values displayed in the rendering
                heads-up display. Defaults to ``None``.
            action_probs (Optional[ndarray]): Categorical probabilities in the environment
                action ordering; entries must sum to one. Defaults to ``None``.

        Returns:
            Surface: New or composed Pygame surface containing the requested grid, sprites, or
                HUD content.
        """
        pygame.init()
        grid = grid or self.grid
        assert grid
        grid_surface = pygame.surface.Surface(self._unscaled_grid_pixel_size(grid))
        # Compose pixel-art layers at native resolution so sprite alignment is exact. Text and probability icons are added after scaling to keep them legible.
        self._render_grid(grid_surface, grid)
        self._render_players(grid_surface, state.players)
        self._render_objects(grid_surface, state.objects, grid)

        if self.scale_by_factor != 1:
            grid_surface = scale_surface_by_factor(grid_surface, self.scale_by_factor)

        # render text after rescaling as text looks bad when is rendered small resolution and then rescalled to bigger one
        if self.is_rendering_cooking_timer:
            self._render_cooking_timers(grid_surface, state.objects, grid)

        # arrows does not seem good when rendered in very small resolution
        if self.is_rendering_action_probs and action_probs is not None:
            self._render_actions_probs(grid_surface, state.players, action_probs)

        if self.is_rendering_hud and hud_data:
            hud_width = self.width or grid_surface.get_width()
            hud_surface = pygame.surface.Surface(
                (hud_width, self._calculate_hud_height(hud_data))
            )
            hud_surface.fill(self.background_color)
            self._render_hud_data(hud_surface, hud_data)
            rendered_surface = vstack_surfaces(
                [hud_surface, grid_surface], self.background_color
            )
        else:
            hud_width = None
            rendered_surface = grid_surface

        result_surface_size = (
            self.width or rendered_surface.get_width(),
            self.height or rendered_surface.get_height(),
        )

        if result_surface_size != rendered_surface.get_size():
            result_surface = blit_on_new_surface_of_size(
                rendered_surface,
                result_surface_size,
                background_color=self.background_color,
            )
        else:
            result_surface = rendered_surface

        return result_surface

    @property
    def scale_by_factor(self) -> float:
        """Return the configured tile size divided by the native sprite tile size.

        Returns:
            float: Computed sprite scale or HUD line spacing in output pixels.
        """
        return self.tile_size / StateVisualizer.UNSCALED_TILE_SIZE

    @property
    def hud_line_height(self) -> float:
        """Return the vertical spacing occupied by one HUD text line.

        Returns:
            float: Computed sprite scale or HUD line spacing in output pixels.
        """
        return self.hud_interline_size + self.hud_font_size

    @staticmethod
    def _check_config_validity(config: Dict[str, Any]) -> None:
        """Reject configuration keys that are absent from the known rendering defaults.

        Args:
            config (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.

        Returns:
            None: No value is returned.
        """
        assert set(config.keys()).issubset(set(StateVisualizer.DEFAULT_VALUES.keys()))

    def _init_font(
        self,
        font_size: int,
        font_path: Optional[str] = None,
        system_font_name: Optional[str] = None,
    ) -> Font:
        """Return a font cached by size and system name or file path.

        Args:
            font_size (int): Pixel width, height, or font size used to allocate and render
                surfaces.
            font_path (Optional[str]): Filesystem path used to load or save the requested
                configuration, model, image, or result data. Defaults to ``None``.
            system_font_name (Optional[str]): Installed font family requested when no font-file
                path is provided. Defaults to ``None``.

        Returns:
            Font: Cached Pygame font for the requested size and file/system family.
        """
        if system_font_name:
            key = "%i-sys:%s" % (font_size, system_font_name)
            font = self._fonts.get(key) or pygame.font.SysFont(system_font_name, font_size)
        else:
            key = "%i-path:%s" % (font_size, font_path)
            font = self._fonts.get(key) or pygame.font.Font(font_path, font_size)
        self._fonts[key] = font
        return font

    def _unscaled_grid_pixel_size(self, grid: Sequence[Sequence[str]]) -> Tuple[int, int]:
        """Convert row-major grid dimensions into native-resolution pixel width and height.

        Args:
            grid (Sequence[Sequence[str]]): Procedural grid object or row-major terrain cells
                used to construct and render the cooking layout.

        Returns:
            Tuple[int, int]: Tuple containing ``x_tiles * self.UNSCALED_TILE_SIZE``, ``y_tiles *
                self.UNSCALED_TILE_SIZE`` in that order.
        """
        y_tiles = len(grid)
        x_tiles = len(grid[0])
        return (
            x_tiles * self.UNSCALED_TILE_SIZE,
            y_tiles * self.UNSCALED_TILE_SIZE,
        )

    def _render_grid(self, surface: Surface, grid: Sequence[Sequence[str]]) -> None:
        """Draw terrain sprites using grid[y][x] and pixel positions derived from (x, y).

        Args:
            surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                relative to that surface.
            grid (Sequence[Sequence[str]]): Procedural grid object or row-major terrain cells
                used to construct and render the cooking layout.

        Returns:
            None: No value is returned.
        """
        for y_tile, row in enumerate(grid):
            for x_tile, tile in enumerate(row):
                self.TERRAINS_IMG.blit_on_surface(
                    surface,
                    self._position_in_unscaled_pixels((x_tile, y_tile)),
                    StateVisualizer.TILE_TO_FRAME_NAME[tile],
                )

    def _position_in_unscaled_pixels(self, position: Tuple[int, int]) -> Tuple[int, int]:
        """get x and y coordinates in tiles, returns x and y coordinates in pixels

        Args:
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.

        Returns:
            Tuple[int, int]: Tuple containing ``self.UNSCALED_TILE_SIZE * x``,
                ``self.UNSCALED_TILE_SIZE * y`` in that order.
        """
        (x, y) = position
        return self.UNSCALED_TILE_SIZE * x, self.UNSCALED_TILE_SIZE * y

    def _position_in_scaled_pixels(self, position: Tuple[int, int]) -> Tuple[int, int]:
        """get x and y coordinates in tiles, returns x and y coordinates in pixels

        Args:
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.

        Returns:
            Tuple[int, int]: Tuple containing ``self.tile_size * x``, ``self.tile_size * y`` in
                that order.
        """
        (x, y) = position
        return self.tile_size * x, self.tile_size * y

    def _render_players(self, surface: Surface, players: Sequence[PlayerState]) -> None:
        """Draw oriented chef sprites with held objects, followed by player-colored hats.

        Args:
            surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                relative to that surface.
            players (Sequence[PlayerState]): Player states in stable player-index order.

        Returns:
            None: No value is returned.
        """

        def chef_frame_name(direction_name: str, held_object_name: str) -> str:
            """Combine the facing direction and optional held-object suffix into a sprite name.

            Args:
                direction_name (str): Sprite-frame or orientation name selecting an image from the
                    sprite sheet.
                held_object_name (str): Named layout, object, ingredient state, or sprite variant
                    selected by this operation.

            Returns:
                str: Sprite-frame or orientation name selecting an image from the sprite sheet.
            """
            frame_name = direction_name
            if held_object_name:
                frame_name += "-" + held_object_name
            return frame_name

        def hat_frame_name(
            direction_name: str, player_color_name: str
        ) -> Union[str, Tuple[str, str]]:
            """Select the hat sprite for the chef orientation and player color.

            Args:
                direction_name (str): Sprite-frame or orientation name selecting an image from the
                    sprite sheet.
                player_color_name (str): Named layout, object, ingredient state, or sprite variant
                    selected by this operation.

            Returns:
                Union[str, Tuple[str, str]]: Select the hat sprite for the chef orientation and
                    player color.
            """
            return "%s-%shat" % (direction_name, player_color_name)

        for player_num, player in enumerate(players):
            player_color_name = self.player_colors[player_num]
            direction_name = Direction.DIRECTION_TO_NAME[player.orientation]

            held_obj = player.held_object
            if held_obj is None:
                held_object_name = ""
            else:
                if held_obj.name == "soup":
                    if "onion" in held_obj.ingredients:
                        held_object_name = "soup-onion"
                    else:
                        held_object_name = "soup-tomato"
                else:
                    held_object_name = held_obj.name

            self.CHEFS_IMG.blit_on_surface(
                surface,
                self._position_in_unscaled_pixels(player.position),
                chef_frame_name(direction_name, held_object_name),
            )
            self.CHEFS_IMG.blit_on_surface(
                surface,
                self._position_in_unscaled_pixels(player.position),
                hat_frame_name(direction_name, player_color_name),
            )

    @staticmethod
    def _soup_frame_name(
        ingredients_names: Sequence[str], status: str
    ) -> Union[str, Tuple[str, Any, Any]]:
        """Encode soup status and onion/tomato counts in the sprite-sheet frame name.

        Args:
            ingredients_names (Sequence[str]): Ingredient names forming the recipe or soup, with
                repeated names representing multiple ingredients.
            status (str): Named layout, object, ingredient state, or sprite variant selected by
                this operation.

        Returns:
            Union[str, Tuple[str, Any, Any]]: Encode soup status and onion/tomato counts in the
                sprite-sheet frame name.
        """
        num_onions = ingredients_names.count("onion")
        num_tomatoes = ingredients_names.count("tomato")
        return "soup_%s_tomato_%i_onion_%i" % (
            status,
            num_tomatoes,
            num_onions,
        )

    def _render_objects(
        self,
        surface: Surface,
        objects: Dict[Tuple[int, int], ObjectState],
        grid: Sequence[Sequence[str]],
    ) -> None:
        """Draw loose ingredients, dishes, and soups at their grid positions.

        Args:
            surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                relative to that surface.
            objects (Dict[Tuple[int, int], ObjectState]): Objects indexed by grid position; held
                objects belong to player states separately.
            grid (Sequence[Sequence[str]]): Procedural grid object or row-major terrain cells
                used to construct and render the cooking layout.

        Returns:
            None: No value is returned.
        """

        def render_soup(
            surface: Surface, obj: ObjectState, grid: Sequence[Sequence[str]]
        ) -> None:
            """Choose a soup sprite from its ingredients, readiness, and whether it occupies a pot.

            Args:
                surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                    relative to that surface.
                obj (ObjectState): Counter, held, or soup object manipulated by the transition or
                    rendering rule.
                grid (Sequence[Sequence[str]]): Procedural grid object or row-major terrain cells
                    used to construct and render the cooking layout.

            Returns:
                None: No value is returned.
            """
            (x_pos, y_pos) = obj.position
            if grid[y_pos][x_pos] == POT:
                if obj.is_ready:
                    soup_status = "cooked"
                else:
                    soup_status = "idle"
            else:  # grid[x][y] != POT
                soup_status = "done"
            frame_name = StateVisualizer._soup_frame_name(obj.ingredients, soup_status)
            self.SOUPS_IMG.blit_on_surface(
                surface,
                self._position_in_unscaled_pixels(obj.position),
                frame_name,
            )

        for obj in objects.values():
            if obj.name == "soup":
                render_soup(surface, obj, grid)
            else:
                self.OBJECTS_IMG.blit_on_surface(
                    surface,
                    self._position_in_unscaled_pixels(obj.position),
                    obj.name,
                )

    def _render_cooking_timers(
        self,
        surface: Surface,
        objects: Dict[Tuple[int, int], ObjectState],
        grid: Sequence[Sequence[str]],
    ) -> None:
        """Overlay elapsed cooking ticks on pot soups whose timers are enabled and started.

        Args:
            surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                relative to that surface.
            objects (Dict[Tuple[int, int], ObjectState]): Objects indexed by grid position; held
                objects belong to player states separately.
            grid (Sequence[Sequence[str]]): Procedural grid object or row-major terrain cells
                used to construct and render the cooking layout.

        Returns:
            None: No value is returned.
        """
        for key, obj in objects.items():
            (x_pos, y_pos) = obj.position
            if obj.name == "soup" and grid[y_pos][x_pos] == POT:
                if obj._cooking_tick != -1 and (
                    obj._cooking_tick <= obj.cook_time or self.show_timer_when_cooked
                ):
                    text_surface = self.cooking_timer_font.render(
                        str(obj._cooking_tick),
                        True,
                        self.cooking_timer_font_color,
                    )
                    (tile_pos_x, tile_pos_y) = self._position_in_scaled_pixels(obj.position)

                    # calculate font position to be in a center on x-axis, and 0.9 from top on y-axis
                    font_position = (
                        tile_pos_x + int((self.tile_size - text_surface.get_width()) * 0.5),
                        tile_pos_y + int((self.tile_size - text_surface.get_height()) * 0.9),
                    )
                    surface.blit(text_surface, font_position)

    def _sorted_hud_items(self, hud_data: Dict[str, Any]) -> List[Tuple[str, Any]]:
        """Sort configured HUD keys first, then remaining keys alphabetically.

        Args:
            hud_data (Dict[str, Any]): Named values displayed in the rendering heads-up display.

        Returns:
            List[Tuple[str, Any]]: HUD key/value pairs ordered by configured priority and then
                alphabetically.
        """

        def default_order_then_alphabetic(item: Tuple[str, Any]) -> Tuple[int, str]:
            """Return a sort key that prioritizes the configured HUD ordering.

            Args:
                item (Tuple[str, Any]): HUD key/value pair whose key determines display ordering.

            Returns:
                Tuple[int, str]: a sort key that prioritizes the configured HUD ordering.
            """
            key = item[0]
            try:
                i = self.hud_data_default_key_order.index(key)
            except:
                i = 99999
            return (i, key)

        return sorted(hud_data.items(), key=default_order_then_alphabetic)

    @staticmethod
    def _key_to_hud_text(key: str) -> str:
        """Convert a snake-case metadata key into a title-cased label followed by a colon.

        Args:
            key (str): Registered environment identifier or HUD field name selected by this
                operation.

        Returns:
            str: Convert a snake-case metadata key into a title-cased label followed by a colon.
        """
        return key.replace("_", " ").title() + ": "

    def _render_hud_data(self, surface: Surface, hud_data: Dict[str, Any]) -> None:
        """Draw ordered metadata lines, representing recipe lists with soup sprites.

        Args:
            surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                relative to that surface.
            hud_data (Dict[str, Any]): Named values displayed in the rendering heads-up display.

        Returns:
            None: No value is returned.
        """

        def hud_text_position(line_num: int) -> Tuple[Any, float]:
            """Calculate the pixel origin of a HUD line from margins and line spacing.

            Args:
                line_num (int): Zero-based text row used to place a heads-up-display entry.

            Returns:
                Tuple[Any, float]: Tuple containing ``self.hud_margin_left``, ``self.hud_margin_top
                    + self.hud_line_height * line_num`` in that order.
            """
            return (
                self.hud_margin_left,
                self.hud_margin_top + self.hud_line_height * line_num,
            )

        def hud_recipes_position(
            text_surface: Surface, text_surface_position: Tuple[int, int]
        ) -> Tuple[int, int]:
            """Place recipe sprites immediately to the right of their text label.

            Args:
                text_surface (Surface): Pygame surface to read, compose, or draw onto; coordinates
                    are relative to that surface.
                text_surface_position (Tuple[int, int]): Destination pixel coordinate for the
                    surface blit.

            Returns:
                Tuple[int, int]: Tuple containing ``text_surface_x + text_surface.get_width()``,
                    ``text_surface_y`` in that order.
            """
            (text_surface_x, text_surface_y) = text_surface_position
            return text_surface_x + text_surface.get_width(), text_surface_y

        def get_hud_recipes_surface(orders_dicts: Sequence[Dict[str, Any]]) -> Surface:
            """Compose a horizontal strip of scaled soup icons for a nonempty recipe list.

            Args:
                orders_dicts (Sequence[Dict[str, Any]]): Serialized ingredient recipes defining
                    available or bonus-reward orders.

            Returns:
                Surface: New or composed Pygame surface containing the requested grid, sprites, or
                    HUD content.
            """
            order_width = order_height = self.hud_order_size
            scaled_order_size = (order_width, order_width)
            orders_surface_height = order_height
            orders_surface_width = (
                len(orders_dicts) * order_width
                + (len(orders_dicts) - 1) * self.hud_distance_between_orders
            )
            unscaled_order_size = (
                self.UNSCALED_TILE_SIZE,
                self.UNSCALED_TILE_SIZE,
            )

            recipes_surface = pygame.surface.Surface(
                (orders_surface_width, orders_surface_height)
            )
            recipes_surface.fill(self.background_color)
            next_surface_x = 0
            for order_dict in orders_dicts:
                frame_name = StateVisualizer._soup_frame_name(order_dict["ingredients"], "done")
                unscaled_order_surface = pygame.surface.Surface(unscaled_order_size)
                unscaled_order_surface.fill(self.background_color)
                self.SOUPS_IMG.blit_on_surface(unscaled_order_surface, (0, 0), frame_name)
                if scaled_order_size == unscaled_order_size:
                    scaled_order_surface = unscaled_order_surface
                else:
                    scaled_order_surface = pygame.transform.scale(
                        unscaled_order_surface, (order_width, order_width)
                    )
                recipes_surface.blit(scaled_order_surface, (next_surface_x, 0))
                next_surface_x += order_width + self.hud_distance_between_orders
            return recipes_surface

        for hud_line_num, (key, value) in enumerate(self._sorted_hud_items(hud_data)):
            hud_text = self._key_to_hud_text(key)
            if key not in [
                "all_orders",
                "bonus_orders",
                "start_all_orders",
                "start_bonus_orders",
            ]:
                hud_text += str(value)

            text_surface = self.hud_font.render(hud_text, True, self.hud_font_color)
            text_surface_position = hud_text_position(hud_line_num)
            surface.blit(text_surface, text_surface_position)

            if (
                key
                in [
                    "all_orders",
                    "bonus_orders",
                    "start_all_orders",
                    "start_bonus_orders",
                ]
                and value
            ):
                recipes_surface_position = hud_recipes_position(
                    text_surface, text_surface_position
                )
                recipes_surface = get_hud_recipes_surface(value)
                assert (
                    recipes_surface.get_width() + text_surface.get_width()
                    <= surface.get_width()
                ), "surface width is too small to fit recipes in single line"
                surface.blit(recipes_surface, recipes_surface_position)

    def _calculate_hud_height(self, hud_data: Dict[str, Any]) -> float:
        """Compute HUD height from its number of entries, line spacing, and vertical margins.

        Args:
            hud_data (Dict[str, Any]): Named values displayed in the rendering heads-up display.

        Returns:
            float: Compute HUD height from its number of entries, line spacing, and vertical
                margins.
        """
        return (
            self.hud_margin_top + len(hud_data) * self.hud_line_height + self.hud_margin_bottom
        )

    def _render_on_tile_position(
        self,
        scaled_grid_surface: Surface,
        source_surface: Surface,
        tile_position: Tuple[int, int],
        horizontal_align: str = "left",
        vertical_align: str = "top",
    ) -> None:
        """Align and blit a source surface within a tile of the scaled grid surface.

        Args:
            scaled_grid_surface (Surface): Pygame surface to read, compose, or draw onto;
                coordinates are relative to that surface.
            source_surface (Surface): Pygame surface to read, compose, or draw onto; coordinates
                are relative to that surface.
            tile_position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.
            horizontal_align (str): Horizontal or vertical alignment rule for positioning a
                sprite inside a tile. Defaults to ``'left'``.
            vertical_align (str): Horizontal or vertical alignment rule for positioning a sprite
                inside a tile. Defaults to ``'top'``.

        Returns:
            None: No value is returned.
        """
        assert vertical_align in ["top", "center", "bottom"]
        left_x, top_y = self._position_in_scaled_pixels(tile_position)
        if horizontal_align == "left":
            x = left_x
        elif horizontal_align == "center":
            x = left_x + (self.tile_size - source_surface.get_width()) / 2
        elif horizontal_align == "right":
            x = left_x + self.tile_size - source_surface.get_width()
        else:
            raise ValueError(
                "horizontal_align can have one of the values: "
                + str(["left", "center", "right"])
            )

        if vertical_align == "top":
            y = top_y
        elif vertical_align == "center":
            y = top_y + (self.tile_size - source_surface.get_height()) / 2
        elif vertical_align == "bottom":
            y = top_y + self.tile_size - source_surface.get_height()
        else:
            raise ValueError(
                "vertical_align can have one of the values: " + str(["top", "center", "bottom"])
            )

        scaled_grid_surface.blit(source_surface, (x, y))

    def _render_actions_probs(
        self, surface: Surface, players: Sequence[PlayerState], action_probs: ndarray
    ) -> None:
        """Draw action icons with areas proportional to their probabilities.

        Movement arrows occupy neighboring tiles; interact and stay icons share the player tile.
        Square-root scaling makes icon area follow probability.

        Args:
            surface (Surface): Pygame surface to read, compose, or draw onto; coordinates are
                relative to that surface.
            players (Sequence[PlayerState]): Player states in stable player-index order.
            action_probs (ndarray): Categorical probabilities in the environment action
                ordering; entries must sum to one.

        Returns:
            None: No value is returned.
        """
        direction_to_rotation = {
            Direction.NORTH: 0,
            Direction.WEST: 90,
            Direction.SOUTH: 180,
            Direction.EAST: 270,
        }
        direction_to_aligns = {
            Direction.NORTH: {
                "horizontal_align": "center",
                "vertical_align": "bottom",
            },
            Direction.WEST: {
                "horizontal_align": "right",
                "vertical_align": "center",
            },
            Direction.SOUTH: {
                "horizontal_align": "center",
                "vertical_align": "top",
            },
            Direction.EAST: {
                "horizontal_align": "left",
                "vertical_align": "center",
            },
        }

        rescaled_arrow = pygame.transform.scale(
            self.ARROW_IMG, (self.tile_size, self.tile_size)
        )
        # divide width by math.sqrt(2) to always fit both interacted icon and stay icon into a single tile
        rescaled_interact = pygame.transform.scale(
            self.INTERACT_IMG,
            (int(self.tile_size / math.sqrt(2)), self.tile_size),
        )
        rescaled_stay = pygame.transform.scale(
            self.STAY_IMG, (int(self.tile_size / math.sqrt(2)), self.tile_size)
        )
        for player, probs in zip(players, action_probs):
            if probs is not None:
                for action in Action.ALL_ACTIONS:
                    # use math sqrt to make probability proportional to area of the image
                    size = math.sqrt(probs[Action.ACTION_TO_INDEX[action]])
                    if action == "interact":
                        img = pygame.transform.rotozoom(rescaled_interact, 0, size)
                        self._render_on_tile_position(
                            surface,
                            img,
                            player.position,
                            horizontal_align="left",
                            vertical_align="center",
                        )
                    elif action == Action.STAY:
                        img = pygame.transform.rotozoom(rescaled_stay, 0, size)
                        self._render_on_tile_position(
                            surface,
                            img,
                            player.position,
                            horizontal_align="right",
                            vertical_align="center",
                        )
                    else:
                        position = Action.move_in_direction(player.position, action)
                        img = pygame.transform.rotozoom(
                            rescaled_arrow, direction_to_rotation[action], size
                        )
                        self._render_on_tile_position(
                            surface, img, position, **direction_to_aligns[action]
                        )
