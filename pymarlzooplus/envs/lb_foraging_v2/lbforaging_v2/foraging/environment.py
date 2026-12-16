from __future__ import annotations

import logging
from collections import defaultdict, namedtuple
from enum import Enum
from itertools import product
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import gymnasium as gym
import numpy as np
from gymnasium import Env
from gymnasium.utils import seeding

if TYPE_CHECKING:
    from gymnasium.spaces import Space
    from numpy import integer, ndarray

    from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.agent import Agent


class Action(Enum):
    """Discrete movement, no-op, and cooperative-loading actions."""

    NONE = 0
    NORTH = 1
    SOUTH = 2
    WEST = 3
    EAST = 4
    LOAD = 5


class CellEntity(Enum):
    """Grid-cell entity codes used in foraging observations."""

    # entity encodings for grid observations
    OUT_OF_BOUNDS = 0
    EMPTY = 1
    FOOD = 2
    AGENT = 3


class Player:
    """Foraging player state, level, reward history, and optional scripted controller."""

    def __init__(self) -> None:
        """Initialize the configured object state and dimensions.

        Foraging player state, level, reward history, and optional scripted controller.

        Returns:
            None: Initializes the instance in place.
        """
        self.controller = None
        self.position = None
        self.level = None
        self.field_size = None
        self.score = None
        self.reward = 0
        self.history = None
        self.current_step = None

    def setup(self, position: Tuple[int, int], level: int, field_size: Tuple[int, int]) -> None:
        """Initialize the player's position, level, field dimensions, and episode reward state.

        Args:
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.
            level (int): Foraging player strength, used to determine whether adjacent food can
                be collected.
            field_size (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
                ordering used by this operation.

        Returns:
            None: No value is returned.
        """
        self.history = []
        self.position = position
        self.level = level
        self.field_size = field_size
        self.score = 0

    def set_controller(self, controller: Agent) -> None:
        """Attach a scripted controller responsible for this player's decisions.

        Args:
            controller (Agent): Policy controller assigned to this player.

        Returns:
            None: No value is returned.
        """
        self.controller = controller

    def step(self, obs: Any) -> int:
        """Delegate a policy decision to the attached controller.

        Args:
            obs (Any): Foraging observation record with field, players, actions, and game_over
                attributes; its namedtuple class is created by the environment.

        Returns:
            int: Discrete foraging action chosen by the attached scripted policy; abstract
                policies raise NotImplementedError.
        """
        return self.controller._step(obs)

    @property
    def name(self) -> str:
        """Return the controller name when attached, otherwise the generic player label.

        Returns:
            str: the controller name when attached, otherwise the generic player label.
        """
        if self.controller:
            return self.controller.name
        else:
            return "Player"


class ForagingEnv(Env):
    """Multi-agent food collection requiring sufficient combined adjacent player levels.

    The field uses row/column coordinates. Each step first resolves simultaneous movement, then
    groups loading agents around food and distributes the resulting reward.

    Args:
        players (int): Number of cooperating players created in the field.
        min_player_level (int): Minimum or maximum strength level used when generating
            players or food.
        max_player_level (int): Minimum or maximum strength level used when generating
            players or food.
        min_food_level (int): Minimum or maximum strength level used when generating players
            or food.
        max_food_level (int): Minimum or maximum strength level used when generating players
            or food.
        field_size (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
            ordering used by this operation.
        max_num_food (int): Maximum number of food items initially placed in the foraging
            field.
        sight (int): Observation radius around an agent, measured in grid cells.
        max_episode_steps (int): Maximum number of environment transitions before the
            episode is truncated.
        force_coop (bool): Whether generated food requires cooperation between multiple
            players to collect.
        normalize_reward (bool): Whether successful food rewards are divided by the
            environment normalization factor. Defaults to ``True``.
        grid_observation (bool): Whether observations use spatial feature layers instead of
            flattened entity records. Defaults to ``False``.
        observe_agent_levels (bool): Whether observations include the strength levels of
            visible players. Defaults to ``True``.
        penalty (float): Reward penalty applied when an attempted food-loading action fails.
            Defaults to ``0.0``.
    """

    metadata = {"render.modes": ["human"]}

    action_set = [Action.NORTH, Action.SOUTH, Action.WEST, Action.EAST, Action.LOAD]
    Observation = namedtuple(
        "Observation",
        ["field", "actions", "players", "game_over", "sight", "current_step"],
    )
    PlayerObservation = namedtuple(
        "PlayerObservation", ["position", "level", "history", "reward", "is_self"]
    )  # reward is available only if is_self

    def __init__(
        self,
        players: int,
        min_player_level: int,
        max_player_level: int,
        min_food_level: int,
        max_food_level: int,
        field_size: Tuple[int, int],
        max_num_food: int,
        sight: int,
        max_episode_steps: int,
        force_coop: bool,
        normalize_reward: bool = True,
        grid_observation: bool = False,
        observe_agent_levels: bool = True,
        penalty: float = 0.0,
    ) -> None:
        """Initialize the configured object state and dimensions.

        Multi-agent food collection requiring sufficient combined adjacent player levels.

        The field uses row/column coordinates. Each step first resolves simultaneous movement,
        then groups loading agents around food and distributes the resulting reward.

        Args:
            players (int): Number of cooperating players created in the field.
            min_player_level (int): Minimum or maximum strength level used when generating
                players or food.
            max_player_level (int): Minimum or maximum strength level used when generating
                players or food.
            min_food_level (int): Minimum or maximum strength level used when generating players
                or food.
            max_food_level (int): Minimum or maximum strength level used when generating players
                or food.
            field_size (Tuple[int, int]): Two-dimensional grid or image extent in the coordinate
                ordering used by this operation.
            max_num_food (int): Maximum number of food items initially placed in the foraging
                field.
            sight (int): Observation radius around an agent, measured in grid cells.
            max_episode_steps (int): Maximum number of environment transitions before the
                episode is truncated.
            force_coop (bool): Whether generated food requires cooperation between multiple
                players to collect.
            normalize_reward (bool): Whether successful food rewards are divided by the
                environment normalization factor. Defaults to ``True``.
            grid_observation (bool): Whether observations use spatial feature layers instead of
                flattened entity records. Defaults to ``False``.
            observe_agent_levels (bool): Whether observations include the strength levels of
                visible players. Defaults to ``True``.
            penalty (float): Reward penalty applied when an attempted food-loading action fails.
                Defaults to ``0.0``.

        Returns:
            None: Initializes the instance in place.
        """
        self.logger = logging.getLogger(__name__)
        self.seed()
        self.players = [Player() for _ in range(players)]

        self.field = np.zeros(field_size, np.int32)

        self.penalty = penalty

        if isinstance(min_food_level, Iterable):
            assert len(min_food_level) == max_num_food, (
                "min_food_level must be a scalar or a list of length max_num_food"
            )
            self.min_food_level = np.array(min_food_level)
        else:
            self.min_food_level = np.array([min_food_level] * max_num_food)

        if max_food_level is None:
            self.max_food_level = None
        elif isinstance(max_food_level, Iterable):
            assert len(max_food_level) == max_num_food, (
                "max_food_level must be a scalar or a list of length max_num_food"
            )
            self.max_food_level = np.array(max_food_level)
        else:
            self.max_food_level = np.array([max_food_level] * max_num_food)

        if self.max_food_level is not None:
            # check if min_food_level is less than max_food_level
            for min_food_level, max_food_level in zip(self.min_food_level, self.max_food_level):
                assert min_food_level <= max_food_level, (
                    "min_food_level must be less than or equal to max_food_level for each food"
                )

        self.max_num_food = max_num_food
        self._food_spawned = 0.0

        if isinstance(min_player_level, Iterable):
            assert len(min_player_level) == players, (
                "min_player_level must be a scalar or a list of length players"
            )
            self.min_player_level = np.array(min_player_level)
        else:
            self.min_player_level = np.array([min_player_level] * players)

        if isinstance(max_player_level, Iterable):
            assert len(max_player_level) == players, (
                "max_player_level must be a scalar or a list of length players"
            )
            self.max_player_level = np.array(max_player_level)
        else:
            self.max_player_level = np.array([max_player_level] * players)

        if self.max_player_level is not None:
            # check if min_player_level is less than max_player_level for each player
            for i, (min_player_level, max_player_level) in enumerate(
                zip(self.min_player_level, self.max_player_level)
            ):
                assert min_player_level <= max_player_level, (
                    f"min_player_level must be less than or equal to max_player_level for each player but was {min_player_level} > {max_player_level} for player {i}"
                )

        self.sight = sight
        self.force_coop = force_coop
        self._game_over = None

        self._rendering_initialized = False
        self._valid_actions = None
        self._max_episode_steps = max_episode_steps

        self._normalize_reward = normalize_reward
        self._grid_observation = grid_observation
        self._observe_agent_levels = observe_agent_levels

        self.action_space = gym.spaces.Tuple(tuple([gym.spaces.Discrete(6)] * len(self.players)))
        self.observation_space = gym.spaces.Tuple(
            tuple([self._get_observation_space()] * len(self.players))
        )

        self.viewer = None

        self.n_agents = len(self.players)

    def seed(self, seed: Optional[int] = None) -> None:
        """Restart the owned generator for subsequent player and food spawning.

        This legacy entry point matches reset(seed=n) when followed by reset(). It
        leaves the current layout unchanged and never seeds NumPy's global generator.

        Args:
            seed (Optional[int]): Nonnegative integer that restarts the stream. None leaves
                its current state unchanged; first use initializes it lazily. Defaults to None.

        Returns:
            None: Replaces only the owned generator when a seed is supplied.

        Raises:
            gym.error.Error: The supplied seed is not a nonnegative Python integer.
        """
        if seed is not None:
            self._np_random, seed = seeding.np_random(seed)

    def _get_observation_space(self) -> Space:
        """The Observation Space for each agent.
        - all of the board (board_size^2) with foods
        - player description (x, y, level)*player_count

        Returns:
            Space: Gymnasium space defining the corresponding observation or action
                representation. Per-agent accessor methods select the requested agent space.
        """
        player_levels = sorted(self.max_player_level)
        max_food_level = (
            max(self.max_food_level) if self.max_food_level is not None else sum(player_levels[:3])
        )
        if not self._grid_observation:
            field_x = self.field.shape[1]
            field_y = self.field.shape[0]
            # field_size = field_x * field_y

            max_num_food = self.max_num_food

            if self._observe_agent_levels:
                min_obs = [-1, -1, 0] * max_num_food + [-1, -1, 0] * len(self.players)
                max_obs = [field_x - 1, field_y - 1, max_food_level] * max_num_food + [
                    field_x - 1,
                    field_y - 1,
                    max(self.max_player_level),
                ] * len(self.players)
            else:
                min_obs = [-1, -1, 0] * max_num_food + [-1, -1] * len(self.players)
                max_obs = [field_x - 1, field_y - 1, max_food_level] * max_num_food + [
                    field_x - 1,
                    field_y - 1,
                ] * len(self.players)
        else:
            # grid observation space
            grid_shape = (1 + 2 * self.sight, 1 + 2 * self.sight)

            # agents layer: agent levels
            agents_min = np.zeros(grid_shape, dtype=np.float32)
            if self._observe_agent_levels:
                agents_max = np.ones(grid_shape, dtype=np.float32) * max(self.max_player_level)
            else:
                agents_max = np.ones(grid_shape, dtype=np.float32)

            # foods layer: foods level
            foods_min = np.zeros(grid_shape, dtype=np.float32)
            foods_max = np.ones(grid_shape, dtype=np.float32) * max_food_level

            # access layer: i the cell available
            access_min = np.zeros(grid_shape, dtype=np.float32)
            access_max = np.ones(grid_shape, dtype=np.float32)

            # total layer
            min_obs = np.stack([agents_min, foods_min, access_min])
            max_obs = np.stack([agents_max, foods_max, access_max])

        return gym.spaces.Box(np.array(min_obs), np.array(max_obs), dtype=np.float32)

    @classmethod
    def from_obs(cls, obs: Any) -> ForagingEnv:
        """Reconstruct a foraging environment from a structured observation for local reasoning.

        Args:
            obs (Any): Foraging observation record with field, players, actions, and game_over
                attributes; its namedtuple class is created by the environment.

        Returns:
            ForagingEnv: Foraging environment reconstructed from the visible observation record.
        """
        players = []
        for p in obs.players:
            player = Player()
            player.setup(p.position, p.level, obs.field.shape)
            player.score = p.score if p.score else 0
            players.append(player)

        env = cls(players, None, None, None, None)
        env.field = np.copy(obs.field)
        env.current_step = obs.current_step
        env.sight = obs.sight
        env._gen_valid_moves()

        return env

    @property
    def field_size(self) -> Tuple[int, ...]:
        """Return the field's row and column dimensions.

        Returns:
            Tuple[int, ...]: the field's row and column dimensions.
        """
        return self.field.shape

    @property
    def rows(self) -> int:
        """Return the number of grid rows.

        Returns:
            int: the number of grid rows.
        """
        return self.field_size[0]

    @property
    def cols(self) -> int:
        """Return the number of grid columns.

        Returns:
            int: the number of grid columns.
        """
        return self.field_size[1]

    @property
    def game_over(self) -> bool:
        """Return the stored episode-completion flag.

        Returns:
            bool: Stored episode-completion flag.
        """
        return self._game_over

    def _gen_valid_moves(self) -> None:
        """Refresh the legal-action set for each player using the current field.

        Returns:
            None: No value is returned.
        """
        self._valid_actions = {
            player: [action for action in Action if self._is_valid_action(player, action)]
            for player in self.players
        }

    def neighborhood(
        self, row: int, col: int, distance: float = 1, ignore_diag: bool = False
    ) -> Union[ndarray, integer]:
        """Return nearby food cells, or their cardinal-axis sum when diagonal cells are ignored.

        Args:
            row (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            col (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            distance (float): Distance threshold used to determine whether positions are
                adjacent or in range. Defaults to ``1``.
            ignore_diag (bool): Whether diagonal entries are excluded from the reported matrix
                statistic. Defaults to ``False``.

        Returns:
            Union[ndarray, integer]: Nearby food-level grid when ignore_diag is false; otherwise
                the sum along the cardinal row and column as a NumPy integer.
        """
        if not ignore_diag:
            return self.field[
                max(row - distance, 0) : min(row + distance + 1, self.rows),
                max(col - distance, 0) : min(col + distance + 1, self.cols),
            ]

        return (
            self.field[max(row - distance, 0) : min(row + distance + 1, self.rows), col].sum()
            + self.field[row, max(col - distance, 0) : min(col + distance + 1, self.cols)].sum()
        )

    def adjacent_food(self, row: int, col: int) -> integer:
        """Sum food levels in the cardinally adjacent cells using boundary-clamped indices.

        Args:
            row (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            col (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.

        Returns:
            integer: Sum of food levels in the boundary-clamped cardinally adjacent cells.
        """
        return (
            self.field[max(row - 1, 0), col]
            + self.field[min(row + 1, self.rows - 1), col]
            + self.field[row, max(col - 1, 0)]
            + self.field[row, min(col + 1, self.cols - 1)]
        )

    def adjacent_food_location(self, row: int, col: int) -> Optional[Tuple[int, int]]:
        """Find a cardinally adjacent food location in the implementation's search order.

        Args:
            row (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            col (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.

        Returns:
            Optional[Tuple[int, int]]: Tuple containing ``row``, ``col + 1`` in that order.
        """
        if row > 1 and self.field[row - 1, col] > 0:
            return row - 1, col
        elif row < self.rows - 1 and self.field[row + 1, col] > 0:
            return row + 1, col
        elif col > 1 and self.field[row, col - 1] > 0:
            return row, col - 1
        elif col < self.cols - 1 and self.field[row, col + 1] > 0:
            return row, col + 1

    def adjacent_players(self, row: int, col: int) -> List[Player]:
        """Return players one cardinal step from the selected cell.

        Args:
            row (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            col (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.

        Returns:
            List[Player]: players one cardinal step from the selected cell.
        """
        return [
            player
            for player in self.players
            if abs(player.position[0] - row) == 1
            and player.position[1] == col
            or abs(player.position[1] - col) == 1
            and player.position[0] == row
        ]

    def _shuffle_level_bounds(
        self, min_levels: Sequence[int], max_levels: Sequence[int]
    ) -> Tuple[ndarray, ndarray]:
        """Shuffle heterogeneous lower/upper pairs with the environment's generator.

        Identical pairs need no permutation. Skipping that draw preserves the established
        first-layout RNG sequence for uniform bounds, including the registered defaults.

        Args:
            min_levels (Sequence[int]): One-dimensional lower bounds for the entities being
                spawned, in the same order and with the same length as max_levels.
            max_levels (Sequence[int]): Corresponding inclusive upper bounds.

        Returns:
            Tuple[ndarray, ndarray]: Lower and upper arrays with the same permutation. Inputs
                are never mutated; unchanged outputs may alias them and must remain read-only
                to the caller. Empty and single-entity inputs consume no permutation draws.
        """
        lower = np.asarray(min_levels)
        upper = np.asarray(max_levels)
        if len(lower) > 1 and (np.any(lower != lower[0]) or np.any(upper != upper[0])):
            permutation = self.np_random.permutation(len(lower))
            return lower[permutation], upper[permutation]
        return lower, upper

    def spawn_food(
        self, max_num_food: int, min_levels: Sequence[int], max_levels: Sequence[int]
    ) -> None:
        """Sample separated food positions and levels from the owned generator.

        Shuffle lower/upper pairs together before placement. With force_coop enabled,
        each food uses its upper bound; otherwise its inclusive interval is sampled.
        Existing player positions and nearby food remain excluded from placement.

        Args:
            max_num_food (int): Requested food count, limited by available space and 1,000
                placement attempts. Both bound sequences have this length.
            min_levels (Sequence[int]): Per-food inclusive lower bounds.
            max_levels (Sequence[int]): Paired per-food inclusive upper bounds.

        Returns:
            None: Writes food levels into the field and updates the total spawned level.
                Neither configured bounds nor global NumPy randomness are modified.
        """
        food_count = 0
        attempts = 0
        min_levels = max_levels if self.force_coop else min_levels

        min_levels, max_levels = self._shuffle_level_bounds(min_levels, max_levels)

        while food_count < max_num_food and attempts < 1000:
            attempts += 1
            row = self.np_random.integers(1, self.rows - 1)
            col = self.np_random.integers(1, self.cols - 1)

            # check if it has neighbors:
            if (
                self.neighborhood(row, col).sum() > 0
                or self.neighborhood(row, col, distance=2, ignore_diag=True) > 0
                or not self._is_empty_location(row, col)
            ):
                continue

            self.field[row, col] = (
                min_levels[food_count]
                if min_levels[food_count] == max_levels[food_count]
                else self.np_random.integers(min_levels[food_count], max_levels[food_count] + 1)
            )
            food_count += 1
        self._food_spawned = self.field.sum()

    def _is_empty_location(self, row: int, col: int) -> bool:
        """Return whether a cell contains neither food nor a player.

        Args:
            row (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.
            col (int): Row, column, or Cartesian grid coordinate used to locate the selected
                cell.

        Returns:
            bool: whether a cell contains neither food nor a player.
        """
        if self.field[row, col] != 0:
            return False
        for a in self.players:
            if a.position and row == a.position[0] and col == a.position[1]:
                return False

        return True

    def spawn_players(
        self, min_player_levels: Sequence[int], max_player_levels: Sequence[int]
    ) -> None:
        """Assign shuffled level bounds and sample distinct positions with the owned generator.

        Reset clears previous-episode positions before calling this method. Each newly placed
        player then reserves its cell for the rest of the current spawn. The same permutation
        applies to lower and upper bounds without mutating either input.

        Args:
            min_player_levels (Sequence[int]): Inclusive lower bounds, one per player.
            max_player_levels (Sequence[int]): Corresponding inclusive upper bounds.

        Returns:
            None: Updates existing player objects in place, resetting rewards and histories
                while preserving attached controllers. Global NumPy randomness is untouched.
        """
        min_player_levels, max_player_levels = self._shuffle_level_bounds(
            min_player_levels, max_player_levels
        )
        for player, min_player_level, max_player_level in zip(
            self.players, min_player_levels, max_player_levels
        ):
            attempts = 0
            player.reward = 0

            while attempts < 1000:
                row = self.np_random.integers(0, self.rows)
                col = self.np_random.integers(0, self.cols)
                if self._is_empty_location(row, col):
                    player.setup(
                        (row, col),
                        self.np_random.integers(min_player_level, max_player_level + 1),
                        self.field_size,
                    )
                    break
                attempts += 1

    def _is_valid_action(self, player: Player, action: Action) -> bool:
        """Check a player's movement bounds, food occupancy, or adjacent-food loading requirement.

        Args:
            player (Player): Foraging player whose position, strength, and legal actions are
                used by this operation.
            action (Action): Foraging action enum member whose movement or loading preconditions
                are checked.

        Returns:
            bool: Check a player's movement bounds, food occupancy, or adjacent-food loading
                requirement.
        """
        if action == Action.NONE:
            return True
        elif action == Action.NORTH:
            return (
                player.position[0] > 0
                and self.field[player.position[0] - 1, player.position[1]] == 0
            )
        elif action == Action.SOUTH:
            return (
                player.position[0] < self.rows - 1
                and self.field[player.position[0] + 1, player.position[1]] == 0
            )
        elif action == Action.WEST:
            return (
                player.position[1] > 0
                and self.field[player.position[0], player.position[1] - 1] == 0
            )
        elif action == Action.EAST:
            return (
                player.position[1] < self.cols - 1
                and self.field[player.position[0], player.position[1] + 1] == 0
            )
        elif action == Action.LOAD:
            return self.adjacent_food(*player.position) > 0

        self.logger.error("Undefined action {} from {}".format(action, player.name))
        raise ValueError("Undefined action")

    @staticmethod
    def _transform_to_neighborhood(
        center: Tuple[int, int], sight: int, position: Tuple[int, int]
    ) -> Tuple[int, int]:
        """Translate a global position into coordinates of a clipped local observation window.

        Args:
            center (Tuple[int, int]): Reference field coordinate used for neighborhood
                translation or nearest-food search.
            sight (int): Observation radius around an agent, measured in grid cells.
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.

        Returns:
            Tuple[int, int]: Tuple containing ``position[0] - center[0] + min(sight,
                center[0])``, ``position[1] - center[1] + min(sight, center[1])`` in that order.
        """
        return (
            position[0] - center[0] + min(sight, center[0]),
            position[1] - center[1] + min(sight, center[1]),
        )

    def get_valid_actions(self) -> list:
        """Enumerate the Cartesian product of the players' current legal-action sets.

        Returns:
            list: Enumerate the Cartesian product of the players' current legal-action sets.
        """
        return list(product(*[self._valid_actions[player] for player in self.players]))

    def _make_obs(self, player: Player) -> Any:
        """Build one player's visible field, visible player records, legal actions, and episode
        metadata.

        Args:
            player (Player): Foraging player whose position, strength, and legal actions are
                used by this operation.

        Returns:
            Any: ForagingEnv.Observation namedtuple containing visible field, player records,
                legal actions, game_over, sight, and current_step.
        """
        return self.Observation(
            actions=self._valid_actions[player],
            players=[
                self.PlayerObservation(
                    position=self._transform_to_neighborhood(
                        player.position, self.sight, a.position
                    ),
                    level=a.level,
                    is_self=a == player,
                    history=a.history,
                    reward=a.reward if a == player else None,
                )
                for a in self.players
                if all(
                    abs(origin - target) <= self.sight
                    for origin, target in zip(player.position, a.position)
                )
            ],
            # todo also check max?
            field=np.copy(self.neighborhood(*player.position, self.sight)),
            game_over=self.game_over,
            sight=self.sight,
            current_step=self.current_step,
        )

    def _make_gym_obs(self) -> Tuple[Tuple[Any, ...], List[Any], List[Any], Dict[str, Any]]:
        """Convert structured observations into configured vector/grid arrays and collect rewards,
        dones, and info.

        Returns:
            Tuple[Tuple[Any, ...], List[Any], List[Any], Dict[str, Any]]: Tuple containing
                ``nobs``, ``nreward``, ``ndone``, ``ninfo`` in that order.
        """

        def make_obs_array(
            observation: Union[ndarray, Sequence[ndarray], Dict[str, Any]],
        ) -> ndarray:
            """Flatten visible food and player records into the vector observation layout.

            Args:
                observation (Union[ndarray, Sequence[ndarray], Dict[str, Any]]): Observation/state
                    representation supplied by the underlying environment or wrapper.

            Returns:
                ndarray: Flatten visible food and player records into the vector observation layout.
            """
            obs = np.zeros(self.observation_space[0].shape, dtype=np.float32)
            # obs[: observation.field.size] = observation.field.flatten()
            # self player is always first
            seen_players = [p for p in observation.players if p.is_self] + [
                p for p in observation.players if not p.is_self
            ]

            for i in range(self.max_num_food):
                obs[3 * i] = -1
                obs[3 * i + 1] = -1
                obs[3 * i + 2] = 0

            for i, (y, x) in enumerate(zip(*np.nonzero(observation.field))):
                obs[3 * i] = y
                obs[3 * i + 1] = x
                obs[3 * i + 2] = observation.field[y, x]

            player_obs_len = 3 if self._observe_agent_levels else 2
            for i in range(len(self.players)):
                obs[self.max_num_food * 3 + player_obs_len * i] = -1
                obs[self.max_num_food * 3 + player_obs_len * i + 1] = -1
                if self._observe_agent_levels:
                    obs[self.max_num_food * 3 + player_obs_len * i + 2] = 0

            for i, p in enumerate(seen_players):
                obs[self.max_num_food * 3 + player_obs_len * i] = p.position[0]
                obs[self.max_num_food * 3 + player_obs_len * i + 1] = p.position[1]
                if self._observe_agent_levels:
                    obs[self.max_num_food * 3 + player_obs_len * i + 2] = p.level

            return obs

        def make_global_grid_arrays() -> ndarray:
            """Create global arrays for grid observation space

            Returns:
                ndarray: Create global arrays for grid observation space
            """
            grid_shape_x, grid_shape_y = self.field_size
            grid_shape_x += 2 * self.sight
            grid_shape_y += 2 * self.sight
            grid_shape = (grid_shape_x, grid_shape_y)

            agents_layer = np.zeros(grid_shape, dtype=np.float32)
            for player in self.players:
                player_x, player_y = player.position
                if self._observe_agent_levels:
                    agents_layer[player_x + self.sight, player_y + self.sight] = player.level
                else:
                    agents_layer[player_x + self.sight, player_y + self.sight] = 1

            foods_layer = np.zeros(grid_shape, dtype=np.float32)
            foods_layer[self.sight : -self.sight, self.sight : -self.sight] = self.field.copy()

            access_layer = np.ones(grid_shape, dtype=np.float32)
            # out of bounds not accessible
            access_layer[: self.sight, :] = 0.0
            access_layer[-self.sight :, :] = 0.0
            access_layer[:, : self.sight] = 0.0
            access_layer[:, -self.sight :] = 0.0
            # agent locations are not accessible
            for player in self.players:
                player_x, player_y = player.position
                access_layer[player_x + self.sight, player_y + self.sight] = 0.0
            # food locations are not accessible
            foods_x, foods_y = self.field.nonzero()
            for x, y in zip(foods_x, foods_y):
                access_layer[x + self.sight, y + self.sight] = 0.0

            return np.stack([agents_layer, foods_layer, access_layer])

        def get_agent_grid_bounds(agent_x: int, agent_y: int) -> Tuple[int, int, int, int]:
            """Return the padded image crop bounds centered on an agent.

            Args:
                agent_x (int): Grid-axis coordinate used to place an entity or split candidate
                    positions.
                agent_y (int): Grid-axis coordinate used to place an entity or split candidate
                    positions.

            Returns:
                Tuple[int, int, int, int]: the padded image crop bounds centered on an agent.
            """
            return agent_x, agent_x + 2 * self.sight + 1, agent_y, agent_y + 2 * self.sight + 1

        def get_player_reward(
            observation: Union[ndarray, Sequence[ndarray], Dict[str, Any]],
        ) -> Optional[float]:
            """Return the reward of the observing player from its structured observation.

            Args:
                observation (Union[ndarray, Sequence[ndarray], Dict[str, Any]]): Observation/state
                    representation supplied by the underlying environment or wrapper.

            Returns:
                Optional[float]: Reward stored on the observing player record, or None when no self
                    record is present.
            """
            for p in observation.players:
                if p.is_self:
                    return p.reward

        observations = [self._make_obs(player) for player in self.players]
        if self._grid_observation:
            layers = make_global_grid_arrays()
            agents_bounds = [get_agent_grid_bounds(*player.position) for player in self.players]
            nobs = tuple(
                [
                    layers[:, start_x:end_x, start_y:end_y]
                    for start_x, end_x, start_y, end_y in agents_bounds
                ]
            )
        else:
            nobs = tuple([make_obs_array(obs) for obs in observations])
        nreward = [get_player_reward(obs) for obs in observations]
        ndone = [obs.game_over for obs in observations]
        ninfo = {}

        # check the space of obs
        for i, obs in enumerate(nobs):
            assert self.observation_space[i].contains(obs), (
                f"obs space error: obs: {obs}, obs_space: {self.observation_space[i]}"
            )

        return nobs, nreward, ndone, ninfo

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        """Discard previous occupancy and generate a new episode from the owned random stream.

        Explicit seeds reproduce player positions/levels, food, and observations independently
        of previous episodes, other environments, and global NumPy draws. Unseeded resets
        continue the same stream. Existing player objects and attached controllers survive.

        Args:
            seed (Optional[int]): Nonnegative integer that restarts sampling. None continues
                the stream, initializing it lazily on first use. Defaults to None.
            options (Optional[Dict[str, Any]]): Reserved Gymnasium options; must be None.

        Returns:
            Tuple[Tuple[Any, ...], Dict[str, Any]]: Agent-ordered vector or grid observations
                and an empty info dictionary. Episode counters, scores, and histories reset.

        Raises:
            AssertionError: Options is not None.
            gym.error.Error: The supplied seed is not a nonnegative Python integer.
        """

        # Options are used just for compatibility with gymnasium
        assert options is None, "Options must be None"

        if seed is not None:
            # setting seed
            super().reset(seed=seed, options=options)

        self.field = np.zeros(self.field_size, np.int32)
        # A previous episode's players must not block cells in the newly sampled layout.
        # Keep the objects themselves so external references and controllers remain valid.
        for player in self.players:
            player.position = None
        self.spawn_players(self.min_player_level, self.max_player_level)
        player_levels = sorted([player.level for player in self.players])

        self.spawn_food(
            self.max_num_food,
            min_levels=self.min_food_level,
            max_levels=self.max_food_level
            if self.max_food_level is not None
            else np.array([sum(player_levels[:3])] * self.max_num_food),
        )
        self.current_step = 0
        self._game_over = False
        self._gen_valid_moves()

        nobs, _, _, _ = self._make_gym_obs()

        # Dictionary returned just for compatibility with gymnasium
        return nobs, {}

    def step(
        self, actions: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Tuple[Any, ...], List[Any], List[Any], List[bool], Dict[str, Any]]:
        """Resolve simultaneous moves, then combine adjacent loading agents to collect food.

        Moves with a shared destination fail. Loading succeeds only when combined player levels
        meet the food level; rewards follow the configured normalization and penalty settings.
        Recompute legal actions after updating the field.

        Args:
            actions (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment.

        Returns:
            Tuple[Tuple[Any, ...], List[Any], List[Any], List[bool], Dict[str, Any]]: Tuple
                containing ``nobs``, ``nreward``, ``ndone``, ``truncated``, ``ninfo`` in that
                order.
        """
        self.current_step += 1

        for p in self.players:
            p.reward = 0

        actions = [
            Action(a) if Action(a) in self._valid_actions[p] else Action.NONE
            for p, a in zip(self.players, actions)
        ]

        # check if actions are valid
        for i, (player, action) in enumerate(zip(self.players, actions)):
            if action not in self._valid_actions[player]:
                self.logger.info(
                    "{}{} attempted invalid action {}.".format(player.name, player.position, action)
                )
                actions[i] = Action.NONE

        loading_players = set()

        # move players
        # if two or more players try to move to the same location they all fail
        # Collect proposed destinations before applying moves. This makes shared
        # destination collisions independent of player iteration order.
        collisions = defaultdict(list)

        # so check for collisions
        for player, action in zip(self.players, actions):
            if action == Action.NONE:
                collisions[player.position].append(player)
            elif action == Action.NORTH:
                collisions[(player.position[0] - 1, player.position[1])].append(player)
            elif action == Action.SOUTH:
                collisions[(player.position[0] + 1, player.position[1])].append(player)
            elif action == Action.WEST:
                collisions[(player.position[0], player.position[1] - 1)].append(player)
            elif action == Action.EAST:
                collisions[(player.position[0], player.position[1] + 1)].append(player)
            elif action == Action.LOAD:
                collisions[player.position].append(player)
                loading_players.add(player)

        # and do movements for non-colliding players

        # Resolve all proposals before mutating positions. A blocked mover remains
        # an obstacle for every agent behind it. Uncontested swaps and cycles survive.
        moves = {
            occupants[0]: destination
            for destination, occupants in collisions.items()
            if len(occupants) == 1 and occupants[0].position != destination
        }
        blocked = {player.position for player in self.players if player not in moves}
        while blocked:
            stopped = [player for player, target in moves.items() if target in blocked]
            blocked = {player.position for player in stopped}
            for player in stopped:
                del moves[player]
        for player, destination in moves.items():
            player.position = destination

        # Finally, process the loadings:
        while loading_players:
            # find adjacent food
            player = loading_players.pop()
            frow, fcol = self.adjacent_food_location(*player.position)
            food = self.field[frow, fcol]

            adj_players = self.adjacent_players(frow, fcol)
            adj_players = [p for p in adj_players if p in loading_players or p is player]

            # Only agents issuing LOAD participate. Their combined level determines
            # whether this food can be collected in the current joint step.
            adj_player_level = sum([a.level for a in adj_players])

            loading_players = loading_players - set(adj_players)

            # Fixed-level cooperative tasks still require two simultaneous loaders.
            if adj_player_level < food or (self.force_coop and len(adj_players) < 2):
                # failed to load
                for a in adj_players:
                    a.reward -= self.penalty
                continue

            # else the food was loaded and each player scores points
            for a in adj_players:
                a.reward = float(a.level * food)
                if self._normalize_reward:
                    a.reward = a.reward / float(
                        adj_player_level * self._food_spawned
                    )  # normalize reward
            # and the food is removed
            self.field[frow, fcol] = 0

        self._game_over = self.field.sum() == 0 or self._max_episode_steps <= self.current_step
        self._gen_valid_moves()

        for p in self.players:
            p.score += p.reward

        nobs, nreward, ndone, ninfo = self._make_gym_obs()

        # Food exhaustion ends the task; the interaction budget only stops collection.
        # Keep _game_over for simulator bookkeeping and preserve the final observation.
        ndone = [bool(self.field.sum() == 0)] * len(ndone)
        truncated = [self.current_step >= self._max_episode_steps] * len(ndone)

        return nobs, nreward, ndone, truncated, ninfo

    def _init_render(self) -> None:
        """Create the rendering viewer using the environment's grid dimensions.

        Returns:
            None: No value is returned.
        """
        from pymarlzooplus.envs.lb_foraging_v2.lbforaging_v2.foraging.rendering import (
            Viewer,
        )

        self.viewer = Viewer((self.rows, self.cols))
        self._rendering_initialized = True

    def render(self, mode: str = "human") -> Union[ndarray, bool]:
        """Lazily create the viewer and render the current world, optionally returning RGB pixels.

        Args:
            mode (str): Operation or rendering mode selected by the caller. Defaults to
                ``'human'``.

        Returns:
            Union[ndarray, bool]: RGB image array in rgb_array mode; otherwise the viewer
                open-state flag after drawing the frame.
        """
        if not self._rendering_initialized:
            self._init_render()

        return self.viewer.render(self, return_rgb_array=mode == "rgb_array")

    def close(self) -> None:
        """Close an existing rendering window and release viewer state.

        Returns:
            None: Closes the wrapped environment or rendering resources.
        """
        if self.viewer:
            self.viewer.close()
